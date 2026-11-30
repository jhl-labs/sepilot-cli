import {
  resolveDaemonChatRunAbortReason,
} from './chat-run-control.js'
import {
  parseJsonSseStream,
  reconnectingJsonSseStream,
  streamDaemonChatEvents,
  type JsonSseReadOptions,
} from './stream.js'
import type {
  DaemonArtifact,
  DaemonChatResult,
  DaemonChatStreamPayload,
} from './types.js'
import type {
  DaemonChatEventHandler,
  DaemonStreamEventHandler,
  SseChatParams,
} from './chat-transport-types.js'

export function createIncompleteDaemonChatStreamError(): Error {
  return new Error('Daemon chat stream ended before completion.')
}

export function isTerminalDaemonChatPayload(
  payload: DaemonChatStreamPayload,
): payload is Extract<DaemonChatStreamPayload, { type: 'done' | 'error' }> {
  return 'type' in payload
    && (payload.type === 'done' || payload.type === 'error')
}

export async function forwardDaemonStream<T>(
  response: Response,
  onEvent: DaemonStreamEventHandler<T>,
  options?: JsonSseReadOptions<T> & {
    isTerminalEvent?: (event: T) => boolean
  },
): Promise<void> {
  let sawTerminalEvent = false

  for await (const event of streamDaemonChatEvents<T>(response, options)) {
    if (options?.isTerminalEvent?.(event)) {
      sawTerminalEvent = true
    }
    await onEvent(event)
  }

  if (options?.isTerminalEvent && !sawTerminalEvent) {
    throw createIncompleteDaemonChatStreamError()
  }
}

const CHAT_REPLAY_CURSOR = /^([A-Za-z0-9][A-Za-z0-9_.-]{0,199}):(\d+)$/
const REPLAYABLE_TOOL_EVENTS = new Set(['tool_call', 'tool_result'])

export function createChatSseReplayRecovery(
  openReplay: (lastEventId: string, signal: AbortSignal) => Promise<Response>,
  signal?: AbortSignal,
): NonNullable<JsonSseReadOptions<DaemonChatStreamPayload>['recoverMalformedEvent']> {
  let remaining = 2
  return async (error, lastValidEventId) => {
    if (!remaining || signal?.aborted || !lastValidEventId || !REPLAYABLE_TOOL_EVENTS.has(error.event)) return
    const previous = CHAT_REPLAY_CURSOR.exec(lastValidEventId)
    const lost = error.id ? CHAT_REPLAY_CURSOR.exec(error.id) : null
    if (!previous || !lost || previous[1] !== lost[1]) return
    const sequence = Number(lost[2])
    if (!Number.isSafeInteger(sequence) || sequence !== Number(previous[2]) + 1) return

    remaining -= 1
    const controller = new AbortController()
    const signals = [controller.signal, AbortSignal.timeout(5_000)]
    if (signal) signals.push(signal)
    try {
      const replay = await openReplay(lastValidEventId, AbortSignal.any(signals))
      if (!replay.ok || !replay.body) return
      for await (const frame of parseJsonSseStream<DaemonChatStreamPayload>(replay.body)) {
        if (
          frame.id === error.id && frame.event === error.event
          && frame.data && typeof frame.data === 'object'
          && 'type' in frame.data && frame.data.type === error.event
        ) return frame
        return undefined
      }
    } catch {
      return undefined
    } finally {
      controller.abort()
    }
  }
}

export async function emitDaemonChatResult(
  result: DaemonChatResult,
  onEvent: DaemonChatEventHandler,
  options?: { artifacts?: DaemonArtifact[] },
): Promise<void> {
  await onEvent({ sessionId: result.sessionId })

  for (const toolCall of result.toolCalls ?? []) {
    await onEvent({ type: 'tool_call', toolCall })
  }

  if ((options?.artifacts?.length ?? 0) > 0) {
    await onEvent({ artifacts: options?.artifacts ?? [] })
  }

  await onEvent({ type: 'message', content: result.content })
  await onEvent({ type: 'done', usage: result.usage })
}

export async function streamChatViaSse(
  params: SseChatParams,
): Promise<void> {
  try {
    let sawTerminalEvent = false
    for await (const event of reconnectingJsonSseStream<DaemonChatStreamPayload>(
      ({ signal, lastEventId }) =>
        params.client.chatStream(
          params.message,
          params.sessionId,
          {
            ...params.options,
            ...(lastEventId ? { lastEventId } : {}),
          },
          { signal },
        ),
      {
        signal: params.signal,
        lastEventId: params.options?.lastEventId,
        reconnectWithoutLastEventId: false,
      },
    )) {
      if (isTerminalDaemonChatPayload(event.data)) {
        sawTerminalEvent = true
        await params.onEvent(event.data)
        break
      }
      await params.onEvent(event.data)
    }
    if (!sawTerminalEvent) {
      throw createIncompleteDaemonChatStreamError()
    }
  } catch (error) {
    throw resolveDaemonChatRunAbortReason(params.signal, error) ?? error
  }
}

export async function streamChatWithFallback(params: {
  runWebSocketChat: () => Promise<void>
  fallbackStream: () => Promise<void>
  shouldFallback?: (error: unknown) => boolean
}): Promise<void> {
  try {
    await params.runWebSocketChat()
  } catch (error) {
    if (params.shouldFallback && !params.shouldFallback(error)) {
      throw error
    }
    await params.fallbackStream()
  }
}
