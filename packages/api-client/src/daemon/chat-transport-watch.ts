import { forwardDaemonStream } from './chat-transport-stream.js'
import { reconnectingJsonSseStream } from './stream.js'
import type {
  DaemonSessionsWatchPayload,
  DaemonSessionWatchPayload,
} from './types.js'
import type {
  DaemonStreamEventHandler,
  SessionsWatchParams,
  SessionWatchParams,
  WatchReconnectOptions,
} from './chat-transport-types.js'

function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === 'AbortError'
}

function runWatch<T>(
  open: (signal: AbortSignal) => Promise<Response>,
  onEvent: DaemonStreamEventHandler<T>,
  reconnect: WatchReconnectOptions | boolean | undefined,
): { close: () => void; done: Promise<void> } {
  const controller = new AbortController()
  const done = (async () => {
    try {
      if (!reconnect) {
        await forwardDaemonStream<T>(await open(controller.signal), onEvent)
        return
      }
      const retry = typeof reconnect === 'object' ? reconnect : {}
      for await (const event of reconnectingJsonSseStream<T>(
        ({ signal }) => open(signal),
        {
          signal: controller.signal,
          minRetryMs: retry.minRetryMs,
          maxRetryMs: retry.maxRetryMs,
        },
      )) {
        await onEvent(event.data)
      }
    } catch (error) {
      if (!isAbortError(error) && !controller.signal.aborted) {
        throw error
      }
    }
  })()

  return {
    close: () => controller.abort(),
    done,
  }
}

export function watchDaemonSession(
  params: SessionWatchParams,
): {
  close: () => void
  done: Promise<void>
} {
  return runWatch<DaemonSessionWatchPayload>(
    (signal) => params.client.watchSessionStream(params.sessionId, { signal }),
    params.onEvent,
    params.reconnect,
  )
}

export function watchDaemonSessions(
  params: SessionsWatchParams,
): {
  close: () => void
  done: Promise<void>
} {
  return runWatch<DaemonSessionsWatchPayload>(
    (signal) => params.client.watchSessionsStream(params.query, {
      ...params.options,
      signal,
    }),
    params.onEvent,
    params.reconnect,
  )
}
