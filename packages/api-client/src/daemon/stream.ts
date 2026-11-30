import type { DaemonChatStreamPayload } from './types.js'

export interface ParsedSseEvent<T = unknown> {
  event: string
  data: T
  id?: string
  retry?: number
}

export interface SseMalformedJsonErrorOptions {
  event: string
  id?: string
  payload: string
  cause?: unknown
}

export class SseMalformedJsonError extends Error {
  readonly event: string
  readonly id?: string
  readonly payloadPreview: string
  readonly cause?: unknown

  constructor(options: SseMalformedJsonErrorOptions) {
    super(`SSE event "${options.event}" returned malformed JSON`)
    this.name = 'SseMalformedJsonError'
    this.event = options.event
    if (options.id !== undefined) {
      this.id = options.id
    }
    this.payloadPreview = previewSsePayload(options.payload)
    this.cause = options.cause
  }
}

export interface ReconnectingJsonSseStreamOptions {
  signal?: AbortSignal
  lastEventId?: string
  reconnect?: boolean
  reconnectWithoutLastEventId?: boolean
  maxReconnects?: number
  minRetryMs?: number
  maxRetryMs?: number
}

export interface ReconnectingJsonSseOpenOptions {
  signal: AbortSignal
  lastEventId?: string
}

export interface JsonSseReadOptions<T> {
  recoverMalformedEvent?: (
    error: SseMalformedJsonError,
    lastValidEventId: string | undefined,
  ) => Promise<ParsedSseEvent<T> | undefined>
}

function previewSsePayload(payload: string): string {
  const normalized = payload.replace(/\s+/g, ' ').trim()
  return normalized.length > 160
    ? `${normalized.slice(0, 157)}...`
    : normalized
}

export async function* parseJsonSseStream<T = unknown>(
  body: ReadableStream<Uint8Array>,
  options: JsonSseReadOptions<T> = {},
): AsyncIterable<ParsedSseEvent<T>> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let partialLine = ''
  let skipLeadingLf = false
  let id: string | undefined
  let eventName = 'message'
  let retry: number | undefined
  let lastValidEventId: string | undefined
  let dataLines: string[] = []

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      let text = decoder.decode(value, { stream: true })
      if (!text) continue
      if (skipLeadingLf && text.startsWith('\n')) text = text.slice(1)
      skipLeadingLf = text.endsWith('\r')
      const lines = text.split(/\r\n|\r|\n/)
      const tail = lines.pop() ?? ''
      if (!lines.length) {
        partialLine += tail
        continue
      }
      lines[0] = partialLine + lines[0]
      partialLine = tail

      for (const line of lines) {
        if (!line) {
          const payload = dataLines.join('\n')
          if (payload) {
            let parsed: ParsedSseEvent<T>
            try {
              parsed = { event: eventName, data: JSON.parse(payload) as T }
              if (id) parsed.id = id
              if (retry != null) parsed.retry = retry
            } catch (cause) {
              const error = new SseMalformedJsonError({ event: eventName, id, payload, cause })
              const recovered = await options.recoverMalformedEvent?.(error, lastValidEventId)
              if (!recovered) throw error
              parsed = recovered
            }
            if (parsed.id) lastValidEventId = parsed.id
            yield parsed
          }
          id = undefined
          eventName = 'message'
          retry = undefined
          dataLines = []
          continue
        }

        const colon = line.indexOf(':')
        const field = colon < 0 ? line : line.slice(0, colon)
        const value = colon < 0 ? '' : line.slice(colon + (line[colon + 1] === ' ' ? 2 : 1))
        if (field === 'id' && !value.includes('\0')) id = value.trim()
        else if (field === 'event') eventName = value.trim() || 'message'
        else if (field === 'data') dataLines.push(value)
        else if (field === 'retry' && /^\d+$/.test(value)) {
          const parsedRetry = Number(value)
          if (Number.isFinite(parsedRetry)) retry = parsedRetry
        }
      }
    }
  } finally {
    reader.releaseLock()
  }
}

export async function* reconnectingJsonSseStream<T = unknown>(
  open: (options: ReconnectingJsonSseOpenOptions) => Promise<Response>,
  options: ReconnectingJsonSseStreamOptions = {},
): AsyncIterable<ParsedSseEvent<T>> {
  const reconnect = options.reconnect ?? true
  const maxReconnects = options.maxReconnects ?? Number.POSITIVE_INFINITY
  const minRetryMs = options.minRetryMs ?? 250
  const maxRetryMs = options.maxRetryMs ?? 30_000
  let retryMs = clampRetryMs(2000, minRetryMs, maxRetryMs)
  let lastEventId = options.lastEventId
  let reconnects = 0
  const canReconnectFromCurrentCursor = () =>
    options.reconnectWithoutLastEventId !== false || Boolean(lastEventId)

  while (!options.signal?.aborted) {
    const controller = new AbortController()
    const abortAttempt = () => {
      controller.abort(options.signal?.reason)
    }
    options.signal?.addEventListener('abort', abortAttempt, { once: true })

    let shouldReconnect = false
    let retryableError: unknown = null

    try {
      const response = await open({
        signal: controller.signal,
        lastEventId,
      })
      if (!response.ok) {
        throw await buildSseHttpError(response)
      }
      if (!response.body) {
        throw new Error('Streaming response body is unavailable')
      }

      for await (const event of parseJsonSseStream<T>(response.body)) {
        reconnects = 0
        if (event.id) {
          lastEventId = event.id
        }
        if (event.retry != null) {
          retryMs = clampRetryMs(event.retry, minRetryMs, maxRetryMs)
        }
        yield event
      }
      shouldReconnect = canReconnectFromCurrentCursor()
    } catch (error) {
      if (options.signal?.aborted || isAbortError(error)) {
        return
      }
      retryableError = error
      shouldReconnect = isRetryableSseError(error) && canReconnectFromCurrentCursor()
    } finally {
      options.signal?.removeEventListener('abort', abortAttempt)
      controller.abort()
    }

    if (!reconnect || !shouldReconnect) {
      if (retryableError) {
        throw retryableError
      }
      return
    }

    reconnects += 1
    if (reconnects > maxReconnects) {
      if (retryableError) {
        throw retryableError
      }
      return
    }

    await delayWithAbort(retryMs, options.signal)
  }
}

export async function* streamDaemonChatEvents<T = DaemonChatStreamPayload>(
  response: Response,
  options?: JsonSseReadOptions<T>,
): AsyncIterable<T> {
  if (!response.body) {
    throw new Error('Streaming response body is unavailable')
  }

  for await (const event of parseJsonSseStream<T>(response.body, options)) {
    yield event.data
  }
}

async function buildSseHttpError(response: Response): Promise<Error> {
  const body = await response.text().catch(() => '')
  const error = new Error(`${response.status}: ${body || response.statusText}`)
  ;(error as Error & { status?: number }).status = response.status
  return error
}

function isRetryableSseError(error: unknown): boolean {
  if (error instanceof SseMalformedJsonError) {
    return false
  }
  const status = (error as { status?: unknown } | null)?.status
  if (typeof status === 'number' && status >= 400 && status < 500) {
    return false
  }
  return true
}

function isAbortError(error: unknown): boolean {
  return (
    error != null
    && typeof error === 'object'
    && (error as { name?: unknown }).name === 'AbortError'
  )
}

function clampRetryMs(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min
  }
  return Math.max(min, Math.min(max, Math.floor(value)))
}

function delayWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.resolve()
  }

  return new Promise((resolve) => {
    const timeout = setTimeout(done, ms)
    const abort = () => done()
    function done() {
      clearTimeout(timeout)
      signal?.removeEventListener('abort', abort)
      resolve()
    }
    signal?.addEventListener('abort', abort, { once: true })
  })
}

export interface DaemonHarnessNote {
  tag: string
  text: string
}

const HARNESS_NOTE_PATTERN = /^\[([A-Za-z][\w-]{0,31})\]\s+(\S[\s\S]*)$/

export function parseDaemonHarnessNote(content: string | undefined | null): DaemonHarnessNote | null {
  if (!content) return null
  const match = HARNESS_NOTE_PATTERN.exec(content)
  if (!match) return null
  const tag = match[1]!.toLowerCase()
  const text = match[2]!.trim()
  if (!text) return null
  return { tag, text }
}
