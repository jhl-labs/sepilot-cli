import type { LiveView, LiveViewInput, LiveViewStill } from '@sepilotd/core'
import type { DaemonClient } from './http.js'
import { parseJsonSseStream } from './stream.js'

export interface LiveViewFrameEvent {
  event: 'ready' | 'frame' | 'change' | 'heartbeat' | (string & {})
  data: unknown
  id?: string
}

const VIEWS_PATH = '/api/v1/views'
const BROWSER_PATH = '/api/v1/browser'

export interface BrowserConnectionSummary {
  id: string
  sessionId: string | null
  mode: 'human' | 'agent'
}

export function createLiveViewApi(client: DaemonClient) {
  return {
    list: (sessionId?: string) =>
      client.request<LiveView[]>(
        `${VIEWS_PATH}${sessionId ? `?sessionId=${encodeURIComponent(sessionId)}` : ''}`,
      ),
    still: (id: string, options: { format?: 'jpeg' | 'png'; maxWidth?: number } = {}) => {
      const query = new URLSearchParams()
      if (options.format) query.set('format', options.format)
      if (options.maxWidth) query.set('maxWidth', String(Math.round(options.maxWidth)))
      const suffix = query.size > 0 ? `?${query.toString()}` : ''
      return client.request<LiveViewStill>(`${VIEWS_PATH}/${encodeURIComponent(id)}/still${suffix}`)
    },
    connections: () => client.request<BrowserConnectionSummary[]>(`${BROWSER_PATH}/connections`),
    control: (connectionId: string, sessionId: string, mode: 'human' | 'agent') =>
      client.request<unknown>(`${BROWSER_PATH}/control`, {
        method: 'POST',
        body: { id: connectionId, sessionId, mode },
      }),
    setController: (id: string, controller: LiveView['controller']) =>
      client.request<LiveView>(`${VIEWS_PATH}/${encodeURIComponent(id)}/control`, {
        method: 'POST',
        body: { controller },
      }),
    sendInput: (id: string, input: LiveViewInput) =>
      client.request<{ ok: true }>(`${VIEWS_PATH}/${encodeURIComponent(id)}/input`, {
        method: 'POST',
        body: input,
      }),
    async *frames(
      id: string,
      options: { signal?: AbortSignal } = {},
    ): AsyncIterable<LiveViewFrameEvent> {
      const response = await client.fetch(`${VIEWS_PATH}/${encodeURIComponent(id)}/frames`, {
        method: 'GET',
        signal: options.signal,
        headers: { accept: 'text/event-stream' },
      })
      if (!response.ok || !response.body) {
        throw new Error(`View frame stream failed (${response.status})`)
      }
      for await (const frame of parseJsonSseStream<unknown>(response.body)) {
        yield { event: frame.event, data: frame.data, id: frame.id }
      }
    },
  }
}

export type LiveViewApi = ReturnType<typeof createLiveViewApi>
