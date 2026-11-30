export type LiveViewKind = 'browser_tab' | 'embedded_browser' | 'screen' | 'app_window'
export type LiveViewController = 'agent' | 'human'

export interface LiveView {
  id: string
  kind: LiveViewKind
  title: string
  subtitle?: string
  sessionId?: string
  controller: LiveViewController
  createdAt: number
  lastFrameAt?: number
}

export type LiveViewInput =
  | { type: 'click'; x: number; y: number; button?: 'left' | 'right' | 'middle'; clickCount?: number }
  | { type: 'move'; x: number; y: number }
  | { type: 'scroll'; x: number; y: number; deltaY?: number; deltaX?: number }
  | { type: 'key'; keys: string[] }
  | { type: 'text'; text: string }

export interface LiveViewStill {
  viewId: string
  image: string
  width: number
  height: number
  capturedAt: number
}

export interface LiveViewRecord {
  id: string
  kind: LiveViewKind
  title: string
  subtitle?: string
  still: LiveViewStill
}
