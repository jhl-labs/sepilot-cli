export type ComputerButton = 'left' | 'right' | 'middle'
export type ComputerModifier = 'ctrl' | 'alt' | 'shift' | 'meta'

export interface ComputerRect {
  x: number
  y: number
  width: number
  height: number
}

export interface ComputerWindowInfo {
  hwnd: number
  pid: number | null
  processName: string | null
  title: string
  bounds: ComputerRect | null
  foreground: boolean
}

export interface ComputerWindowTarget {
  hwnd?: number
  pid?: number
  title?: string
}

export interface ComputerFocusResult {
  hwnd: number
  pid: number | null
  processName: string | null
  title: string | null
  focused: boolean
  focusVerified: boolean
  foregroundHwnd: number
}

export interface ComputerCallOptions {
  signal?: AbortSignal
}

export interface ComputerCaptureRequest {
  path: string
  region?: ComputerRect
  maxEdge?: number
  format?: 'png' | 'jpeg'
}

export interface ComputerCaptureResult {
  width: number
  height: number
  region: ComputerRect
}

export interface ComputerClickRequest {
  x: number
  y: number
  button: ComputerButton
  clickCount: number
  modifiers: ComputerModifier[]
}

export interface ComputerMoveRequest {
  x: number
  y: number
  durationMs: number
  steps: number
}

export interface ComputerDragRequest {
  path: Array<{ x: number; y: number }>
  button: ComputerButton
  durationMs: number
  steps: number
}

export interface ComputerScrollRequest {
  x?: number
  y?: number
  deltaY: number
  deltaX: number
}

export interface ComputerTypeRequest {
  text: string
  paste?: boolean
  restoreClipboard: boolean
}

export interface ComputerTypeResult {
  chars: number
  paste: boolean
  restoreClipboard: boolean
  clipboardRestored: boolean
}

export interface ComputerKeyChord {
  modifiers: ComputerModifier[]
  key: string
}

export interface ComputerLaunchRequest {
  app: string
  path?: string
  waitMs: number
}

export interface ComputerLaunchResult {
  app: string
  executable: string
  path: string | null
  pid: number | null
  started: boolean
}

export interface ComputerElement {
  name: string
  controlType: string
  automationId: string
  bounds: { x: number; y: number; w: number; h: number } | null
  value?: string
  states?: string[]
}

export interface ComputerElementsRequest {
  target: ComputerWindowTarget
  controlTypes: string[]
  max: number
}

export interface ComputerElementsResult {
  hwnd: number | null
  pid: number | null
  controlTypes: string[]
  count: number
  truncated: boolean
  elements: ComputerElement[]
}

export interface ComputerCapabilityStatus {
  available: boolean
  reason?: string
  hint?: string
}

export interface ComputerBackendStatus {
  platform: NodeJS.Platform
  backend: string
  available: boolean
  capabilities: {
    screenshot: ComputerCapabilityStatus
    input: ComputerCapabilityStatus
    windows: ComputerCapabilityStatus
    elements: ComputerCapabilityStatus
    clipboard: ComputerCapabilityStatus
  }
  screen?: ComputerRect
  nativeScale?: number
  details?: Record<string, unknown>
}

export class ComputerBackendError extends Error {
  constructor(
    message: string,
    readonly code: string,
  ) {
    super(message)
    this.name = 'ComputerBackendError'
  }
}

export interface ComputerBackend {
  readonly id: string
  status(options?: ComputerCallOptions): Promise<ComputerBackendStatus>
  screenBounds(options?: ComputerCallOptions): Promise<ComputerRect>
  cursorPosition(options?: ComputerCallOptions): Promise<{ x: number; y: number } | null>
  listWindows(options?: ComputerCallOptions): Promise<ComputerWindowInfo[]>
  focusWindow(target: ComputerWindowTarget, options?: ComputerCallOptions): Promise<ComputerFocusResult>
  launchApp(request: ComputerLaunchRequest, options?: ComputerCallOptions): Promise<ComputerLaunchResult>
  capture(request: ComputerCaptureRequest, options?: ComputerCallOptions): Promise<ComputerCaptureResult>
  click(request: ComputerClickRequest, options?: ComputerCallOptions): Promise<void>
  moveMouse(request: ComputerMoveRequest, options?: ComputerCallOptions): Promise<void>
  drag(request: ComputerDragRequest, options?: ComputerCallOptions): Promise<void>
  scroll(request: ComputerScrollRequest, options?: ComputerCallOptions): Promise<void>
  typeText(request: ComputerTypeRequest, options?: ComputerCallOptions): Promise<ComputerTypeResult>
  pressKeys(chord: ComputerKeyChord, options?: ComputerCallOptions): Promise<void>
  listElements(request: ComputerElementsRequest, options?: ComputerCallOptions): Promise<ComputerElementsResult>
}

export function fitWithin(width: number, height: number, maxEdge: number | undefined): { width: number; height: number } {
  const longest = Math.max(width, height)
  if (!maxEdge || maxEdge <= 0 || longest <= maxEdge) return { width, height }
  const ratio = maxEdge / longest
  return {
    width: Math.max(1, Math.round(width * ratio)),
    height: Math.max(1, Math.round(height * ratio)),
  }
}

export function intersectRect(a: ComputerRect, b: ComputerRect): ComputerRect | null {
  const left = Math.max(a.x, b.x)
  const top = Math.max(a.y, b.y)
  const right = Math.min(a.x + a.width, b.x + b.width)
  const bottom = Math.min(a.y + a.height, b.y + b.height)
  if (right <= left || bottom <= top) return null
  return { x: left, y: top, width: right - left, height: bottom - top }
}

export function interpolatePath(
  path: ReadonlyArray<{ x: number; y: number }>,
  steps: number,
): Array<{ x: number; y: number }> {
  if (path.length < 2) return path.map((point) => ({ ...point }))
  const perSegment = Math.max(1, Math.round(steps / (path.length - 1)))
  const out: Array<{ x: number; y: number }> = []
  for (let segment = 0; segment < path.length - 1; segment++) {
    const from = path[segment]!
    const to = path[segment + 1]!
    for (let i = 1; i <= perSegment; i++) {
      const progress = i / perSegment
      out.push({
        x: Math.round(from.x + (to.x - from.x) * progress),
        y: Math.round(from.y + (to.y - from.y) * progress),
      })
    }
  }
  return out
}
