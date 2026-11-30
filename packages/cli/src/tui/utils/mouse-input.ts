import { PassThrough } from 'node:stream'
import { StringDecoder } from 'node:string_decoder'

export interface MouseEvent {
  kind: 'wheel-up' | 'wheel-down' | 'wheel-left' | 'wheel-right' | 'press' | 'release' | 'move'
  x: number
  y: number
  button?: number
  modifiers: { shift: boolean; alt: boolean; ctrl: boolean }
}

export interface ParseResult {
  event: MouseEvent
  consumed: number
}

export interface TuiInputSource extends NodeJS.ReadableStream {
  isTTY?: boolean
  setRawMode?: (enabled: boolean) => unknown
  ref?: () => unknown
  unref?: () => unknown
  pause(): this
  resume(): this
  on(event: 'data', listener: (chunk: Buffer | string) => void): this
  off(event: 'data', listener: (chunk: Buffer | string) => void): this
  once(event: 'end' | 'close', listener: () => void): this
  once(event: 'error', listener: (error: Error) => void): this
  off(event: 'end' | 'close', listener: () => void): this
  off(event: 'error', listener: (error: Error) => void): this
}

export interface MouseAwareStdin {
  isTTY: boolean
  setRawMode(enabled: boolean): this
  ref(): this
  unref(): this
  pause(): this
  resume(): this
  once(event: 'end' | 'close', listener: () => void): this
  once(event: 'error', listener: (error: Error) => void): this
  on(event: 'data', listener: (chunk: Buffer | string) => void): this
  on(event: 'error', listener: (error: Error) => void): this
  on(event: 'mouse', listener: (event: MouseEvent) => void): this
  on(event: 'cursor-position', listener: (row: number) => void): this
  on(event: 'forward-delete', listener: () => void): this
  off(event: 'end' | 'close', listener: () => void): this
  off(event: 'error', listener: (error: Error) => void): this
  off(event: 'data', listener: (chunk: Buffer | string) => void): this
  off(event: 'mouse', listener: (event: MouseEvent) => void): this
  off(event: 'cursor-position', listener: (row: number) => void): this
  off(event: 'forward-delete', listener: () => void): this
  dispose(): void
}

const SGR_PREFIX = '\x1b[<'
const X10_PREFIX = '\x1b[M'
const SGR_RE = /^\x1b\[<(\d+);(\d+);(\d+)([Mm])/
const X10_RE = /^\x1b\[M([\s\S])([\s\S])([\s\S])/
const PARTIAL_MOUSE_PREFIX_RE = /^\x1b(?:\[(?:<[\d;]*|M[\s\S]{0,2})?)?$/
const KEY_RE = /\x1b\[(?:2[34]|[56])(?:;\d+)?~/
const PARTIAL_KEY_RE = /^(?:\x1b|\x1b\[|\x1b\[2|\x1b\[(?:2[34]|[56])(?:;\d*)?)$/
const CURSOR_REPORT_RE = /\x1b\[(\d{1,6});(\d{1,6})R/
const PARTIAL_CURSOR_REPORT_RE = /^\x1b\[\d{1,6}(?:;\d{0,6})?$/
const PASTE_START = '\x1b[200~'
const PASTE_END = '\x1b[201~'
const ESCAPE_SEQUENCE_TIMEOUT_MS = 30
const MOUSE_AWARE_STDIN_BRAND = Symbol('mouse-aware-stdin')
const WHEEL_KINDS = ['wheel-up', 'wheel-down', 'wheel-left', 'wheel-right'] as const

function buildMouseEvent(raw: number, x: number, y: number, isRelease: boolean): MouseEvent {
  const isMotion = (raw & 32) !== 0
  const isWheel = (raw & 64) !== 0
  const button = raw & 0b11
  const modifiers = {
    shift: (raw & 4) !== 0,
    alt: (raw & 8) !== 0,
    ctrl: (raw & 16) !== 0,
  }

  let kind: MouseEvent['kind']
  if (isWheel) {
    kind = WHEEL_KINDS[button]!
  } else if (isMotion) {
    kind = 'move'
  } else if (isRelease || button === 3) {
    kind = 'release'
  } else {
    kind = 'press'
  }

  const event: MouseEvent = { kind, x, y, modifiers }
  if (!isWheel) event.button = (raw & 128) !== 0 ? button + 8 : button
  return event
}

export function parseMouseSgr(buffer: string): ParseResult | null {
  const match = SGR_RE.exec(buffer)
  if (!match) return null

  const raw = Number(match[1])
  const x = Number(match[2])
  const y = Number(match[3])
  const trailer = match[4]

  return {
    event: buildMouseEvent(raw, x, y, trailer === 'm'),
    consumed: match[0].length,
  }
}

export function parseMouseX10(buffer: string): ParseResult | null {
  const match = X10_RE.exec(buffer)
  if (!match) return null

  const raw = match[1].charCodeAt(0) - 32
  const x = match[2].charCodeAt(0) - 32
  const y = match[3].charCodeAt(0) - 32

  return {
    event: buildMouseEvent(raw, x, y, false),
    consumed: match[0].length,
  }
}

export function parseMouseSequence(buffer: string): ParseResult | null {
  return parseMouseSgr(buffer) ?? parseMouseX10(buffer)
}

export function findNextMousePrefix(buffer: string): number {
  const sgrIndex = buffer.indexOf(SGR_PREFIX)
  const x10Index = buffer.indexOf(X10_PREFIX)
  if (sgrIndex < 0) return x10Index
  if (x10Index < 0) return sgrIndex
  return Math.min(sgrIndex, x10Index)
}

export function findPartialMousePrefixStart(buffer: string): number {
  for (let index = buffer.length - 1; index >= 0; index -= 1) {
    if (buffer[index] !== '\x1b') continue
    if (PARTIAL_MOUSE_PREFIX_RE.test(buffer.slice(index))) {
      return index
    }
  }

  return -1
}

function findPartialControlStart(buffer: string, captureMouse: boolean, captureCursorReports: boolean): number {
  for (let index = buffer.length - 1; index >= 0; index -= 1) {
    if (buffer[index] !== '\x1b') continue
    const tail = buffer.slice(index)
    if (PARTIAL_KEY_RE.test(tail) || PASTE_START.startsWith(tail)) return index
    if (captureMouse && PARTIAL_MOUSE_PREFIX_RE.test(tail)) return index
    if (captureCursorReports && PARTIAL_CURSOR_REPORT_RE.test(tail)) return index
  }
  return -1
}

const FORWARD_DELETE_RE = /^\x1b\[3(?:;\d+)?~$/
const CONTROL_KEY = String.raw`[\x00-\x1a\x1c-\x1f\x7f]|\x1b\[[0-9;]*[A-Za-z~]|\x1bO[A-Za-z]`
const ONLY_CONTROL_KEYS_RE = new RegExp(`^(?:${CONTROL_KEY})+$`)
const CONTROL_KEY_RE = new RegExp(CONTROL_KEY, 'g')

const ESCAPE_SEQUENCE_SPLIT_RE = /(\x1b\[[0-9;]*[A-Za-z~]|\x1bO[A-Za-z]|\x1b[^[O\x1b])/

export function splitControlKeys(text: string): string[] {
  if (ONLY_CONTROL_KEYS_RE.test(text)) return text.match(CONTROL_KEY_RE) ?? [text]
  return text.split(ESCAPE_SEQUENCE_SPLIT_RE).filter((piece) => piece !== '')
}

class MouseAwareStdinProxy extends PassThrough implements MouseAwareStdin {
  readonly isTTY: boolean
  readonly [MOUSE_AWARE_STDIN_BRAND] = true
  private readonly decoder = new StringDecoder('utf8')
  private buffer = ''
  private pasting = false
  private escapeFlushTimer: ReturnType<typeof setTimeout> | null = null
  private readonly handleData = (chunk: Buffer | string): void => {
    this.clearEscapeFlushTimer()
    const text = typeof chunk === 'string' ? chunk : this.decoder.write(chunk)
    this.buffer += text

    while (this.buffer.length > 0) {
      if (this.pasting) {
        const end = this.buffer.indexOf(PASTE_END)
        if (end < 0) break
        const through = end + PASTE_END.length
        this.write(this.buffer.slice(0, through))
        this.buffer = this.buffer.slice(through)
        this.pasting = false
        continue
      }
      const key = KEY_RE.exec(this.buffer)
      const cursor = this.captureCursorReports ? CURSOR_REPORT_RE.exec(this.buffer) : null
      const mouseIndex = this.captureMouse ? findNextMousePrefix(this.buffer) : -1
      const pasteIndex = this.buffer.indexOf(PASTE_START)
      const idx = Math.min(key?.index ?? Infinity, cursor?.index ?? Infinity,
        mouseIndex < 0 ? Infinity : mouseIndex, pasteIndex < 0 ? Infinity : pasteIndex)
      if (!Number.isFinite(idx)) {
        const keep = findPartialControlStart(this.buffer, this.captureMouse, this.captureCursorReports)
        if (keep >= 0) {
          this.forward(this.buffer.slice(0, keep))
          this.buffer = this.buffer.slice(keep)
          this.scheduleEscapeFlush()
        } else {
          this.forward(this.buffer)
          this.buffer = ''
        }
        break
      }

      if (idx > 0) {
        this.forward(this.buffer.slice(0, idx))
        this.buffer = this.buffer.slice(idx)
      }

      if (idx === pasteIndex) {
        this.pasting = true
        continue
      }
      if (key && idx === key.index) {
        this.forward(key[0])
        this.buffer = this.buffer.slice(key[0].length)
        continue
      }
      if (cursor && idx === cursor.index) {
        this.buffer = this.buffer.slice(cursor[0].length)
        this.emit('cursor-position', Number(cursor[1]))
        continue
      }

      const parsed = this.captureMouse ? parseMouseSequence(this.buffer) : null
      if (parsed) {
        this.emit('mouse', parsed.event)
        this.buffer = this.buffer.slice(parsed.consumed)
        continue
      }

      if (PARTIAL_MOUSE_PREFIX_RE.test(this.buffer)) {
        this.scheduleEscapeFlush()
        break
      }

      this.forward(this.buffer[0] ?? '')
      this.buffer = this.buffer.slice(1)
    }
  }

  private readonly handleEnd = (): void => {
    this.clearEscapeFlushTimer()
    this.buffer += this.decoder.end()
    if (this.buffer.length > 0) {
      this.forward(this.buffer)
      this.buffer = ''
    }
    this.end()
  }

  private readonly handleClose = (): void => {
    this.handleEnd()
  }

  private readonly handleError = (error: Error): void => {
    this.destroy(error)
  }

  constructor(
    private readonly source: TuiInputSource,
    private readonly captureMouse: boolean,
    private readonly captureCursorReports = false,
    private readonly separateForwardDelete = false,
  ) {
    super({ objectMode: true })
    this.isTTY = Boolean(source.isTTY)
    source.on('data', this.handleData)
    source.once('end', this.handleEnd)
    source.once('close', this.handleClose)
    source.once('error', this.handleError)
  }

  dispose(): void {
    this.clearEscapeFlushTimer()
    this.source.off('data', this.handleData)
    this.source.off('end', this.handleEnd)
    this.source.off('close', this.handleClose)
    this.source.off('error', this.handleError)
  }

  setRawMode(enabled: boolean): this {
    this.source.setRawMode?.(enabled)
    return this
  }

  ref(): this {
    this.source.ref?.()
    return this
  }

  unref(): this {
    this.source.unref?.()
    return this
  }

  override pause(): this {
    this.source.pause()
    return super.pause()
  }

  override resume(): this {
    this.source.resume()
    return super.resume()
  }

  private forward(text: string): void {
    if (!text) return
    for (const piece of splitControlKeys(text)) {
      if (this.separateForwardDelete && FORWARD_DELETE_RE.test(piece)) {
        this.emit('forward-delete')
        continue
      }
      this.write(piece)
    }
  }

  private scheduleEscapeFlush(): void {
    if (this.escapeFlushTimer) return
    this.escapeFlushTimer = setTimeout(() => {
      this.escapeFlushTimer = null
      if (this.buffer.length > 0) {
        this.forward(this.buffer)
        this.buffer = ''
      }
    }, ESCAPE_SEQUENCE_TIMEOUT_MS)
    this.escapeFlushTimer.unref?.()
  }

  private clearEscapeFlushTimer(): void {
    if (!this.escapeFlushTimer) return
    clearTimeout(this.escapeFlushTimer)
    this.escapeFlushTimer = null
  }
}

export interface StdinProxyOptions {
  separateForwardDelete?: boolean
}

export function createMouseAwareStdin(
  source: TuiInputSource,
  captureCursorReports = false,
  options: StdinProxyOptions = {},
): MouseAwareStdin {
  return new MouseAwareStdinProxy(source, true, captureCursorReports, options.separateForwardDelete)
}

export function createFunctionKeyAwareStdin(source: TuiInputSource, options: StdinProxyOptions = {}): MouseAwareStdin {
  return new MouseAwareStdinProxy(source, false, false, options.separateForwardDelete)
}

export function isMouseEventSource(stream: unknown): stream is MouseAwareStdin {
  return Boolean(
    (stream as { [MOUSE_AWARE_STDIN_BRAND]?: boolean } | null)?.[MOUSE_AWARE_STDIN_BRAND],
  )
}
