import chalk from 'chalk'
import { createLiveViewApi, type LiveView, type LiveViewApi, type LiveViewInput } from '@sepilotd/api-client'
import { DaemonClient } from '../client/http.js'
import {
  detectTerminalImageProtocol,
  encodeTerminalImage,
  terminalAcceptsImageMime,
  type TerminalImageProtocol,
} from '../utils/terminal-image.js'
import { parseViewKeyChord } from './views.js'

const CELL_ASPECT = 2
const STATUS_ROWS = 3

export function fitImageCells(
  width: number,
  height: number,
  maxColumns: number,
  maxRows: number,
): { columns: number; rows: number } {
  if (width <= 0 || height <= 0 || maxColumns <= 0 || maxRows <= 0) return { columns: 0, rows: 0 }
  let columns = maxColumns
  let rows = Math.round((columns * height) / width / CELL_ASPECT)
  if (rows > maxRows) {
    rows = maxRows
    columns = Math.round((rows * CELL_ASPECT * width) / height)
  }
  return { columns: Math.max(1, Math.min(columns, maxColumns)), rows: Math.max(1, Math.min(rows, maxRows)) }
}

export interface TerminalMouseEvent {
  kind: 'press' | 'release' | 'wheel-up' | 'wheel-down'
  button: 'left' | 'middle' | 'right' | null
  column: number
  row: number
}

export function parseSgrMouse(data: string): { events: TerminalMouseEvent[]; rest: string } {
  const events: TerminalMouseEvent[] = []
  const rest = data.replace(/\u001b\[<(\d+);(\d+);(\d+)([Mm])/g, (_match, code: string, x: string, y: string, final: string) => {
    const value = Number(code)
    const column = Number(x)
    const row = Number(y)
    if (value & 32) return ''
    if (value & 64) {
      events.push({ kind: (value & 1) === 0 ? 'wheel-up' : 'wheel-down', button: null, column, row })
      return ''
    }
    const button = (['left', 'middle', 'right'] as const)[value & 3] ?? null
    events.push({ kind: final === 'M' ? 'press' : 'release', button, column, row })
    return ''
  })
  return { events, rest }
}

export function cellToViewFraction(
  column: number,
  row: number,
  box: { columns: number; rows: number },
): { x: number; y: number } | null {
  if (column < 1 || row < 1 || column > box.columns || row > box.rows) return null
  return { x: (column - 0.5) / box.columns, y: (row - 0.5) / box.rows }
}

function percent(raw: string | undefined): number | null {
  const match = /^(\d+(?:\.\d+)?)%$/.exec(raw?.trim() ?? '')
  if (!match) return null
  const value = Number(match[1]) / 100
  return value <= 1 ? value : null
}

export function parseWatchCommand(line: string): LiveViewInput | { error: string } {
  const text = line.trim()
  const [verb = '', ...rest] = text.split(/\s+/)
  const argument = text.slice(verb.length).trim()
  switch (verb.toLowerCase()) {
    case 'type':
      return argument ? { type: 'text', text: argument } : { error: 'Usage: type <text>' }
    case 'key': {
      const keys = parseViewKeyChord(argument)
      return keys ? { type: 'key', keys } : { error: 'Usage: key <chord>, for example key ctrl+s' }
    }
    case 'enter':
      return { type: 'key', keys: ['enter'] }
    case 'click': {
      const x = percent(rest[0])
      const y = percent(rest[1])
      return x !== null && y !== null ? { type: 'click', x, y } : { error: 'Usage: click <x%> <y%>, or click on the picture' }
    }
    default:
      return { error: 'Commands: type <text> · key <chord> · enter · click <x%> <y%>' }
  }
}

export interface WatchInput {
  on(event: 'data', listener: (chunk: Buffer | string) => void): unknown
  off(event: 'data', listener: (chunk: Buffer | string) => void): unknown
  setRawMode?(mode: boolean): unknown
  resume(): unknown
  pause(): unknown
  isTTY?: boolean
}

export interface WatchOutput {
  write(text: string): unknown
  columns?: number
  rows?: number
}

export interface ViewWatchOptions {
  api: Pick<LiveViewApi, 'list' | 'still' | 'setController' | 'sendInput'>
  viewId: string
  input: WatchInput
  output: WatchOutput
  env: NodeJS.ProcessEnv
  pollMs?: number
}

const ESC = '\u001b'
const ENTER_SCREEN = `${ESC}[?1049h${ESC}[?25l${ESC}[2J`
const LEAVE_SCREEN = `${ESC}[?1000l${ESC}[?1006l${ESC}_Ga=d${ESC}\\${ESC}[?25h${ESC}[?1049l`
const MOUSE_ON = `${ESC}[?1000h${ESC}[?1006h`
const MOUSE_OFF = `${ESC}[?1000l${ESC}[?1006l`

export async function runViewWatch(options: ViewWatchOptions): Promise<void> {
  const { api, viewId, input, output, env } = options
  const pollMs = options.pollMs ?? 700
  const protocol: TerminalImageProtocol = detectTerminalImageProtocol(env)
  const format = protocol !== 'none' && !terminalAcceptsImageMime(env, 'image/jpeg') ? 'png' : 'jpeg'
  let view: LiveView | undefined
  let box = { columns: 0, rows: 0 }
  let tookControl = false
  let commandLine: string | null = null
  let message = ''
  let stopped = false
  let fetching = false
  let tick = 0
  let finish: () => void = () => {}
  const done = new Promise<void>((resolve) => {
    finish = resolve
  })

  const size = () => ({ columns: Math.max(20, output.columns ?? 80), rows: Math.max(6, output.rows ?? 24) })
  const controlling = () => view?.controller === 'human'

  const drawStatus = (): void => {
    const { rows } = size()
    const statusRow = Math.min(rows - STATUS_ROWS + 1, box.rows + 1)
    const holder = controlling() ? chalk.yellow('you control it') : 'the agent controls it'
    const lines = [
      `${chalk.bold(view?.title ?? viewId)} — ${holder}`,
      commandLine !== null
        ? `:${commandLine}`
        : controlling()
          ? 'click or scroll on the picture · : command · r hand back · q quit'
          : 't take control · q quit',
      message,
    ]
    output.write(lines.map((line, index) => `${ESC}[${statusRow + index};1H${ESC}[2K${line}`).join(''))
  }

  const draw = (image: string, width: number, height: number): void => {
    const { columns, rows } = size()
    box = fitImageCells(width, height, columns, rows - STATUS_ROWS)
    const match = /^data:image\/(?:jpeg|png);base64,(.+)$/s.exec(image)
    if (protocol === 'none' || !match) {
      box = { columns: 0, rows: 0 }
      output.write(`${ESC}[H${ESC}[2K${chalk.dim(`${width}x${height} frame — this terminal cannot show images (kitty, WezTerm, Ghostty, iTerm2 can).`)}`)
    } else {
      output.write(`${ESC}[H${protocol === 'kitty' ? `${ESC}_Ga=d${ESC}\\` : ''}${encodeTerminalImage(protocol, match[1]!, { width, height }, box)}`)
    }
    drawStatus()
  }

  const refresh = async (): Promise<void> => {
    if (stopped || fetching) return
    fetching = true
    try {
      if (tick++ % 4 === 0 || !view) {
        const found = (await api.list()).find((entry) => entry.id === viewId)
        if (!found) {
          message = 'The view is gone.'
          stop()
          return
        }
        setView(found)
      }
      const still = await api.still(viewId, { format, maxWidth: Math.min(1280, size().columns * 10) })
      if (!stopped) draw(still.image, still.width, still.height)
    } catch (error) {
      message = chalk.red(error instanceof Error ? error.message : String(error))
      drawStatus()
    } finally {
      fetching = false
    }
  }

  const setView = (next: LiveView): void => {
    const was = controlling()
    view = next
    if (controlling() !== was) output.write(controlling() ? MOUSE_ON : MOUSE_OFF)
  }

  const act = async (event: LiveViewInput): Promise<void> => {
    if (!controlling()) {
      message = 'Take control first (t).'
      drawStatus()
      return
    }
    try {
      await api.sendInput(viewId, event)
      message = ''
      void refresh()
    } catch (error) {
      message = chalk.red(error instanceof Error ? error.message : String(error))
      drawStatus()
    }
  }

  const control = async (controller: LiveView['controller']): Promise<void> => {
    try {
      setView(await api.setController(viewId, controller))
      if (controller === 'human') tookControl = true
      message = controller === 'human' ? "The agent's input is held until you hand it back." : 'Handed back to the agent.'
    } catch (error) {
      message = chalk.red(error instanceof Error ? error.message : String(error))
    }
    drawStatus()
  }

  const onData = (chunk: Buffer | string): void => {
    const { events, rest } = parseSgrMouse(chunk.toString())
    for (const event of events) {
      if (!controlling()) continue
      const at = cellToViewFraction(event.column, event.row, box)
      if (!at) continue
      if (event.kind === 'press' && event.button) void act({ type: 'click', ...at, button: event.button })
      if (event.kind === 'wheel-up' || event.kind === 'wheel-down') {
        void act({ type: 'scroll', ...at, deltaY: event.kind === 'wheel-up' ? 120 : -120 })
      }
    }
    for (const character of rest) {
      if (character === '\u0003') {
        stop()
        return
      }
      if (commandLine !== null) {
        if (character === '\r' || character === '\n') {
          const parsed = parseWatchCommand(commandLine)
          commandLine = null
          if ('error' in parsed) {
            message = parsed.error
            drawStatus()
          } else {
            void act(parsed)
          }
        } else if (character === ESC) {
          commandLine = null
          drawStatus()
        } else if (character === '\u007f' || character === '\b') {
          commandLine = commandLine.slice(0, -1)
          drawStatus()
        } else if (character >= ' ') {
          commandLine += character
          drawStatus()
        }
        continue
      }
      if (character === 'q') {
        stop()
        return
      }
      if (character === 't') void control('human')
      if (character === 'r') void control('agent')
      if (character === ':') {
        commandLine = ''
        drawStatus()
      }
    }
  }

  let timer: ReturnType<typeof setInterval> | undefined
  function stop(): void {
    if (stopped) return
    stopped = true
    if (timer) clearInterval(timer)
    input.off('data', onData)
    const release = tookControl && controlling()
      ? api.setController(viewId, 'agent').then(() => undefined, () => undefined)
      : Promise.resolve()
    void release.finally(() => {
      output.write(LEAVE_SCREEN)
      input.setRawMode?.(false)
      input.pause()
      finish()
    })
  }

  output.write(ENTER_SCREEN)
  input.setRawMode?.(true)
  input.resume()
  input.on('data', onData)
  await refresh()
  if (!stopped) timer = setInterval(() => void refresh(), pollMs)
  await done
  if (message && !controlling()) output.write(`${message}\n`)
}

export async function viewsWatchCommand(viewId: string, options: { url?: string } = {}): Promise<void> {
  if (!process.stdin.isTTY || !process.stdout.isTTY) {
    console.error(chalk.red('sepilot views watch needs an interactive terminal. Use sepilot views still/take/click/type/key instead.'))
    process.exit(1)
  }
  await runViewWatch({
    api: createLiveViewApi(new DaemonClient(options.url)),
    viewId,
    input: process.stdin,
    output: process.stdout,
    env: process.env,
  })
}
