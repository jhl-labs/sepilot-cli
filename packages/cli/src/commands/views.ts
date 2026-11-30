import { writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import chalk from 'chalk'
import {
  ApiHttpError,
  createLiveViewApi,
  type LiveView,
  type LiveViewApi,
  type LiveViewInput,
} from '@sepilotd/api-client'
import { DaemonClient } from '../client/http.js'
import { output } from '../output/formatter.js'

export interface ViewsCommandOptions {
  url?: string
  session?: string
  out?: string
  button?: string
  double?: boolean
  enter?: boolean
}

function api(options: ViewsCommandOptions): LiveViewApi {
  return createLiveViewApi(new DaemonClient(options.url))
}

function fail(message: string): never {
  console.error(chalk.red(message))
  process.exit(1)
}

async function attempt<T>(run: () => Promise<T>, viewId: string): Promise<T> {
  try {
    return await run()
  } catch (error) {
    if (error instanceof ApiHttpError && error.status === 404) {
      fail(`No view "${viewId}". List the current ones with: sepilot views list`)
    }
    if (error instanceof ApiHttpError && error.status === 409) {
      fail(`${error.message}. Take it over first with: sepilot views take ${viewId}`)
    }
    throw error
  }
}

export function parseViewCoordinate(raw: string, extent: number | undefined): number | null {
  const text = raw.trim()
  const percent = /^(\d+(?:\.\d+)?)%$/.exec(text)
  if (percent) {
    const value = Number(percent[1]) / 100
    return value <= 1 ? value : null
  }
  if (!/^\d+(?:\.\d+)?$/.test(text) || !extent || extent <= 0) return null
  const value = Number(text) / extent
  return value <= 1 ? value : null
}

export function viewCoordinateNeedsSize(raw: string): boolean {
  return !raw.trim().endsWith('%')
}

export function parseViewKeyChord(raw: string): string[] | null {
  const text = raw.trim()
  if (!text) return null
  const parts = text.split('+')
  if (text.endsWith('+')) {
    if (parts.at(-2) !== '') return null
    parts.splice(-2, 2, '+')
  }
  const keys = parts.map((part) => part.trim())
  return keys.every((key) => key.length > 0) && keys.length <= 5 ? keys : null
}

function describeView(view: LiveView): string {
  const holder = view.controller === 'human' ? chalk.yellow('you control it') : 'agent controls it'
  const session = view.sessionId ? ` session ${view.sessionId}` : ''
  return `${chalk.bold(view.id)}  ${view.kind}  ${view.title}${view.subtitle ? ` — ${view.subtitle}` : ''}  (${holder})${session}`
}

export async function viewsListCommand(options: ViewsCommandOptions = {}): Promise<void> {
  const views = await api(options).list(options.session)
  output(views, (list) =>
    list.length === 0 ? 'No shared screens right now.' : list.map(describeView).join('\n'),
  )
}

export async function viewsStillCommand(viewId: string, options: ViewsCommandOptions = {}): Promise<void> {
  const still = await attempt(() => api(options).still(viewId), viewId)
  const match = /^data:image\/(jpeg|png);base64,(.+)$/s.exec(still.image)
  if (!match) fail('The daemon returned an image this command cannot save.')
  const extension = match[1] === 'jpeg' ? 'jpg' : 'png'
  const path = resolve(options.out ?? `view-${viewId}.${extension}`)
  await writeFile(path, Buffer.from(match[2]!, 'base64'))
  output(
    { viewId, path, width: still.width, height: still.height, capturedAt: still.capturedAt },
    (saved) => `Saved ${saved.width}x${saved.height} screenshot to ${saved.path}`,
  )
}

export async function viewsControlCommand(
  viewId: string,
  controller: LiveView['controller'],
  options: ViewsCommandOptions = {},
): Promise<void> {
  const client = api(options)
  let view: LiveView
  try {
    view = await client.setController(viewId, controller)
  } catch (error) {
    if (error instanceof ApiHttpError && error.status === 404) {
      fail(`No view "${viewId}". List the current ones with: sepilot views list`)
    }
    if (error instanceof ApiHttpError && error.status === 409) {
      fail(`View "${viewId}" cannot be taken over; only the agent's own computer can.`)
    }
    throw error
  }
  output(view, (current) =>
    current.controller === 'human'
      ? chalk.yellow(`You control ${current.id}. The agent's input is held until: sepilot views release ${current.id}`)
      : chalk.green(`Handed ${current.id} back to the agent.`),
  )
}

async function send(viewId: string, input: LiveViewInput, options: ViewsCommandOptions, done: string): Promise<void> {
  await attempt(() => api(options).sendInput(viewId, input), viewId)
  output({ ok: true, viewId, input }, () => done)
}

async function resolvePoint(
  viewId: string,
  rawX: string,
  rawY: string,
  options: ViewsCommandOptions,
): Promise<{ x: number; y: number }> {
  let size: { width: number; height: number } | undefined
  if (viewCoordinateNeedsSize(rawX) || viewCoordinateNeedsSize(rawY)) {
    size = await attempt(() => api(options).still(viewId), viewId)
  }
  const x = parseViewCoordinate(rawX, size?.width)
  const y = parseViewCoordinate(rawY, size?.height)
  if (x === null || y === null) {
    fail(
      `"${rawX} ${rawY}" is not a point on the view. Use pixels of the saved screenshot` +
        `${size ? ` (${size.width}x${size.height})` : ''} or percentages such as 50% 50%.`,
    )
  }
  return { x, y }
}

export async function viewsClickCommand(
  viewId: string,
  rawX: string,
  rawY: string,
  options: ViewsCommandOptions = {},
): Promise<void> {
  const button = options.button?.trim().toLowerCase() ?? 'left'
  if (button !== 'left' && button !== 'right' && button !== 'middle') fail('--button must be left, right or middle.')
  const point = await resolvePoint(viewId, rawX, rawY, options)
  await send(
    viewId,
    { type: 'click', ...point, button, ...(options.double ? { clickCount: 2 } : {}) },
    options,
    `Clicked ${rawX} ${rawY}.`,
  )
}

export async function viewsScrollCommand(
  viewId: string,
  rawX: string,
  rawY: string,
  rawNotches: string,
  options: ViewsCommandOptions = {},
): Promise<void> {
  const notches = Number(rawNotches)
  if (!Number.isFinite(notches) || notches === 0 || Math.abs(notches) > 40) {
    fail('Scroll amount must be a non-zero number of wheel notches: positive scrolls down, negative up.')
  }
  const point = await resolvePoint(viewId, rawX, rawY, options)
  await send(viewId, { type: 'scroll', ...point, deltaY: -120 * notches }, options, `Scrolled ${rawNotches} at ${rawX} ${rawY}.`)
}

export async function viewsTypeCommand(
  viewId: string,
  textParts: string[],
  options: ViewsCommandOptions = {},
): Promise<void> {
  const text = textParts.join(' ')
  if (!text) fail('Usage: sepilot views type <viewId> <text...>')
  await send(viewId, { type: 'text', text }, options, `Typed ${text.length} characters.`)
  if (options.enter) await send(viewId, { type: 'key', keys: ['enter'] }, options, 'Pressed enter.')
}

export async function viewsKeyCommand(viewId: string, chord: string, options: ViewsCommandOptions = {}): Promise<void> {
  const keys = parseViewKeyChord(chord)
  if (!keys) fail('Give one key or a chord such as enter, ctrl+s or ctrl+shift+t.')
  await send(viewId, { type: 'key', keys }, options, `Pressed ${keys.join('+')}.`)
}
