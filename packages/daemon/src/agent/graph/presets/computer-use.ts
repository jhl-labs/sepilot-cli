import { structuredToolFailureCode } from '../../../providers/thinking-policy.js'
import { stopReasonNoProgress, stopReasonUserActionRequired } from '../../stop-reason.js'
import { actionProgressOnlyReply } from '../../action-progress.js'
import { readFile, stat } from 'node:fs/promises'
import type { ContentPart, Message } from '@sepilotd/core'
import { AgentGraph } from '../engine.js'
import type { Deps } from '../nodes.js'
import type { AgentState, AgentToolResultSummary, GraphExecutionContext } from '../types.js'
import * as N from '../nodes.js'
import { withGraphPrerequisite } from './prerequisite.js'
import { isProviderModelImageInputRejected } from '../../../providers/vision-capability-state.js'
import { raceWithAbort } from '../../../abort.js'
import {
  buildComputerActionReviewRequest,
  COMPUTER_ACTION_REVIEW_PREFIX,
  isComputerActionApproval,
  MAX_COMPUTER_ACTION_REVIEW_HOLDS,
  parseComputerActionReviewMode,
  reviewComputerAction,
  REVIEWED_COMPUTER_ACTIONS,
} from './computer-action-review.js'

const computerUsePrompt = [
  'You are a computer-use agent that operates the desktop GUI of this machine (Windows, macOS, or Linux) through screenshots, mouse, and keyboard.',
  'Operate slowly and visibly: list or focus the target window, observe the screen, take at most one GUI action, wait briefly, then observe again.',
  'Open applications with computer.launch_app, by generic role (notepad, calculator, paint, explorer) or by the name of an installed application, then observe before typing or clicking.',
  'If a computer.* tool reports a permission, display, or dependency problem, call computer.status once and relay its hint to the user; do not retry the failing action.',
  'When the user explicitly wants a site, page, link, or map shown in their real desktop browser, use computer.open_url. It opens the default system browser visibly and requires human approval; browser.navigate remains the headless inspection tool.',
  'When typing into a known target, pass hwnd or pid from the latest computer.launch_app, computer.focus_window, computer.list_windows, or computer.observe result so the tool can refocus the intended window before input.',
  'Use only computer.* tools for GUI control unless the user explicitly asks for supporting file, terminal, or web work.',
  'For web search, source comparison, or research tasks, prefer available web/browser/search/extraction tools over slow manual GUI navigation unless the user specifically wants visible desktop interaction.',
  'Never enter passwords, payment details, two-factor codes, or sensitive personal data. Never click destructive, purchase, send, or irreversible controls without explicit user confirmation.',
  'When an observation result lists `elements` (`Type "name" @x,y`), those x,y are exact click points in the same screenshot: to click one of them, call computer.click with element set to its name (for example element: "Close") instead of x/y, which clicks its exact centre. Estimate x/y from the image only for targets that are not listed. A computer.click result names the listed control it landed on (`target`), or the listed controls it just missed (`nearbyTargets`); after a miss, click the control you meant by element.',
  'Coordinates for computer.click, computer.move_mouse, computer.drag, and computer.scroll are pixel positions in the most recent screenshot (top-left is 0,0); never add window or screen offsets yourself. Bounds returned by computer.list_windows and computer.list_elements are absolute screen coordinates: pass space:"screen" when you use them. To read small text or dense controls, call computer.observe with a region to zoom in. Use computer.move_mouse for hover states and computer.drag for sliders, selections, and canvas-like interactions. If the target is unclear, ask the user instead of guessing.',
  'When the task is complete, summarize what changed and any uncertainty.',
].join(' ')

const COMPUTER_OBSERVATION_MESSAGE_PREFIX = '[Computer observation '
const MAX_SCREENSHOT_BYTES = 20 * 1024 * 1024
const MAX_INJECTED_OBSERVATION_MESSAGES = 3
const MAX_TRACKED_OBSERVATION_IDS = 32
const COMPUTER_GUI_ACTION_TOOLS = new Set([
  'computer.launch_app',
  'computer.open_url',
  'computer.focus_window',
  'computer.move_mouse',
  'computer.click',
  'computer.drag',
  'computer.type_text',
  'computer.hotkey',
  'computer.scroll',
])
const COMPUTER_OBSERVATION_TOOLS = new Set([
  'computer.list_windows',
  'computer.list_elements',
  'computer.observe',
  'computer.wait',
  'computer.status',
])
const COMPUTER_FOREGROUND_AUTO_OBSERVE_TOOLS = new Set([
  'computer.launch_app',
  'computer.open_url',
  'computer.focus_window',
  'computer.move_mouse',
  'computer.drag',
  'computer.type_text',
  'computer.hotkey',
])

function isComputerTool(name: string): boolean {
  return name.startsWith('computer.')
}

function hasComputerObservationToolBeforeAction(state: AgentState, actionIndex: number): boolean {
  return state.toolCalls
    .slice(0, actionIndex)
    .some((toolCall) => COMPUTER_OBSERVATION_TOOLS.has(toolCall.name))
}

interface ComputerObservation {
  observationId: string
  path: string
  mimeType: string
  width?: number
  height?: number
  originX?: number
  originY?: number
  capturedAt?: string
  coordinateSystem?: string
  screen?: ComputerRect
  scope?: string
  note?: string
  foregroundWindow?: {
    hwnd?: number
    pid?: number
    processName?: string
    title?: string
    bounds?: ComputerRect
  }
  cursor?: {
    x?: number
    y?: number
  }
}

interface ComputerRect {
  x?: number
  y?: number
  width?: number
  height?: number
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

function parseString(value: unknown): string | undefined {
  return typeof value === 'string' && value.length > 0 ? value : undefined
}

function parseNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

function parseForegroundWindow(value: unknown): ComputerObservation['foregroundWindow'] {
  if (!isRecord(value)) return undefined
  const foregroundWindow = {
    hwnd: parseNumber(value.hwnd),
    pid: parseNumber(value.pid),
    processName: parseString(value.processName),
    title: parseString(value.title),
    bounds: parseRect(value.bounds),
  }
  return foregroundWindow.hwnd !== undefined ||
    foregroundWindow.pid !== undefined ||
    foregroundWindow.processName ||
    foregroundWindow.title ||
    foregroundWindow.bounds
    ? foregroundWindow
    : undefined
}

function parseRect(value: unknown): ComputerRect | undefined {
  if (!isRecord(value)) return undefined
  const rect = {
    x: parseNumber(value.x),
    y: parseNumber(value.y),
    width: parseNumber(value.width),
    height: parseNumber(value.height),
  }
  return rect.x !== undefined &&
    rect.y !== undefined &&
    rect.width !== undefined &&
    rect.height !== undefined
    ? rect
    : undefined
}

function parseCursor(value: unknown): ComputerObservation['cursor'] {
  if (!isRecord(value)) return undefined
  const cursor = {
    x: parseNumber(value.x),
    y: parseNumber(value.y),
  }
  return cursor.x !== undefined && cursor.y !== undefined ? cursor : undefined
}

function parseComputerObservation(output: string): ComputerObservation | null {
  try {
    const parsed = JSON.parse(output)
    if (!isRecord(parsed)) return null

    const observationId = parseString(parsed.observationId)
    const path = parseString(parsed.path)
    if (!observationId || !path) return null

    return {
      observationId,
      path,
      mimeType: parseString(parsed.mimeType) ?? 'image/png',
      width: parseNumber(parsed.width),
      height: parseNumber(parsed.height),
      originX: parseNumber(parsed.originX),
      originY: parseNumber(parsed.originY),
      capturedAt: parseString(parsed.capturedAt),
      coordinateSystem: parseString(parsed.coordinateSystem),
      screen: parseRect(parsed.screen),
      scope: parseString(parsed.scope),
      note: parseString(parsed.note),
      foregroundWindow: parseForegroundWindow(parsed.foregroundWindow),
      cursor: parseCursor(parsed.cursor),
    }
  } catch {
    return null
  }
}

function findLatestUninjectedObservation(state: AgentState): ComputerObservation | null {
  const injected = new Set(state.computerUseObservationIds ?? [])
  for (const result of [...(state.recentToolResults ?? [])].reverse()) {
    if (result.toolName !== 'computer.observe' || result.status !== 'success') {
      continue
    }
    const observation = parseComputerObservation(result.output)
    if (observation && !injected.has(observation.observationId)) {
      return observation
    }
  }
  return null
}

function markObservationHandled(state: AgentState, observationId: string): void {
  state.computerUseObservationIds = [
    ...(state.computerUseObservationIds ?? []).filter((id) => id !== observationId),
    observationId,
  ].slice(-MAX_TRACKED_OBSERVATION_IDS)
}

function isComputerObservationMessage(message: Message): boolean {
  if (message.role !== 'user' || !Array.isArray(message.content)) {
    return false
  }
  const firstText = message.content.find((part) => part.type === 'text')
  return (
    firstText?.type === 'text' && firstText.text.startsWith(COMPUTER_OBSERVATION_MESSAGE_PREFIX)
  )
}

const GENERIC_OBSERVE_IMAGE_PREFIX = '[Visual output from computer.observe]'

function dropGenericObserveImageMessages(messages: Message[]): Message[] {
  return messages.filter((message) => {
    if (message.role !== 'user' || !Array.isArray(message.content)) return true
    const firstText = message.content.find((part) => part.type === 'text')
    return !(firstText?.type === 'text' && firstText.text.startsWith(GENERIC_OBSERVE_IMAGE_PREFIX))
  })
}

function trimInjectedObservationMessages(messages: Message[]): Message[] {
  const observationIndexes = messages
    .map((message, index) => (isComputerObservationMessage(message) ? index : -1))
    .filter((index) => index >= 0)

  if (observationIndexes.length <= MAX_INJECTED_OBSERVATION_MESSAGES) {
    return messages
  }

  const keep = new Set(observationIndexes.slice(-MAX_INJECTED_OBSERVATION_MESSAGES))
  return messages.filter(
    (message, index) => !isComputerObservationMessage(message) || keep.has(index),
  )
}

function buildObservationText(observation: ComputerObservation): string {
  const originX = observation.originX ?? 0
  const originY = observation.originY ?? 0
  const foreground = observation.foregroundWindow
    ? formatForegroundWindow(observation.foregroundWindow)
    : undefined
  return [
    `${COMPUTER_OBSERVATION_MESSAGE_PREFIX}${observation.observationId}]`,
    observation.width && observation.height
      ? `Screenshot size: ${observation.width}x${observation.height}.`
      : '',
    observation.scope ? `Observation scope: ${observation.scope}.` : '',
    ...(usesScreenshotPixels(observation)
      ? [
          'Coordinate system: screenshot-pixels. Give computer.click / move_mouse / drag / scroll the pixel position inside this image (top-left is 0,0).',
          observation.screen
            ? `This image shows screen region ${formatRect(observation.screen)}; the mapping to the screen is applied for you.`
            : '',
        ]
      : [
          `Coordinate system: ${observation.coordinateSystem ?? 'absolute-screen-pixels'}.`,
          `Screen origin: (${originX}, ${originY}). Use absolute screen pixel coordinates for computer.click.`,
        ]),
    foreground ? `Foreground window: ${foreground}.` : '',
    observation.foregroundWindow?.bounds
      ? `Foreground bounds${usesScreenshotPixels(observation) ? ' (absolute screen coordinates)' : ''}: ${formatRect(observation.foregroundWindow.bounds)}.`
      : '',
    observation.cursor?.x !== undefined && observation.cursor.y !== undefined
      ? `Cursor position: (${observation.cursor.x}, ${observation.cursor.y}).`
      : '',
    observation.capturedAt ? `Captured at: ${observation.capturedAt}.` : '',
    observation.note ? `Observation note: ${observation.note}.` : '',
  ]
    .filter(Boolean)
    .join('\n')
}

function usesScreenshotPixels(observation: ComputerObservation): boolean {
  return observation.coordinateSystem === 'screenshot-pixels'
}

function isOutsideObservation(observation: ComputerObservation, x: unknown, y: unknown): boolean {
  if (typeof x !== 'number' || typeof y !== 'number') return false
  if (!observation.width || !observation.height) return false
  const originX = usesScreenshotPixels(observation) ? 0 : (observation.originX ?? 0)
  const originY = usesScreenshotPixels(observation) ? 0 : (observation.originY ?? 0)
  return (
    x < originX || y < originY || x >= originX + observation.width || y >= originY + observation.height
  )
}

function dragPoints(args: Record<string, unknown>): unknown[][] {
  if (Array.isArray(args.path)) {
    return args.path.map((point) => (isRecord(point) ? [point.x, point.y] : [undefined, undefined]))
  }
  return [[args.fromX, args.fromY], [args.toX, args.toY]]
}

function formatForegroundWindow(
  foregroundWindow: NonNullable<ComputerObservation['foregroundWindow']>,
): string {
  const title = foregroundWindow.title ?? 'Untitled window'
  const meta = [
    foregroundWindow.processName,
    foregroundWindow.pid !== undefined ? `pid ${foregroundWindow.pid}` : '',
    foregroundWindow.hwnd !== undefined ? `hwnd ${foregroundWindow.hwnd}` : '',
  ].filter(Boolean)
  return meta.length > 0 ? `${title} (${meta.join(', ')})` : title
}

function formatRect(rect: ComputerRect): string {
  return `x=${rect.x}, y=${rect.y}, width=${rect.width}, height=${rect.height}`
}

function appendObservationUnavailableMessage(
  state: AgentState,
  observation: ComputerObservation,
  reason: string,
): void {
  state.messages.push({
    role: 'system',
    content: [
      `[Computer observation unavailable ${observation.observationId}]`,
      reason,
      'Call computer.observe again before choosing visual coordinates.',
    ].join('\n'),
  })
}

export async function injectComputerObservationContext(state: AgentState): Promise<AgentState> {
  state.messages = dropGenericObserveImageMessages(state.messages)
  const observation = findLatestUninjectedObservation(state)
  if (!observation) return state

  try {
    const file = await stat(observation.path)
    if (!file.isFile()) {
      markObservationHandled(state, observation.observationId)
      appendObservationUnavailableMessage(
        state,
        observation,
        `Observation path is not a file: ${observation.path}`,
      )
      return state
    }
    if (file.size > MAX_SCREENSHOT_BYTES) {
      markObservationHandled(state, observation.observationId)
      appendObservationUnavailableMessage(
        state,
        observation,
        `Screenshot is too large for model context: ${file.size} bytes.`,
      )
      return state
    }

    const data = await readFile(observation.path)
    const encoded = data.toString('base64')
    const unchangedAfter = actionWithoutVisibleEffect(state, observation.observationId, encoded)
    const content: ContentPart[] = [
      {
        type: 'text',
        text: [
          buildObservationText(observation),
          unchangedAfter
            ? `Unchanged: this screenshot is identical to the previous one, so the last action (${unchangedAfter}) changed nothing visible. Do not repeat it unchanged; check its result for the control it landed on, or try a different step.`
            : '',
        ].filter(Boolean).join('\n'),
      },
      {
        type: 'image',
        source: {
          type: 'base64',
          mediaType: observation.mimeType,
          data: encoded,
        },
      },
    ]
    state.messages.push({ role: 'user', content })
    state.messages = trimInjectedObservationMessages(state.messages)
    markObservationHandled(state, observation.observationId)
  } catch (error) {
    markObservationHandled(state, observation.observationId)
    appendObservationUnavailableMessage(
      state,
      observation,
      error instanceof Error ? error.message : String(error),
    )
  }

  return state
}

function actionWithoutVisibleEffect(state: AgentState, observationId: string, encoded: string): string | null {
  let previous: string | null = null
  for (let index = state.messages.length - 1; index >= 0 && previous === null; index--) {
    const message = state.messages[index]!
    if (!isComputerObservationMessage(message) || !Array.isArray(message.content)) continue
    for (const part of message.content) {
      if (part.type === 'image' && part.source.type === 'base64') previous = part.source.data
    }
  }
  if (previous === null || previous !== encoded) return null
  const results = computerResults(state)
  const current = results.findIndex((result) => result.toolName === 'computer.observe'
    && parseComputerObservation(result.output)?.observationId === observationId)
  for (let index = (current < 0 ? results.length : current) - 1; index >= 0; index--) {
    const result = results[index]!
    if (result.toolName === 'computer.observe' && result.status === 'success') return null
    if (result.status === 'success' && result.toolName && COMPUTER_GUI_ACTION_TOOLS.has(result.toolName)) {
      return result.toolName
    }
  }
  return null
}

function computerResults(state: AgentState) {
  const results = new Map<string, AgentToolResultSummary>()
  for (const entry of state.toolCallHistory ?? []) {
    if (entry.toolCallId) results.set(entry.toolCallId, {
      toolCallId: entry.toolCallId, toolName: entry.tool, status: entry.status, output: entry.output ?? '',
    })
  }
  for (const result of [...state.toolResults, ...(state.recentToolResults ?? [])]) results.set(result.toolCallId, result)
  return [...results.values()]
}

function latestGuiActionAwaitingObservation(state: AgentState): string | null {
  let actionIndex = -1
  let actionToolName: string | null = null

  const results = computerResults(state)
  for (const [index, result] of results.entries()) {
    if (
      result.status === 'success' &&
      result.toolName &&
      COMPUTER_GUI_ACTION_TOOLS.has(result.toolName)
    ) {
      actionIndex = index
      actionToolName = result.toolName
    }
  }

  if (actionIndex < 0 || !actionToolName) return null

  const observedAfterAction = results
    .slice(actionIndex + 1)
    .some((result) => result.toolName === 'computer.observe' && result.status === 'success' && parseComputerObservation(result.output))
  return observedAfterAction ? null : actionToolName
}

const FOREGROUND_OBSERVE_PADDING = 160

function pointerActedInsideForeground(
  state: AgentState,
  actionResult: AgentToolResultSummary | undefined,
): boolean {
  if (!actionResult) return false
  let point: { x: number; y: number } | null = null
  try {
    const parsed = JSON.parse(actionResult.output) as { screenX?: unknown; screenY?: unknown }
    if (typeof parsed.screenX === 'number' && typeof parsed.screenY === 'number') {
      point = { x: parsed.screenX, y: parsed.screenY }
    }
  } catch {
    point = null
  }
  if (!point) return false
  for (const result of computerResults(state).reverse()) {
    if (result.toolName !== 'computer.observe' || result.status !== 'success') continue
    const bounds = parseComputerObservation(result.output)?.foregroundWindow?.bounds
    if (!bounds) return false
    return (
      point.x >= bounds.x! && point.y >= bounds.y!
      && point.x < bounds.x! + bounds.width! && point.y < bounds.y! + bounds.height!
    )
  }
  return false
}

export async function queueComputerUsePostActionObservation(
  state: AgentState,
): Promise<AgentState> {
  const actionToolName = latestGuiActionAwaitingObservation(state)
  if (!actionToolName) return state
  const results = computerResults(state)
  const lastAction = results.findLastIndex(result => result.toolName === actionToolName && result.status === 'success')
  const attempts = results.slice(lastAction + 1).filter(result => result.toolName === 'computer.observe')
  const lastAttempt = attempts.at(-1)
  const receipt = state.toolCallHistory?.find(entry => entry.toolCallId === lastAttempt?.toolCallId)
  const failureCode = receipt?.failureCode ?? structuredToolFailureCode(lastAttempt?.output)
  if (attempts.length >= 2 || receipt?.blocked || failureCode?.endsWith('_PERMANENT')) {
    const reason = 'INCOMPLETE: 화면 동작 후 관측에 실패해 결과를 확인하지 못했습니다. 화면 캡처 연결을 복구한 뒤 현재 상태부터 다시 확인해야 합니다.'
    state.toolCalls = []
    state.shouldStop = true
    state.output = reason
    state.stopReason = stopReasonUserActionRequired(reason)
    return state
  }
  const actionResult = results[lastAction]
  const scope = attempts.length > 0
    ? receipt?.input.scope === 'foreground' ? 'desktop' : 'foreground'
    : COMPUTER_FOREGROUND_AUTO_OBSERVE_TOOLS.has(actionToolName) || pointerActedInsideForeground(state, actionResult)
      ? 'foreground'
      : undefined

  state.toolCalls = [
    {
      id: `computer-auto-observe-${state.iteration}-${results.length}`,
      name: 'computer.observe',
      arguments: {
        note: `after ${actionToolName}`,
        ...(scope ? { scope } : {}),
        ...(scope === 'foreground' ? { padding: FOREGROUND_OBSERVE_PADDING } : {}),
        settle: true,
        elements: true,
      },
    },
  ]
  return state
}

function freshVisualObservation(state: AgentState): ComputerObservation | null {
  for (const result of computerResults(state).reverse()) {
    if (result.toolName && COMPUTER_GUI_ACTION_TOOLS.has(result.toolName)) return null
    if (result.toolName !== 'computer.observe') continue
    const observation = result.status === 'success' ? parseComputerObservation(result.output) : null
    if (!observation) return null
    const attached = state.messages.some((message) => isComputerObservationMessage(message)
      && Array.isArray(message.content)
      && message.content.some((part) => part.type === 'image')
      && message.content.some((part) => part.type === 'text'
        && part.text.startsWith(`${COMPUTER_OBSERVATION_MESSAGE_PREFIX}${observation.observationId}]`)))
    return attached ? observation : null
  }
  return null
}

export async function enforceSingleComputerGuiAction(state: AgentState): Promise<AgentState> {
  const firstActionIndex = state.toolCalls.findIndex((toolCall) =>
    COMPUTER_GUI_ACTION_TOOLS.has(toolCall.name),
  )
  if (firstActionIndex < 0) return state

  const mustInspectPriorObservation = hasComputerObservationToolBeforeAction(
    state,
    firstActionIndex,
  )
  const action = state.toolCalls[firstActionIndex]!
  const needsScreen = !['computer.launch_app', 'computer.open_url', 'computer.focus_window'].includes(action.name)
  const observation = freshVisualObservation(state)
  const points = action.name === 'computer.drag'
    ? dragPoints(action.arguments)
    : ['computer.click', 'computer.move_mouse', 'computer.scroll'].includes(action.name)
      ? [[action.arguments.x, action.arguments.y]] : []
  const outsideObservation = observation && action.arguments.space !== 'screen'
    && points.some(([x, y]) => isOutsideObservation(observation, x, y))
  if (outsideObservation && !mustInspectPriorObservation) {
    state.toolCalls = [...state.toolCalls.slice(0, firstActionIndex), {
      id: `computer-bounds-observe-${state.iteration}-${state.toolResults.length}`,
      name: 'computer.observe', arguments: { scope: 'desktop', note: 'requested coordinates are outside the observed screen region', elements: true },
    }]
    state.messages.push({ role: 'system', content: 'Deferred GUI input: requested coordinates are outside the last screenshot. Inspect the desktop image and choose coordinates inside its bounds; do not reuse the deferred action blindly.' })
    return state
  }

  if (needsScreen && !mustInspectPriorObservation && !observation) {
    state.toolCalls = [...state.toolCalls.slice(0, firstActionIndex), {
      id: `computer-required-observe-${state.iteration}-${state.toolResults.length}`,
      name: 'computer.observe', arguments: { note: 'fresh screenshot required before GUI input', elements: true },
    }]
    state.messages.push({ role: 'system', content: 'Deferred GUI input: inspect a successful, current screenshot before choosing the next action.' })
    return state
  }
  const keepCount = mustInspectPriorObservation ? firstActionIndex : firstActionIndex + 1
  const keptToolCalls = state.toolCalls.slice(0, keepCount)
  const deferredToolCalls = state.toolCalls.slice(keepCount)
  if (deferredToolCalls.length === 0) return state

  const deferredComputerTools = deferredToolCalls
    .filter((toolCall) => isComputerTool(toolCall.name))
    .map((toolCall) => toolCall.name)
  if (deferredComputerTools.length === 0) return state

  state.toolCalls = keptToolCalls
  state.messages.push({
    role: 'system',
    content: [
      '[Computer-use safety guard]',
      mustInspectPriorObservation
        ? 'Deferred GUI actions until the model inspects the requested window/screen observation result.'
        : 'Deferred additional computer-use calls after the first GUI action. Observe the screen before choosing the next action.',
      `Deferred tools: ${deferredComputerTools.join(', ')}.`,
    ].join('\n'),
  })
  return state
}

function latestObservationParts(state: AgentState): ContentPart[] | null {
  for (let index = state.messages.length - 1; index >= 0; index--) {
    const message = state.messages[index]!
    if (!isComputerObservationMessage(message) || !Array.isArray(message.content)) continue
    if (!message.content.some((part) => part.type === 'image')) continue
    return message.content
  }
  return null
}

function countHeldActions(state: AgentState): number {
  return state.messages.filter((message) => message.role === 'system'
    && typeof message.content === 'string'
    && message.content.startsWith(`${COMPUTER_ACTION_REVIEW_PREFIX} Not executed`)).length
}

export function createComputerActionReviewNode(
  deps: Pick<Deps, 'provider'>,
  env: () => NodeJS.ProcessEnv = () => process.env,
) {
  return async (state: AgentState, context?: GraphExecutionContext): Promise<AgentState> => {
    const settings = env()
    if (parseComputerActionReviewMode(settings.SEPILOTD_COMPUTER_ACTION_REVIEW) === 'off') return state
    const index = state.toolCalls.findIndex((toolCall) => REVIEWED_COMPUTER_ACTIONS.has(toolCall.name))
    if (index < 0) return state
    const action = state.toolCalls[index]!

    const mainModel = context?.agentContext.model ?? deps.provider.models[0]?.id ?? ''
    const override = settings.SEPILOTD_COMPUTER_ACTION_REVIEW_MODEL?.trim()
    const overrideInfo = override ? deps.provider.models.find((model) => model.id === override) : undefined
    const model = overrideInfo?.capabilities.vision === true ? overrideInfo.id : mainModel
    const sessionId = context?.agentContext.sessionId
    const { verdict, response } = await reviewComputerAction({
      provider: deps.provider,
      request: buildComputerActionReviewRequest({
        model,
        task: state.input,
        action,
        observation: latestObservationParts(state),
      }),
      signal: context?.signal,
      ...(sessionId ? { sessionId } : {}),
    })
    if (response) {
      state.totalUsage.inputTokens += response.usage.inputTokens
      state.totalUsage.outputTokens += response.usage.outputTokens
      if (context) N.recordUsage(deps as Deps, context, model, response.usage)
    }
    if (verdict.decision === 'allow') return state

    let held = verdict.reason
    if (verdict.decision === 'ask') {
      if (context?.requestQuestion && sessionId) {
        const answer = await raceWithAbort(context.requestQuestion({
          sessionId,
          prompt: [
            'The agent wants to perform an action on the computer that needs your confirmation.',
            `Action: ${action.name} ${JSON.stringify(action.arguments ?? {})}`,
            `Why it was flagged: ${verdict.reason}`,
            'Allow it?',
          ].join('\n'),
          choices: ['Allow', 'Deny'],
        }), context.signal, 'Action confirmation aborted')
        if (isComputerActionApproval(answer)) {
          state.messages.push({
            role: 'system',
            content: `${COMPUTER_ACTION_REVIEW_PREFIX} The user confirmed ${action.name}; it runs now.`,
          })
          return state
        }
        held = `${verdict.reason} The user did not confirm it.`
      } else {
        held = `${verdict.reason} It needs the user's confirmation and no one can be asked in this run.`
      }
    }

    state.toolCalls = state.toolCalls.slice(0, index)
    state.messages.push({
      role: 'system',
      content: [
        `${COMPUTER_ACTION_REVIEW_PREFIX} Not executed: ${action.name}. ${held}`,
        'Do not repeat this action or work around the review. Take a different step toward the task, or stop and tell the user what needs their decision.',
      ].join('\n'),
    })
    if (countHeldActions(state) >= MAX_COMPUTER_ACTION_REVIEW_HOLDS) {
      const reason = `INCOMPLETE: ${MAX_COMPUTER_ACTION_REVIEW_HOLDS} actions were held back by the action review. Last: ${action.name} — ${held}`
      state.toolCalls = []
      state.output = reason
      state.shouldStop = true
      state.stopReason = stopReasonUserActionRequired(reason)
    }
    return state
  }
}

export async function verifyComputerUseCompletion(state: AgentState): Promise<AgentState> {
  const announced = actionProgressOnlyReply(state.output)
  if (announced) {
    state.output = `INCOMPLETE: ${announced.summary} (${announced.nextStep})`
    state.shouldStop = true
    state.stopReason = stopReasonNoProgress({ layer: 'provider' })
    return state
  }
  const acted = computerResults(state).some(result => result.status === 'success' && result.toolName && COMPUTER_GUI_ACTION_TOOLS.has(result.toolName))
  if (acted && !freshVisualObservation(state)) {
    const reason = 'INCOMPLETE: 마지막 화면 동작의 결과를 확인할 수 있는 이미지가 없습니다. 화면을 다시 관측한 뒤 완료 여부를 판단해야 합니다.'
    state.output = reason
    state.shouldStop = true
    state.stopReason = stopReasonUserActionRequired(reason)
  }
  return state
}

export function buildComputerUseGraph(deps: Deps) {
  const agentDeps = {
    ...deps,
    systemPrompt: [deps.systemPrompt ?? '', computerUsePrompt].filter(Boolean).join('\n\n'),
  }

  const agentNode = N.agent(agentDeps)

  const graph = new AgentGraph()
    .setStart('vision_guard')
    .addNode('vision_guard', async (state: AgentState) => state)
    .addEdge('vision_guard', 'context_manager')
    .addNode('context_manager', N.contextManager(deps), {
      lifecycleState: 'thinking',
    })
    .addNode('observation_context', injectComputerObservationContext, {
      lifecycleState: 'observing',
      resumeStage: 'observing',
    })
    .addNode('agent', async function* (state: AgentState, context) {
      return yield* agentNode(
        state,
        context ? { ...context, strictFinalAnswerProtocol: true } : context,
      )
    }, {
      lifecycleState: 'thinking',
    })
    .addNode('computer_action_guard', enforceSingleComputerGuiAction, {
      lifecycleState: 'thinking',
    })
    .addNode('action_review', createComputerActionReviewNode(deps), {
      lifecycleState: 'thinking',
    })
    .addNode('tools', N.toolExecutor(deps), {
      lifecycleState: 'acting',
      resumeStage: 'acting',
      pendingToolExecutionNode: true,
    })
    .addNode('post_action_observation', queueComputerUsePostActionObservation, {
      lifecycleState: 'observing',
      resumeStage: 'observing',
    })
    .addNode('reflection', N.reflection({ critiqueDeps: deps }), {
      lifecycleState: 'observing',
      resumeStage: 'observing',
    })
    .addNode('iteration_guard', N.iterationGuard(), {
      lifecycleState: 'thinking',
    })
    .addNode('completion_observation', verifyComputerUseCompletion, { lifecycleState: 'observing' })
    .addNode('reporter', N.reporter({ enableSkillExtraction: true }), {
      lifecycleState: 'done',
    })
    .addEdge('context_manager', 'observation_context')
    .addEdge('observation_context', 'agent')
    .addConditionalEdge(
      'agent',
      (s: AgentState) => (s.toolCalls.length > 0 ? 'computer_action_guard' : 'completion_observation'),
      ['computer_action_guard', 'completion_observation'],
    )
    .addConditionalEdge(
      'computer_action_guard',
      (s: AgentState) => (s.toolCalls.length > 0 ? 'action_review' : 'reporter'),
      ['action_review', 'reporter'],
    )
    .addConditionalEdge(
      'action_review',
      (s: AgentState) => (s.shouldStop ? 'reporter' : s.toolCalls.length > 0 ? 'tools' : 'iteration_guard'),
      ['tools', 'iteration_guard', 'reporter'],
    )
    .addEdge('tools', 'post_action_observation')
    .addConditionalEdge(
      'post_action_observation',
      (s: AgentState) => s.shouldStop ? 'reporter' : (s.toolCalls.length > 0 ? 'tools' : 'reflection'),
      ['tools', 'reflection', 'reporter'],
    )
    .addEdge('reflection', 'iteration_guard')
    .addConditionalEdge(
      'iteration_guard',
      (s: AgentState) => (s.shouldStop ? 'reporter' : 'observation_context'),
      ['reporter', 'observation_context'],
    )
    .addEdge('completion_observation', 'reporter')
    .addEdge('reporter', '__end__')
  return withGraphPrerequisite(graph, (state, context, node) => {
    if (['reflection', 'reporter', 'iteration_guard'].includes(node)) return undefined
    const modelId = context?.agentContext.model ?? deps.provider.models[0]?.id ?? ''
    const model = deps.provider.models.find((candidate) => candidate.id === modelId)
    if (model?.capabilities.vision !== true || state.visualAttachmentsDisabled
      || isProviderModelImageInputRejected(deps.provider.id, modelId)) {
      return 'INCOMPLETE: 모델 미지원: Computer Use는 이미지 입력을 지원하는 모델이 필요합니다.'
    }
    return undefined
  })
}
