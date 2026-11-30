import { isScopedSubagentResult, SCOPED_SUBAGENT_EVIDENCE_OMITTED } from '../memory/scope.js'
import type { ChatRequest, ContentPart, ILLMProvider, Message, ModelInfo, TokenUsage } from '@sepilotd/core'
import {
  COMPACTED_MEMORY_EVIDENCE_OMITTED, isRevocableMemoryMessage, isVersionedMemoryReadTool, omitMemorySearchResultsFromSummary,
} from '../memory/auto-retrieve.js'
import { runAuxiliaryLlmChat } from './auxiliary-llm.js'
import type { ProviderCircuitBreaker } from '../providers/circuit-breaker.js'
import { CURRENT_AGENT_TURN_USER_METADATA_KEY, followupContinuityRenderer, stripFollowupContinuityMessages } from './turn-context.js'
import { collectToolObservations, visualToolCallId, type ToolObservation } from './tool-protocol-context.js'
import { repairProviderMessageProtocol } from './provider-message-recovery.js'
import { renderNestedInstructionContext } from './nested-instructions.js'

export const DEFAULT_UNKNOWN_MODEL_CONTEXT_WINDOW = 8_000

const DEFAULT_MINIMUM_OUTPUT_TOKENS = 512
const PREFER_FULL_INPUT_REFILL_SHARE = 0.125
const MAX_TOOL_PROTOCOL_UNIT_TOKENS = 24_000
const TOOL_PROTOCOL_CONTEXT_SHARE = 0.2
const NESTED_INSTRUCTION_CONTEXT_SHARE = 0.125
export const DEFAULT_MAX_CURRENT_TURN_TOOL_OBSERVATIONS = 16
const CONTEXT_TOKENS_PER_OBSERVATION = 4_096
const MAX_CURRENT_TURN_TOOL_OBSERVATIONS_CEILING = 64
const TOOL_OBSERVATION_SYNTHESIS_BUDGET_MULTIPLIER = 4
const TOOL_OBSERVATION_DIGEST_KIND = 'tool_observation_digest'
const TOOL_OBSERVATION_DIGEST_VERSION = 4

export interface ProviderContextFitOptions {
  contextWindowTokens: number
  requestedOutputTokens: number
  modelMaxOutputTokens?: number
  minimumOutputTokens?: number
  charsPerToken?: number
  safetyMarginTokens?: number
  tools?: ChatRequest['tools']
  renderMessages?: (messages: Message[]) => Message[]
  preferFullInput?: boolean
}

export interface ProviderContextFitResult {
  baseMessages: Message[]
  requestMessages: Message[]
  maxOutputTokens: number
  estimatedInputTokens: number
  droppedMessageCount: number
  outputTokensReduced: boolean
}

export function fitControlRequest(request: ChatRequest, model: ModelInfo | undefined): ChatRequest {
  if (!model?.maxOutputTokens || !model.contextWindow || !request.maxTokens) return request
  const fit = fitProviderContext(request.messages, {
    contextWindowTokens: model.contextWindow,
    requestedOutputTokens: request.maxTokens,
    modelMaxOutputTokens: model.maxOutputTokens,
    tools: request.tools,
    preferFullInput: true,
  })
  if (fit.droppedMessageCount > 0) throw new Error('Control evidence exceeds the model context window')
  return { ...request, messages: fit.requestMessages, maxTokens: fit.maxOutputTokens }
}

export interface ToolObservationCompactionOptions {
  contextWindowTokens: number
  charsPerToken?: number
  maxProtocolUnitTokens?: number
  maxDigestChars?: number
  maxObservationCount?: number
}

export interface ToolObservationBudgetEvaluation {
  observationCount: number
  limitCount: number
  estimatedTokens: number
  limitTokens: number
  compactionRequired: boolean
  exceeded: boolean
  synthesisLimitCount: number
  synthesisLimitTokens: number
}

function stableSerialize(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(stableSerialize).join(',')}]`
  if (value && typeof value === 'object') {
    return `{${Object.entries(value as Record<string, unknown>)
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([key, entry]) => `${JSON.stringify(key)}:${stableSerialize(entry)}`)
      .join(',')}}`
  }
  return JSON.stringify(value) ?? 'null'
}

function compactText(value: string, maxChars: number): string {
  const normalized = value.replace(/\s+/g, ' ').trim()
  if (normalized.length <= maxChars) return normalized
  const marker = ' … '
  const head = Math.max(0, Math.floor((maxChars - marker.length) * 0.65))
  const tail = Math.max(0, maxChars - marker.length - head)
  return `${normalized.slice(0, head)}${marker}${normalized.slice(-tail)}`
}

function selectRepresentativeObservations(
  observations: ToolObservation[],
  maximum: number,
): ToolObservation[] {
  if (maximum < 1) return []
  if (maximum === 1) return observations.slice(-1)
  if (observations.length <= maximum) return observations
  const selected = new Set<number>([0, observations.length - 1])
  const slots = Math.max(0, maximum - selected.size)
  for (let index = 1; index <= slots; index += 1) {
    selected.add(Math.floor(index * (observations.length - 1) / (slots + 1)))
  }
  return [...selected]
    .sort((left, right) => left - right)
    .map((index) => observations[index]!)
}

function sanitizeToolObservationDigest(message: Message): Message {
  if (message.metadata?.contextCompactionKind !== TOOL_OBSERVATION_DIGEST_KIND
    || message.metadata.contextCompactionVersion === TOOL_OBSERVATION_DIGEST_VERSION) return message
  return {
    ...message,
    metadata: { ...message.metadata, contextCompactionVersion: TOOL_OBSERVATION_DIGEST_VERSION },
    content: '[Compacted tool observations] Earlier excerpts lack source tracking. Recheck any evidence needed from those calls.',
  }
}

function recordedToolStatus(message: Message): 'success' | 'error' | 'timeout' | 'cancelled' | undefined {
  const status = message.metadata?.toolResultStatus ?? message.metadata?.status
  return status === 'success' || status === 'error' || status === 'timeout' || status === 'cancelled' ? status : undefined
}

function buildToolObservationDigest(
  observations: ToolObservation[],
  previousDigest: string | undefined,
  maxChars: number,
): Message {
  const counts = new Map<string, number>()
  for (const observation of observations) {
    counts.set(observation.call.name, (counts.get(observation.call.name) ?? 0) + 1)
  }
  const countSummary = [...counts.entries()]
    .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]))
    .map(([name, count]) => `${name} x${count}`)
    .join(', ')
  const header = [
    '[Compacted tool observations]',
    `${observations.length} earlier tool result(s) were reduced to a bounded working-memory digest; raw events remain in the session journal.`,
    `Counts: ${compactText(countSummary || 'none', Math.floor(maxChars * 0.18))}.`,
  ].join(' ')
  const prefix = previousDigest
    ? `${header}\nPrevious digest: ${compactText(previousDigest, Math.floor(maxChars * 0.2))}`
    : header
  const entryBudget = Math.max(0, maxChars - prefix.length - 120)
  const maximumEntries = Math.max(2, Math.min(24, Math.floor(entryBudget / 360)))
  const failure = observations.findLast(({ result }) => {
    const status = recordedToolStatus(result)
    return status !== undefined && status !== 'success'
  })
  const representatives = failure
    ? [failure, ...selectRepresentativeObservations(observations.filter(observation => observation !== failure), maximumEntries - 1)]
    : selectRepresentativeObservations(observations, maximumEntries)
  const entries: Array<{ index: number; text: string }> = []
  let remaining = entryBudget
  for (const { call, result, resultIndex } of representatives) {
    const revocable = isVersionedMemoryReadTool(call.name) || isRevocableMemoryMessage(result)
    const status = recordedToolStatus(result)
    const label = `- ${compactText(call.name, 80)}${status ? ` [${status}]` : ''}`
    const scoped = isScopedSubagentResult(call.name, result.content, result.metadata)
    const args = revocable || scoped || remaining < 76 ? '' : ` ${compactText(stableSerialize(call.arguments ?? {}), Math.min(160, Math.floor(remaining / 3)))}`
    const outputBudget = Math.min(240, remaining - label.length - args.length - 5)
    if (outputBudget < 32) continue
    const output = compactText(scoped ? SCOPED_SUBAGENT_EVIDENCE_OMITTED
      : revocable ? COMPACTED_MEMORY_EVIDENCE_OMITTED
      : typeof result.content === 'string' ? result.content
        : result.content.map(part => part.type === 'text' ? part.text : `[${part.type}]`).join(' '), outputBudget)
    const text = `${label}${args} -> ${output}`
    entries.push({ index: resultIndex, text })
    remaining -= text.length + 1
  }
  entries.sort((left, right) => left.index - right.index)

  const unlisted = Math.max(0, observations.length - entries.length)
  const suffix = unlisted > 0
    ? `\n- ${unlisted} additional observation(s) omitted from the digest; request only a narrow missing fact if it is essential.`
    : ''
  return {
    role: 'system',
    metadata: { contextCompactionKind: TOOL_OBSERVATION_DIGEST_KIND, contextCompactionVersion: TOOL_OBSERVATION_DIGEST_VERSION },
    content: compactText(`${prefix}\n${entries.map(entry => entry.text).join('\n')}${suffix}`, maxChars),
  }
}

function toolObservationTokens(
  observation: ToolObservation,
  messages: readonly Message[],
  charsPerToken: number,
): number {
  return estimateMessageTokens({
    role: 'assistant',
    content: '',
    toolCalls: [observation.call],
  }, charsPerToken)
    + estimateMessageTokens(observation.result, charsPerToken)
    + visualObservationTokens(observation, messages, charsPerToken)
}

function visualObservationTokens(observation: ToolObservation, messages: readonly Message[], charsPerToken: number): number {
  return observation.visualIndexes.reduce((sum, index) => sum + estimateMessageTokens(messages[index]!, charsPerToken), 0)
}

function resolveToolObservationTokenLimit(
  contextWindowTokens: number,
  configuredLimit?: number,
): number {
  return Math.max(
    256,
    Math.floor(configuredLimit ?? Math.min(
      MAX_TOOL_PROTOCOL_UNIT_TOKENS,
      Math.max(1, contextWindowTokens) * TOOL_PROTOCOL_CONTEXT_SHARE,
    )),
  )
}

export function resolveToolObservationCountLimit(
  contextWindowTokens: number,
  configuredLimit?: number,
): number {
  if (
    typeof configuredLimit === 'number'
    && Number.isFinite(configuredLimit)
    && configuredLimit >= 1
  ) {
    return Math.floor(configuredLimit)
  }
  const windowScaled = Math.floor(
    Math.max(1, contextWindowTokens) / CONTEXT_TOKENS_PER_OBSERVATION,
  )
  return Math.min(
    MAX_CURRENT_TURN_TOOL_OBSERVATIONS_CEILING,
    Math.max(DEFAULT_MAX_CURRENT_TURN_TOOL_OBSERVATIONS, windowScaled),
  )
}

export function evaluateCurrentTurnToolObservationBudget(
  messages: readonly Message[],
  options: ToolObservationCompactionOptions,
): ToolObservationBudgetEvaluation {
  const charsPerToken = Math.max(0.5, options.charsPerToken ?? 4)
  const limitTokens = resolveToolObservationTokenLimit(
    options.contextWindowTokens,
    options.maxProtocolUnitTokens,
  )
  const limitCount = Math.max(
    1,
    resolveToolObservationCountLimit(
      options.contextWindowTokens,
      options.maxObservationCount,
    ),
  )
  let currentTurnStartIndex = -1
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]
    if (
      message?.role === 'user'
      && message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY] === true
    ) {
      currentTurnStartIndex = index
      break
    }
  }
  if (currentTurnStartIndex < 0) {
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = messages[index]
      if (message?.role === 'user' && !isVisualToolObservation(message)) {
        currentTurnStartIndex = index
        break
      }
    }
  }

  let observationCount = 0
  let estimatedTokens = 0
  for (let index = currentTurnStartIndex + 1; index < messages.length; index += 1) {
    const message = messages[index]!
    if (message.role === 'assistant' && message.toolCalls?.length) {
      estimatedTokens += estimateMessageTokens({ ...message, content: '' }, charsPerToken)
    } else if (message.role === 'tool') {
      observationCount += 1
      estimatedTokens += estimateMessageTokens(message, charsPerToken)
    } else if (isVisualToolObservation(message)) {
      estimatedTokens += estimateMessageTokens(message, charsPerToken)
    }
  }
  const synthesisLimitCount = limitCount * TOOL_OBSERVATION_SYNTHESIS_BUDGET_MULTIPLIER
  const synthesisLimitTokens = limitTokens * TOOL_OBSERVATION_SYNTHESIS_BUDGET_MULTIPLIER
  return {
    observationCount,
    limitCount,
    estimatedTokens,
    limitTokens,
    compactionRequired: estimatedTokens > limitTokens || observationCount >= limitCount,
    synthesisLimitCount,
    synthesisLimitTokens,
    exceeded: estimatedTokens > synthesisLimitTokens
      || observationCount >= synthesisLimitCount,
  }
}

export function compactOversizedToolProtocolUnits(
  messages: readonly Message[],
  options: ToolObservationCompactionOptions,
): Message[] {
  const charsPerToken = Math.max(0.5, options.charsPerToken ?? 4)
  const maxProtocolUnitTokens = resolveToolObservationTokenLimit(
    options.contextWindowTokens,
    options.maxProtocolUnitTokens,
  )
  const maxDigestChars = Math.max(
    800,
    Math.floor(options.maxDigestChars ?? Math.min(
      12_000,
      Math.max(1, options.contextWindowTokens) * charsPerToken * 0.08,
    )),
  )
  const previousDigests = messages.filter((message) =>
    message.role === 'system'
    && message.metadata?.contextCompactionKind === TOOL_OBSERVATION_DIGEST_KIND
    && typeof message.content === 'string'
  )
  const sourceMessages = messages.filter((message) =>
    message.metadata?.contextCompactionKind !== TOOL_OBSERVATION_DIGEST_KIND
  )
  const observationRecords = collectToolObservations(sourceMessages)
  const observationsByAssistantIndex = new Map<number, ToolObservation[]>()
  for (const observation of observationRecords) {
    const existing = observationsByAssistantIndex.get(observation.assistantIndex)
    if (existing) existing.push(observation)
    else observationsByAssistantIndex.set(observation.assistantIndex, [observation])
  }
  let currentTurnStartIndex = -1
  for (let index = sourceMessages.length - 1; index >= 0; index -= 1) {
    const message = sourceMessages[index]
    if (
      message?.role === 'user'
      && message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY] === true
    ) {
      currentTurnStartIndex = index
      break
    }
  }
  if (currentTurnStartIndex < 0) {
    for (let index = sourceMessages.length - 1; index >= 0; index -= 1) {
      const message = sourceMessages[index]
      if (message?.role === 'user' && !isVisualToolObservation(message)) {
        currentTurnStartIndex = index
        break
      }
    }
  }
  const currentTurnObservations = observationRecords.filter((observation) =>
    observation.assistantIndex > currentTurnStartIndex
  )
  const currentTurnObservationTokens = currentTurnObservations.reduce(
    (sum, observation) => sum
      + toolObservationTokens(observation, sourceMessages, charsPerToken),
    0,
  )
  const globallyRetainedResults = new Set<number>()
  if (currentTurnObservationTokens > maxProtocolUnitTokens) {
    let retainedTokens = 0
    for (let index = currentTurnObservations.length - 1; index >= 0; index -= 1) {
      const observation = currentTurnObservations[index]!
      const cost = toolObservationTokens(observation, sourceMessages, charsPerToken)
      if (retainedTokens + cost <= maxProtocolUnitTokens) {
        globallyRetainedResults.add(observation.resultIndex)
        retainedTokens += cost
      }
    }
  }

  const omittedResultIndexes = new Set<number>()
  const omittedVisualIndexes = new Set<number>()
  const retainedCallsByAssistantIndex = new Map<number, NonNullable<Message['toolCalls']>>()
  const omittedObservations: ToolObservation[] = []

  sourceMessages.forEach((message, assistantIndex) => {
    if (message.role !== 'assistant' || !message.toolCalls?.length) return
    const observations = observationsByAssistantIndex.get(assistantIndex) ?? []
    const unmatchedCalls = message.toolCalls.filter((call) =>
      !observations.some((observation) => observation.call.id === call.id)
    )
    const unitTokens = estimateMessageTokens(message, charsPerToken)
      + observations.reduce(
        (sum, observation) => sum
          + estimateMessageTokens(observation.result, charsPerToken)
          + visualObservationTokens(observation, sourceMessages, charsPerToken),
        0,
      )
    const globalPressure = currentTurnObservationTokens > maxProtocolUnitTokens
      && assistantIndex > currentTurnStartIndex
    if (unitTokens <= maxProtocolUnitTokens && !globalPressure) return

    let retainedTokens = estimateMessageTokens({
      ...message,
      toolCalls: unmatchedCalls.length > 0 ? unmatchedCalls : undefined,
    }, charsPerToken)
    const retainedIds = new Set(unmatchedCalls.map((call) => call.id))
    if (globalPressure) {
      for (const observation of observations) {
        if (globallyRetainedResults.has(observation.resultIndex)) {
          retainedIds.add(observation.call.id)
        }
      }
    } else {
      for (let index = observations.length - 1; index >= 0; index -= 1) {
        const observation = observations[index]!
        const cost = toolObservationTokens(observation, sourceMessages, charsPerToken)
        if (retainedTokens + cost <= maxProtocolUnitTokens) {
          retainedIds.add(observation.call.id)
          retainedTokens += cost
        }
      }
    }
    const retainedCalls = message.toolCalls.filter((call) => retainedIds.has(call.id))
    retainedCallsByAssistantIndex.set(assistantIndex, retainedCalls)
    for (const observation of observations) {
      if (retainedIds.has(observation.call.id)) continue
      omittedResultIndexes.add(observation.resultIndex)
      for (const index of observation.visualIndexes) omittedVisualIndexes.add(index)
      omittedObservations.push(observation)
    }
  })

  const latestDigest = previousDigests.at(-1)
  const safeDigest = latestDigest && sanitizeToolObservationDigest(latestDigest)
  if (omittedObservations.length === 0) {
    if (previousDigests.length <= 1 && latestDigest === safeDigest) return messages as Message[]
    return messages.flatMap(message => message === latestDigest && safeDigest ? [safeDigest]
      : message.metadata?.contextCompactionKind !== TOOL_OBSERVATION_DIGEST_KIND ? [message] : [])
  }

  const digest = buildToolObservationDigest(
    omittedObservations,
    safeDigest?.content as string | undefined,
    maxDigestChars,
  )
  const firstAffectedIndex = Math.min(
    ...[...retainedCallsByAssistantIndex.keys()],
  )
  const projected: Message[] = []
  sourceMessages.forEach((message, index) => {
    if (index === firstAffectedIndex) projected.push(digest)
    if (omittedResultIndexes.has(index) || omittedVisualIndexes.has(index)) return
    const retainedToolCalls = retainedCallsByAssistantIndex.get(index)
    if (!retainedToolCalls) {
      projected.push(message)
      return
    }
    if (retainedToolCalls.length === 0 && !String(message.content).trim()) return
    projected.push({
      ...message,
      toolCalls: retainedToolCalls.length > 0 ? retainedToolCalls : undefined,
    })
  })
  return projected
}

export class IrreducibleContextOverflowError extends Error {
  readonly code = 'IRREDUCIBLE_CONTEXT_OVERFLOW'

  constructor(
    readonly contextWindowTokens: number,
    readonly estimatedInputTokens: number,
    readonly minimumOutputTokens: number,
  ) {
    super(
      `Required prompt context (${estimatedInputTokens} estimated tokens) plus the minimum output budget (${minimumOutputTokens}) exceeds the ${contextWindowTokens}-token model context window.`,
    )
    this.name = 'IrreducibleContextOverflowError'
  }
}

interface ConversationUnit {
  messages: Message[]
  indexes: number[]
  hasToolProtocol: boolean
  providerSafe: boolean
}

function toolCallIds(message: Message): Set<string> {
  return new Set((message.toolCalls ?? []).map((toolCall) => toolCall.id).filter(Boolean))
}

function isVisualToolObservation(message: Message): boolean {
  return visualToolCallId(message) !== null
}

function buildConversationUnits(messages: Message[]): ConversationUnit[] {
  const units: ConversationUnit[] = []

  for (let index = 0; index < messages.length; index += 1) {
    const message = messages[index]!
    if (message.role === 'system') {
      continue
    }
    const previous = units.at(-1)
    if (message.role === 'tool') {
      const callIds = previous?.messages[0]
        ? toolCallIds(previous.messages[0])
        : new Set<string>()
      if (previous?.hasToolProtocol && message.toolCallId && callIds.has(message.toolCallId)) {
        previous.messages.push(message)
        previous.indexes.push(index)
      } else {
        units.push({
          messages: [message],
          indexes: [index],
          hasToolProtocol: false,
          providerSafe: false,
        })
      }
      continue
    }

    if (previous?.hasToolProtocol && isVisualToolObservation(message)) {
      previous.messages.push(message)
      previous.indexes.push(index)
      continue
    }

    units.push({
      messages: [message],
      indexes: [index],
      hasToolProtocol: message.role === 'assistant' && (message.toolCalls?.length ?? 0) > 0,
      providerSafe: true,
    })
  }

  return units
}

function estimateToolDefinitionTokens(
  tools: ChatRequest['tools'] | undefined,
  charsPerToken: number,
): number {
  if (!tools?.length) return 0
  return Math.ceil(JSON.stringify(tools).length / charsPerToken) + tools.length * 4
}

function estimateProviderInputTokens(
  messages: Message[],
  tools: ChatRequest['tools'] | undefined,
  charsPerToken: number,
): number {
  const messageTokens = messages.reduce(
    (sum, message) => sum + estimateMessageTokens(message, charsPerToken) + 4,
    0,
  )
  return messageTokens + estimateToolDefinitionTokens(tools, charsPerToken)
}

export function fitProviderContext(
  messages: readonly Message[],
  options: ProviderContextFitOptions,
): ProviderContextFitResult {
  const contextWindowTokens = Math.max(1, Math.floor(options.contextWindowTokens))
  const charsPerToken = Math.max(0.5, options.charsPerToken ?? 4)
  const requestedOutputTokens = Math.max(
    1,
    Math.floor(Math.min(
      options.requestedOutputTokens,
      options.modelMaxOutputTokens ?? Number.POSITIVE_INFINITY,
    )),
  )
  const minimumOutputTokens = Math.max(
    1,
    Math.min(
      Math.floor(options.minimumOutputTokens ?? DEFAULT_MINIMUM_OUTPUT_TOKENS),
      requestedOutputTokens,
      Math.max(1, Math.floor(contextWindowTokens * 0.25)),
    ),
  )
  const safetyMarginTokens = Math.max(
    0,
    Math.floor(options.safetyMarginTokens
      ?? Math.max(128, contextWindowTokens * 0.02)),
  )
  const renderMessages = options.renderMessages ?? ((selected: Message[]) => selected)
  const allMessages = compactOversizedToolProtocolUnits(
    repairProviderMessageProtocol(stripFollowupContinuityMessages(messages)).messages,
    { contextWindowTokens, charsPerToken },
  )
  const units = buildConversationUnits(allMessages)
  const renderFollowup = followupContinuityRenderer(allMessages)

  const evaluate = (selectedUnits: Set<number>) => {
    const selectedMessageIndexes = new Set(
      units.flatMap((unit, index) => selectedUnits.has(index) ? unit.indexes : []),
    )
    const baseMessages = allMessages.filter((message, index) =>
      message.role === 'system' || selectedMessageIndexes.has(index),
    )
    const requestMessages = renderMessages(renderNestedInstructionContext(
      renderFollowup?.(baseMessages) ?? baseMessages,
      Math.floor(contextWindowTokens * charsPerToken * NESTED_INSTRUCTION_CONTEXT_SHARE),
    ))
    const estimatedInputTokens = estimateProviderInputTokens(
      requestMessages,
      options.tools,
      charsPerToken,
    )
    return { baseMessages, requestMessages, estimatedInputTokens }
  }

  const allUnits = new Set(units.map((_, index) => index))
  const complete = evaluate(allUnits)
  const fullInputOutputRoom = Math.floor(contextWindowTokens - complete.estimatedInputTokens - safetyMarginTokens)
  if (options.preferFullInput && fullInputOutputRoom >= minimumOutputTokens) {
    const maxOutputTokens = Math.min(requestedOutputTokens, fullInputOutputRoom)
    return {
      ...complete,
      maxOutputTokens,
      droppedMessageCount: 0,
      outputTokensReduced: maxOutputTokens < requestedOutputTokens,
    }
  }
  const refillOutputTokens = options.preferFullInput
    ? Math.min(
        requestedOutputTokens,
        Math.max(minimumOutputTokens, Math.floor(contextWindowTokens * PREFER_FULL_INPUT_REFILL_SHARE)),
      )
    : requestedOutputTokens
  if (
    complete.estimatedInputTokens
      + requestedOutputTokens
      + safetyMarginTokens
    <= contextWindowTokens
  ) {
    return {
      ...complete,
      maxOutputTokens: requestedOutputTokens,
      droppedMessageCount: 0,
      outputTokensReduced: false,
    }
  }

  let currentConversationIndex = -1
  for (let index = allMessages.length - 1; index >= 0; index -= 1) {
    const message = allMessages[index]
    if (
      message?.role === 'user'
      && message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY] === true
    ) {
      currentConversationIndex = index
      break
    }
  }
  if (currentConversationIndex < 0) {
    for (let index = allMessages.length - 1; index >= 0; index -= 1) {
      if (allMessages[index]?.role === 'user') {
        currentConversationIndex = index
        break
      }
    }
  }

  const currentUnitIndex = units.findIndex(
    (unit) => unit.indexes.includes(currentConversationIndex),
  )
  let latestProtocolUnitIndex = -1
  for (let index = units.length - 1; index >= 0; index -= 1) {
    const unit = units[index]
    if (
      unit?.hasToolProtocol
      && (currentUnitIndex < 0 || index >= currentUnitIndex)
    ) {
      latestProtocolUnitIndex = index
      break
    }
  }
  let latestSafeUnitIndex = -1
  for (let index = units.length - 1; index >= 0; index -= 1) {
    if (units[index]?.providerSafe) {
      latestSafeUnitIndex = index
      break
    }
  }

  const selectedUnits = new Set<number>()
  for (const index of [currentUnitIndex, latestProtocolUnitIndex, latestSafeUnitIndex]) {
    if (index >= 0) selectedUnits.add(index)
  }

  const required = evaluate(selectedUnits)
  const maximumOutputTokens = Math.floor(
    contextWindowTokens - required.estimatedInputTokens - safetyMarginTokens,
  )
  if (maximumOutputTokens < minimumOutputTokens) {
    throw new IrreducibleContextOverflowError(
      contextWindowTokens,
      required.estimatedInputTokens + safetyMarginTokens,
      minimumOutputTokens,
    )
  }

  for (let index = units.length - 1; index >= 0; index -= 1) {
    if (selectedUnits.has(index) || !units[index]?.providerSafe) continue
    const candidateUnits = new Set(selectedUnits)
    candidateUnits.add(index)
    const candidate = evaluate(candidateUnits)
    if (
      candidate.estimatedInputTokens
        + refillOutputTokens
        + safetyMarginTokens
      <= contextWindowTokens
    ) {
      selectedUnits.add(index)
    }
  }

  const fitted = evaluate(selectedUnits)
  const maxOutputTokens = Math.min(
    requestedOutputTokens,
    Math.floor(contextWindowTokens - fitted.estimatedInputTokens - safetyMarginTokens),
  )
  if (maxOutputTokens < minimumOutputTokens) {
    throw new IrreducibleContextOverflowError(
      contextWindowTokens,
      fitted.estimatedInputTokens + safetyMarginTokens,
      minimumOutputTokens,
    )
  }

  return {
    ...fitted,
    maxOutputTokens,
    droppedMessageCount: allMessages.length - fitted.baseMessages.length,
    outputTokensReduced: maxOutputTokens < requestedOutputTokens,
  }
}

export function trimToContextWindow(
  messages: Message[],
  maxTokens: number,
  reserveForOutput: number = 4096,
  charsPerToken: number = 4,
): Message[] {
  return fitProviderContext(messages, {
    contextWindowTokens: maxTokens,
    requestedOutputTokens: reserveForOutput,
    charsPerToken,
    safetyMarginTokens: 0,
  }).baseMessages
}

export function supersedeStaleReadResults(messages: Message[]): Message[] {
  interface ReadScope {
    path: string
    encoding: string
    lineNumbers: boolean
    start: number
    end: number
  }
  const positiveInt = (value: unknown, fallback: number): number => (
    typeof value === 'number' && Number.isSafeInteger(value) && value > 0
      ? value
      : fallback
  )
  const toolResultScopes: Array<ReadScope | null> = Array.from({ length: messages.length }, () => null)
  for (const { call, result, resultIndex } of collectToolObservations(messages)) {
    if (call.name !== 'fs.read' || result.metadata?.toolResultStatus !== 'success'
      || result.metadata.observationReuse === true) continue
    const path = call.arguments?.path
    if (typeof path !== 'string' || !path.trim()) continue
    const start = positiveInt(call.arguments?.offset, 1)
    const limit = positiveInt(call.arguments?.limit, 200)
    toolResultScopes[resultIndex] = {
      path,
      encoding: String(call.arguments?.encoding ?? 'utf-8').toLowerCase(),
      lineNumbers: call.arguments?.lineNumbers !== false,
      start,
      end: start + limit - 1,
    }
  }

  let changed = false
  const next = messages.map((msg, index) => {
    const scope = toolResultScopes[index]
    if (!scope) return msg
    const coveredByLaterRead = toolResultScopes.some((candidate, candidateIndex) => (
      candidateIndex > index
      && candidate !== null
      && candidate.path === scope.path
      && candidate.encoding === scope.encoding
      && candidate.lineNumbers === scope.lineNumbers
      && candidate.start <= scope.start
      && candidate.end >= scope.end
    ))
    if (!coveredByLaterRead) return msg
    changed = true
    return {
      ...msg,
      content: `[fs.read superseded: ${scope.path} lines ${scope.start}-${scope.end} were covered by a later read in this conversation]`,
    }
  })

  return changed ? next : messages
}

export function supersedeStaleSystemReminders<
  T extends { role: string; content: string | ContentPart[]; metadata?: Record<string, unknown> },
>(messages: T[]): T[] {
  const reminderKindOf = (m: T): string | undefined => {
    if (m.role !== 'system' || typeof m.content !== 'string') return undefined
    const kind = m.metadata?.reminderKind
    return typeof kind === 'string' && kind ? kind : undefined
  }

  const lastIndexByKind = new Map<string, number>()
  messages.forEach((m, i) => {
    const kind = reminderKindOf(m)
    if (kind) lastIndexByKind.set(kind, i)
  })

  return messages.filter((m, i) => {
    const kind = reminderKindOf(m)
    if (!kind) return true
    return lastIndexByKind.get(kind) === i
  })
}

export function estimateMessageTokens(msg: Message, charsPerToken: number = 4): number {
  const toolCallTokens = (msg.toolCalls ?? []).reduce(
    (sum, toolCall) => sum + Math.ceil(
      `${toolCall.name} ${JSON.stringify(toolCall.arguments ?? {})}`.length / charsPerToken,
    ),
    0,
  )
  if (typeof msg.content === 'string') {
    return Math.ceil(msg.content.length / charsPerToken) + toolCallTokens
  }
  if (Array.isArray(msg.content)) {
    return toolCallTokens + msg.content.reduce((sum, part) => {
      if (part.type === 'text') return sum + Math.ceil(part.text.length / charsPerToken)
      const minimumTokens = part.type === 'image' ? 1_024 : 2_048
      if (part.source.type !== 'base64') {
        return sum + minimumTokens
      }
      const padding = part.source.data.endsWith('==')
        ? 2
        : part.source.data.endsWith('=')
          ? 1
          : 0
      const estimatedBytes = Math.max(
        0,
        Math.floor(part.source.data.length * 3 / 4) - padding,
      )
      const sizeBasedTokens = Math.ceil(
        estimatedBytes / (part.type === 'image' ? 256 : 128),
      )
      const maximumTokens = part.type === 'image' ? 16_384 : 32_768
      return sum + Math.min(maximumTokens, Math.max(minimumTokens, sizeBasedTokens))
    }, 0)
  }
  return 10 + toolCallTokens
}

export interface SemanticCompressionResult {
  messages: Message[]
  summary: string
  upToIndex: number
  usage?: TokenUsage
}

export interface SemanticCompressionOptions {
  model: string
  reserveForOutput?: number
  preservedTailCount?: number
  minNewMessagesToCompress?: number
  summarizationMaxTokens?: number
  signal?: AbortSignal
  breaker?: ProviderCircuitBreaker
  auxiliaryLlmBudget?: import('./auxiliary-llm.js').AuxiliaryLlmTurnBudget
  charsPerToken?: number
  previousSummary?: string
  previousUpToIndex?: number
  maxPreviousSummaryChars?: number
}

export async function semanticCompress(
  messages: Message[],
  contextWindowTokens: number,
  provider: ILLMProvider,
  options: SemanticCompressionOptions,
): Promise<SemanticCompressionResult | null> {
  const reserve = options.reserveForOutput ?? 4096
  const budget = contextWindowTokens - reserve
  if (budget <= 0) return null

  const cpt = options.charsPerToken ?? 4
  const total = messages.reduce((sum, m) => sum + estimateMessageTokens(m, cpt), 0)
  if (total <= budget) return null

  const systemMsgs = messages.filter((m) => m.role === 'system')
  const convMsgs = messages.filter((m) => m.role !== 'system')

  const tailCount = options.preservedTailCount ?? 6
  if (convMsgs.length <= tailCount) return null

  const tailStartIndex = Math.max(0, convMsgs.length - tailCount)
  const currentTurnStartIndex = convMsgs.findIndex((message) =>
    message.role === 'user'
    && message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY] === true,
  )
  const preservedStartIndex = currentTurnStartIndex >= 0
    ? Math.min(tailStartIndex, currentTurnStartIndex)
    : tailStartIndex
  const preservedTail = convMsgs.slice(preservedStartIndex)
  const toSummarize = convMsgs.slice(0, preservedStartIndex)

  let prevSummary = options.previousSummary ?? null
  const prevUpToIndex = options.previousUpToIndex ?? 0
  const newToSummarize = toSummarize.slice(prevUpToIndex)

  const minNew = options.minNewMessagesToCompress ?? 4
  if (newToSummarize.length === 0) return null
  if (!prevSummary && newToSummarize.length < minNew) return null

  let recompressionUsage: TokenUsage | undefined
  const maxSummaryChars = options.maxPreviousSummaryChars ?? 4000
  if (
    prevSummary
    && maxSummaryChars > 0
    && prevSummary.length > maxSummaryChars
  ) {
    const recompressed = await recompressSummary(prevSummary, provider, options)
    if (recompressed) {
      prevSummary = recompressed.summary
      recompressionUsage = recompressed.usage
    }
  }

  const sys = [
    'You are a strict conversation compactor.',
    'Output a single dense paragraph (under 250 words) that captures:',
    "the user's goal, key decisions made, files/symbols touched, errors encountered,",
    'codebase map/scout findings, validation commands/results, unresolved assumptions,',
    'and the current open question. Drop pleasantries. Do not invent.',
  ].join(' ')

  const userParts = [
    prevSummary ? `Earlier summary so far:\n${prevSummary}` : '',
    newToSummarize.length > 0
      ? `New messages to fold in:\n${formatMessagesForCompression(newToSummarize)}`
      : '',
  ].filter(Boolean)
  if (userParts.length === 0) return null

  const request: ChatRequest = {
    model: options.model,
    messages: [
      { role: 'system', content: sys },
      { role: 'user', content: userParts.join('\n\n') },
    ],
    temperature: 0.3,
    maxTokens: options.summarizationMaxTokens ?? 400,
  }

  let summary = ''
  let usage: TokenUsage | undefined
  try {
    const response = await runAuxiliaryLlmChat({
      provider,
      request,
      label: 'Semantic compression',
      signal: options.signal,
      breaker: options.breaker,
      budget: options.auxiliaryLlmBudget,
    })
    const content = response.message?.content
    if (typeof content === 'string') {
      summary = content.trim()
    } else if (Array.isArray(content)) {
      summary = content
        .map((part) => (part.type === 'text' ? part.text : ''))
        .join('')
        .trim()
    }
    if (response.usage) {
      usage = {
        inputTokens: response.usage.inputTokens ?? 0,
        outputTokens: response.usage.outputTokens ?? 0,
      }
    }
  } catch {
    return null
  }
  if (!summary) return null

  const summaryMsg: Message = {
    role: 'system',
    content: `[Compressed history] ${summary}`,
  }

  const combinedUsage =
    recompressionUsage || usage
      ? {
          inputTokens: (recompressionUsage?.inputTokens ?? 0) + (usage?.inputTokens ?? 0),
          outputTokens: (recompressionUsage?.outputTokens ?? 0) + (usage?.outputTokens ?? 0),
        }
      : undefined

  return {
    messages: [...systemMsgs, summaryMsg, ...preservedTail],
    summary,
    upToIndex: prevUpToIndex + newToSummarize.length,
    usage: combinedUsage,
  }
}

export interface EmergencyRecoveryOptions {
  model: string
  charsPerToken?: number
  signal?: AbortSignal
  previousSummary?: string
  previousUpToIndex?: number
  auxiliaryLlmBudget?: import('./auxiliary-llm.js').AuxiliaryLlmTurnBudget
}

export async function emergencyContextRecovery(
  messages: Message[],
  contextWindowTokens: number,
  provider: ILLMProvider,
  options: EmergencyRecoveryOptions,
): Promise<{
  messages: Message[]
  effectiveContextWindowTokens: number
  summary?: string
  upToIndex?: number
}> {
  const shrunken = Math.max(
    1,
    Math.min(contextWindowTokens, Math.max(2000, Math.floor(contextWindowTokens * 0.6))),
  )
  try {
    const compressed = await semanticCompress(messages, shrunken, provider, {
      model: options.model,
      signal: options.signal,
      auxiliaryLlmBudget: options.auxiliaryLlmBudget,
      previousSummary: options.previousSummary,
      previousUpToIndex: options.previousUpToIndex,
      preservedTailCount: 4,
      charsPerToken: options.charsPerToken,
    })
    if (compressed) {
      return {
        messages: compressed.messages,
        effectiveContextWindowTokens: shrunken,
        summary: compressed.summary,
        upToIndex: compressed.upToIndex,
      }
    }
  } catch {
  }
  return {
    messages: trimToContextWindow(
      supersedeStaleReadResults(messages),
      shrunken,
      4096,
      options.charsPerToken ?? 4,
    ),
    effectiveContextWindowTokens: shrunken,
  }
}

async function recompressSummary(
  previous: string,
  provider: ILLMProvider,
  options: SemanticCompressionOptions,
): Promise<{ summary: string; usage?: TokenUsage } | null> {
  const sys = [
    'You are a strict summary compactor.',
    'Re-summarize the input below into a single paragraph (under 200 words)',
    "that preserves the user's goal, key decisions, files/symbols touched,",
    'codebase map/scout findings, validation commands/results, unresolved assumptions,',
    'errors, and the open question. Drop redundant detail. Do not invent.',
  ].join(' ')

  const request: ChatRequest = {
    model: options.model,
    messages: [
      { role: 'system', content: sys },
      { role: 'user', content: previous },
    ],
    temperature: 0.3,
    maxTokens: Math.max(200, Math.floor((options.summarizationMaxTokens ?? 400) / 2)),
  }

  try {
    const response = await runAuxiliaryLlmChat({
      provider,
      request,
      label: 'Summary recompression',
      signal: options.signal,
      breaker: options.breaker,
      budget: options.auxiliaryLlmBudget,
    })
    const content = response.message?.content
    let summary = ''
    if (typeof content === 'string') {
      summary = content.trim()
    } else if (Array.isArray(content)) {
      summary = content
        .map((part) => (part.type === 'text' ? part.text : ''))
        .join('')
        .trim()
    }
    if (!summary) return null
    return {
      summary,
      usage: response.usage
        ? {
            inputTokens: response.usage.inputTokens ?? 0,
            outputTokens: response.usage.outputTokens ?? 0,
          }
        : undefined,
    }
  } catch {
    return null
  }
}

function formatMessagesForCompression(messages: Message[]): string {
  const out: string[] = []
  for (const m of omitMemorySearchResultsFromSummary(messages.map(sanitizeToolObservationDigest))) {
    let body = ''
    if (typeof m.content === 'string') {
      body = m.content
    } else if (Array.isArray(m.content)) {
      body = m.content
        .map((part) => (part.type === 'text' ? part.text : `[${part.type}]`))
        .join('')
    }
    body = body.replace(/\s+/g, ' ').trim()
    if (body.length > 600) body = body.slice(0, 600) + '…'
    out.push(`- ${m.role}: ${body}`)
  }
  return out.join('\n')
}
