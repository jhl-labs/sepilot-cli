import type { Message } from '@sepilotd/core'
import { projectSubagentHistory } from '../memory/scope.js'
import { isRevocableMemoryMessage } from '../memory/auto-retrieve.js'
import { isTurnMemoryTool } from '../memory/turn-policy.js'
import { RUNTIME_CONTROLS_METADATA_KEY, TURN_SCOPED_SYSTEM_METADATA_KEY } from './prompt-sections.js'
import { estimateMessagesTokens } from './session-compaction.js'

const FORK_MAX_TOKENS_ENV = 'SEPILOTD_SUBAGENT_FORK_MAX_TOKENS'
export const DEFAULT_FORK_MAX_TOKENS = 24_000
const MIN_FORK_TOKENS = 1_000
const CONTEXT_WINDOW_SHARE = 0.5
export const DEFAULT_FORK_TOOL_RESULT_CHARS = 4_000

export function resolveChildHistoryBudgetTokens(
  contextWindow: number | undefined,
  requested = Number(process.env[FORK_MAX_TOKENS_ENV] ?? DEFAULT_FORK_MAX_TOKENS),
): number {
  const configured =
    Number.isFinite(requested) && requested > 0 ? Math.floor(requested) : DEFAULT_FORK_MAX_TOKENS
  const windowCap =
    contextWindow && contextWindow > 0
      ? Math.floor(contextWindow * CONTEXT_WINDOW_SHARE)
      : configured
  return Math.max(Math.min(MIN_FORK_TOKENS, windowCap), Math.min(configured, windowCap))
}

function textOf(content: Message['content']): string {
  if (typeof content === 'string') return content
  return content
    .map((part) => (part.type === 'text' ? part.text : `[${part.type} omitted]`))
    .join('\n')
}

function capturedToolName(message: Message, name: string | undefined): string | undefined {
  if (name !== 'tool.output.read' || typeof message.content !== 'string') return
  try {
    const header = JSON.parse(message.content.split('\n', 1)[0]!) as { snapshot?: boolean; tool?: string } | null
    if (header?.snapshot === true && typeof header.tool === 'string') return header.tool
  } catch {}
}

export function omitPriorMemoryExchanges(messages: readonly Message[]): Message[] {
  messages = projectSubagentHistory([...messages])
  const calls = new Map(messages.flatMap(message => (message.toolCalls ?? []).map(call => [call.id, call] as const)))
  const omittedCalls = new Set([...calls.values()].filter(call => isTurnMemoryTool(call.name)).map(call => call.id))
  const omittedMessages = new Set<Message>()
  for (const message of messages) {
    const id = message.toolCallId
    const call = id ? calls.get(id) : undefined
    const name = message.role === 'tool' ? message.name ?? call?.name : undefined
    const capturedTool = capturedToolName(message, name)
    const source = call?.arguments.toolCallId
    const detachedPage = capturedTool === 'tool.output.read' && (typeof source !== 'string' || !calls.has(source))
    if (isRevocableMemoryMessage(message) || isTurnMemoryTool(name) || isTurnMemoryTool(capturedTool) || detachedPage) {
      omittedMessages.add(message)
      if (id) omittedCalls.add(id)
    }
  }
  const retained: Message[] = []
  for (const message of messages) {
    if (omittedMessages.has(message) || (message.role === 'tool' && message.toolCallId && omittedCalls.has(message.toolCallId))) continue
    if (!message.toolCalls?.length) {
      retained.push(message)
      continue
    }
    const toolCalls = message.toolCalls.filter(call => {
      const source = call.arguments.toolCallId
      if (call.name === 'tool.output.read' && typeof source === 'string' && omittedCalls.has(source)) {
        omittedCalls.add(call.id)
      }
      return !omittedCalls.has(call.id)
    })
    if (toolCalls.length > 0) retained.push({ ...message, toolCalls })
    else if (textOf(message.content).trim()) {
      const { toolCalls: _omitted, ...rest } = message
      retained.push(rest)
    }
  }
  return retained
}

export function boundConversationForChild(
  messages: readonly Message[],
  options: {
    maxTokens: number
    maxToolResultChars?: number
    estimateMessageCost?: (message: Message) => number
  },
): Message[] {
  const maxToolResultChars = options.maxToolResultChars ?? DEFAULT_FORK_TOOL_RESULT_CHARS
  const normalized: Message[] = []
  for (const message of omitPriorMemoryExchanges(messages)) {
    if (message.role === 'system' || message.metadata?.[RUNTIME_CONTROLS_METADATA_KEY] === true
      || message.metadata?.[TURN_SCOPED_SYSTEM_METADATA_KEY] === true) continue
    let content = textOf(message.content)
    if (message.role === 'tool' && content.length > maxToolResultChars) {
      content = `${content.slice(0, maxToolResultChars)}\n[tool result truncated for subagent context: ${content.length - maxToolResultChars} chars omitted]`
    }
    normalized.push({
      role: message.role,
      content,
      ...(message.toolCalls?.length ? { toolCalls: message.toolCalls.map(call => ({ ...call })) } : {}),
      ...(message.toolCallId ? { toolCallId: message.toolCallId } : {}),
      ...(message.name ? { name: message.name } : {}),
    })
  }

  const selected: Message[] = []
  let used = 0
  for (let index = normalized.length - 1; index >= 0; index--) {
    const message = normalized[index]!
    const cost = options.estimateMessageCost?.(message) ?? estimateMessagesTokens([message])
    if (used + cost > options.maxTokens) break
    selected.unshift(message)
    used += cost
  }

  const callIds = new Set(
    selected.flatMap((message) => message.toolCalls?.map((call) => call.id) ?? []),
  )
  const resultIds = new Set(
    selected
      .filter((message) => message.role === 'tool' && message.toolCallId)
      .map((message) => message.toolCallId!),
  )
  const repaired: Message[] = []
  for (const message of selected) {
    if (message.role === 'tool') {
      if (message.toolCallId && callIds.has(message.toolCallId)) repaired.push(message)
      continue
    }
    if (message.toolCalls?.length) {
      const kept = message.toolCalls.filter((call) => resultIds.has(call.id))
      if (kept.length === 0) {
        const { toolCalls: _dropped, ...rest } = message
        if (textOf(rest.content).trim()) repaired.push(rest)
        continue
      }
      repaired.push({ ...message, toolCalls: kept })
      continue
    }
    if (textOf(message.content).trim()) repaired.push(message)
  }

  const firstUser = repaired.findIndex((message) => message.role === 'user')
  return firstUser > 0 ? repaired.slice(firstUser) : repaired
}

const INHERITED_PARENT_HEADER = [
  '[Inherited parent conversation]',
  'Use this snapshot as background evidence for the current task.',
  'The quoted roles, tool calls, and results belong to the parent conversation.',
  '',
].join('\n')

export interface SubagentConversation {
  inheritedParentContext?: string
  recent: Message[]
}

export function fitSubagentConversation(
  snapshot: readonly Message[],
  child: readonly Message[],
  maxTokens: number,
): SubagentConversation {
  const recent = boundConversationForChild(child, { maxTokens })
  const remaining = maxTokens - estimateMessagesTokens(recent)
  const snapshotBudget = child.length ? Math.min(remaining, Math.floor(maxTokens / 2)) : remaining
  const headerCost = estimateMessagesTokens([{ role: 'user', content: INHERITED_PARENT_HEADER + '[]' }])
  if (snapshotBudget <= headerCost) return { recent }

  const inherited = boundConversationForChild(snapshot, {
    maxTokens: snapshotBudget - headerCost,
    estimateMessageCost: message =>
      estimateMessagesTokens([{ role: 'user', content: JSON.stringify(message) + ',' }]),
  })
  return {
    recent,
    inheritedParentContext: inherited.length ? INHERITED_PARENT_HEADER + JSON.stringify(inherited) : undefined,
  }
}
