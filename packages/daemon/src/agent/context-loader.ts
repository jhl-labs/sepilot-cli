import type { ContextCompactEvent, Message, ISessionStore, PlannerWorkingMemory, PromptSectionSpan, SessionEvent, TodoItem } from '@sepilotd/core'
import { isScopedSubagentResult, isSubagentHistoryTool, projectSubagentHistory } from '../memory/scope.js'
import { getCompactContinuationMessage, isCompactContinuationMessage, SHARED_COMPACTION_SUMMARY_POLICY } from './session-compaction.js'
import { summarizeToolOutputForAgentContext } from './tool-output.js'
import { coalesceAdjacentAssistantToolCallMessages } from './tool-protocol-context.js'
import { replayConversationTextControls, stripFollowupContinuityMessages, USER_MESSAGE_ID_METADATA_KEY } from './turn-context.js'
import type { AgentSeedContract } from './graph/types.js'
import {
  buildStateBoard,
  formatStateBoard,
  isStateBoardEnabled,
  type AgentStateBoardSource,
} from './graph/state-board.js'

export const MAX_REPEATED_PROMPT_SECTIONS = 8
const repeatedPromptSectionReference = '[This context is repeated in a later user message.]'

export function validatePromptSectionSpans(content: string, value: unknown): PromptSectionSpan[] {
  if (!Array.isArray(value) || value.length > MAX_REPEATED_PROMPT_SECTIONS) return []
  let previousEnd = 0
  for (const span of value) {
    if (!span || !Number.isSafeInteger(span.start) || !Number.isSafeInteger(span.end)
      || span.start < previousEnd || span.end <= span.start || span.end > content.length) return []
    previousEnd = span.end
  }
  return value
}

export function foldRepeatedPromptSections(
  messages: Message[],
  current?: { content: string; spans: PromptSectionSpan[] },
): Message[] {
  const seen = new Set(current?.spans.map(({ start, end }) => current.content.slice(start, end)))
  let projected: Message[] | undefined
  for (let index = messages.length - 1; index >= 0; index--) {
    const message = messages[index]!
    if (message.role !== 'user' || typeof message.content !== 'string') continue
    const { content } = message
    const spans = validatePromptSectionSpans(content, message.metadata?.repeatedPromptSections)
    if (!spans.length) continue
    const sections = spans.map(({ start, end }) => content.slice(start, end))
    if (sections.some(section => seen.has(section))) {
      let prefix = ''
      let cursor = 0
      const retained: PromptSectionSpan[] = []
      for (const [spanIndex, { start, end }] of spans.entries()) {
        const section = sections[spanIndex]!
        prefix += content.slice(cursor, start)
        if (seen.has(section)) prefix += repeatedPromptSectionReference
        else {
          retained.push({ start: prefix.length, end: prefix.length + section.length })
          prefix += section
        }
        cursor = end
      }
      projected ??= [...messages]
      projected[index] = {
        ...message,
        content: prefix + content.slice(cursor),
        metadata: { ...message.metadata, repeatedPromptSections: retained },
      }
    }
    for (const section of sections) seen.add(section)
  }
  return projected ?? messages
}

export async function loadSessionContext(
  sessionStore: ISessionStore,
  sessionId: string,
  maxMessages?: number,
): Promise<Message[]> {
  return replaySessionContext(await sessionStore.getEvents(sessionId), maxMessages)
}

function selectSessionCompaction(events: readonly SessionEvent[]) {
  const eventIndices = new Map<string, number>()
  const outputPageStarts = new Map<string, number>()
  const checkpoints: { event: ContextCompactEvent; throughIndex: number }[] = []
  let firstScopedEvent = Number.POSITIVE_INFINITY
  for (const [index, event] of events.entries()) {
    if (event.type === 'tool_call' && index < firstScopedEvent) {
      if (isSubagentHistoryTool(event.tool)) firstScopedEvent = index
      else if (event.tool === 'tool.output.read') outputPageStarts.set(event.id, index)
    } else if (event.type === 'tool_result') {
      const pageStart = outputPageStarts.get(event.toolCallId)
      if (pageStart !== undefined && pageStart < firstScopedEvent
        && isScopedSubagentResult('tool.output.read', event.output, event.metadata)) {
        firstScopedEvent = pageStart
      }
    } else if (event.type === 'context_compact') {
      const throughIndex = event.throughEventId === undefined ? index - 1 : eventIndices.get(event.throughEventId)
      if (throughIndex !== undefined) {
        const tail = event.preservedMessages
        if (throughIndex < firstScopedEvent && tail && projectSubagentHistory(tail) !== tail) {
          firstScopedEvent = throughIndex
        }
        checkpoints.push({ event, throughIndex })
      }
    }
    eventIndices.set(event.id, index)
  }

  let selected: (typeof checkpoints)[number] | undefined
  for (const checkpoint of checkpoints) {
    const { event, throughIndex } = checkpoint
    const proven = event.throughEventId !== undefined && event.summaryPolicy === SHARED_COMPACTION_SUMMARY_POLICY
    if ((proven || throughIndex < firstScopedEvent) && (!selected || throughIndex > selected.throughIndex)) {
      selected = checkpoint
    }
  }
  return selected
}

export function replaySessionContext(events: readonly SessionEvent[], maxMessages?: number): Message[] {
  return renderSessionContext(replaySessionContextSnapshot(events), maxMessages ?? DEFAULT_SESSION_CONTEXT_MAX_MESSAGES)
}

interface SessionContextSnapshot {
  conversation: Message[]
  stateBoard: Message | null
}

export function replaySessionContextSnapshot(events: readonly SessionEvent[]): SessionContextSnapshot {
  const checkpoint = selectSessionCompaction(events)
  const preserved = stripFollowupContinuityMessages(checkpoint?.event.preservedMessages ?? [])
  const messages: Message[] = checkpoint
    ? [{
      role: 'system',
      content: getCompactContinuationMessage(checkpoint.event.summary, {
        recentMessagesPreserved: preserved.length > 0,
        suppressFollowUpQuestions: true,
      }),
    }, ...preserved]
    : []
  let rehydratedContract: AgentSeedContract | undefined
  let rehydratedTodos: TodoItem[] | undefined
  let rehydratedPlannerMemory: PlannerWorkingMemory | undefined
  const toolNameByCallId = new Map<string, string>()

  const throughIndex = checkpoint?.throughIndex ?? -1
  for (const [index, event] of events.entries()) {
    switch (event.type) {
      case 'run_contract':
        rehydratedContract = event.contract
        break
      case 'todo_list':
        rehydratedTodos = event.items
        break
      case 'planner_working_memory_updated':
        rehydratedPlannerMemory = event.workingMemory
        break
      case 'tool_call':
        toolNameByCallId.set(event.id, event.tool)
        break
    }
    if (index <= throughIndex) continue

    switch (event.type) {
      case 'user_message': {
        const content = replayConversationTextControls(event.content)
        messages.push({
          role: 'user',
          content,
          metadata: {
            [USER_MESSAGE_ID_METADATA_KEY]: event.id,
            ...(content === event.content && event.repeatedPromptSections?.length
              ? { repeatedPromptSections: event.repeatedPromptSections } : {}),
          },
        })
        break
      }
      case 'assistant_message':
        messages.push({ role: 'assistant', content: replayConversationTextControls(event.content) })
        break
      case 'tool_call':
        messages.push({
          role: 'assistant',
          content: '',
          toolCalls: [{ id: event.id, name: event.tool, arguments: event.input }],
        })
        break
      case 'tool_result':
        {
          const toolName = toolNameByCallId.get(event.toolCallId)
          messages.push({
            role: 'tool',
            content: summarizeToolOutputForAgentContext(
              toolName ?? '',
              event.output,
              event.toolCallId,
            ),
            toolCallId: event.toolCallId,
            ...(toolName ? { name: toolName } : {}),
            metadata: {
              ...(event.metadata ?? {}),
              status: event.status,
            },
          })
        }
        break
    }
  }

  const normalizedMessages = coalesceAdjacentAssistantToolCallMessages(messages)
  return {
    conversation: foldRepeatedPromptSections(stripStalePlannerBlocks(normalizedMessages)),
    stateBoard: buildRehydratedBoardMessage(rehydratedContract, rehydratedTodos, rehydratedPlannerMemory),
  }
}

export function renderSessionContext(snapshot: SessionContextSnapshot, maxMessages?: number): Message[] {
  const conversation = trimMessagesToLimit(snapshot.conversation, maxMessages)
  return snapshot.stateBoard ? [snapshot.stateBoard, ...conversation] : conversation
}

export function buildRehydratedBoardMessage(
  contract: AgentSeedContract | undefined,
  todos: TodoItem[] | undefined,
  plannerWorkingMemory: PlannerWorkingMemory | undefined,
): Message | null {
  if (!isStateBoardEnabled()) return null
  if (!contract && !(todos && todos.length > 0) && !plannerWorkingMemory) return null
  const source: AgentStateBoardSource = {
    seedContract: contract,
    todoList: todos,
    plannerWorkingMemory,
  }
  const board = buildStateBoard(source)
  board.evidenceSection = null
  const formatted = formatStateBoard(board)
  return formatted ? { role: 'system', content: formatted } : null
}

export const DEFAULT_SESSION_CONTEXT_MAX_MESSAGES = 50

export function resolveSessionContextMaxMessages(): number {
  const raw = Number(process.env.SEPILOTD_SESSION_CONTEXT_MAX_MESSAGES)
  if (Number.isFinite(raw) && raw >= 4) {
    return Math.floor(raw)
  }
  return DEFAULT_SESSION_CONTEXT_MAX_MESSAGES
}

export function trimMessagesToLimit(
  messages: Message[],
  maxMessages: number | undefined,
): Message[] {
  if (maxMessages === undefined || messages.length <= maxMessages) {
    return messages
  }
  const checkpoint = isCompactContinuationMessage(messages[0]) ? messages[0] : undefined
  const prefixLength = checkpoint ? 1 : 0
  let keepFrom = messages.length - Math.max(0, maxMessages - prefixLength)
  while (keepFrom > prefixLength && messages[keepFrom]?.role === 'tool') {
    keepFrom -= 1
  }
  const recent = messages.slice(keepFrom)
  return checkpoint ? [checkpoint, ...recent] : recent
}

const PLANNER_BLOCK_REGEX = /\n?```(?:planner|json:planner)\s*\n[\s\S]*?\n?```\s*$/i

export function stripStalePlannerBlocks(messages: Message[]): Message[] {
  let lastAssistantIdx = -1
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]
    if (message.role !== 'assistant' || typeof message.content !== 'string') continue
    if (message.toolCalls && message.toolCalls.length > 0) continue
    if (message.content.trim().length === 0) continue
    if (lastAssistantIdx < 0) lastAssistantIdx = i
    if (PLANNER_BLOCK_REGEX.test(message.content)) {
      lastAssistantIdx = i
      break
    }
  }
  if (lastAssistantIdx < 0) return messages
  let changed = false
  const next = messages.map((message, i) => {
    if (i === lastAssistantIdx) return message
    if (message.role !== 'assistant' || typeof message.content !== 'string') return message
    if (!PLANNER_BLOCK_REGEX.test(message.content)) return message
    changed = true
    return { ...message, content: message.content.replace(PLANNER_BLOCK_REGEX, '').trimEnd() }
  })
  return changed ? next : messages
}

export function estimateTokens(messages: Message[]): number {
  let chars = 0
  for (const msg of messages) {
    if (typeof msg.content === 'string') chars += msg.content.length
    else if (Array.isArray(msg.content)) {
      for (const part of msg.content) {
        if (part.type === 'text') chars += part.text.length
      }
    }
  }
  return Math.ceil(chars / 4)
}
