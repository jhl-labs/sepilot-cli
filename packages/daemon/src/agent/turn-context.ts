import type { Message } from '@sepilotd/core'
import { RUNTIME_CONTROLS_METADATA_KEY, TURN_SCOPED_SYSTEM_METADATA_KEY } from './prompt-sections.js'

export const USER_MESSAGE_ID_METADATA_KEY = 'sepilot.userMessageId'
export const CURRENT_AGENT_TURN_USER_METADATA_KEY = 'currentAgentTurnUserInput'
export const CURRENT_AGENT_TURN_INSTRUCTION_METADATA_KEY = 'currentAgentTurnInstruction'

function contentEquals(left: Message['content'], right: Message['content']): boolean {
  if (typeof left === 'string' || typeof right === 'string') return left === right
  return JSON.stringify(left) === JSON.stringify(right)
}

function clearCurrentAgentTurnMarkers(messages: Message[]): Message[] {
  return messages.map((message) => {
    if (message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY] !== true) {
      return message
    }
    const metadata = { ...message.metadata }
    delete metadata[CURRENT_AGENT_TURN_USER_METADATA_KEY]
    delete metadata[CURRENT_AGENT_TURN_INSTRUCTION_METADATA_KEY]
    const messageWithoutMarker: Message = { ...message, metadata }
    if (Object.keys(metadata).length === 0) {
      delete messageWithoutMarker.metadata
    }
    return messageWithoutMarker
  })
}

function currentUserMetadata(
  metadata: Message['metadata'],
  instruction?: string,
  userMessageId?: string,
): NonNullable<Message['metadata']> {
  return {
    ...metadata,
    [CURRENT_AGENT_TURN_USER_METADATA_KEY]: true,
    ...(instruction ? { [CURRENT_AGENT_TURN_INSTRUCTION_METADATA_KEY]: instruction } : {}),
    ...(userMessageId ? { [USER_MESSAGE_ID_METADATA_KEY]: userMessageId } : {}),
  }
}

function markCurrentAgentTurnUserMessage(
  messages: Message[],
  content: Message['content'],
  instruction?: string,
  userMessageId?: string,
  currentIndex = -1,
): Message[] {
  if (currentIndex < 0 && userMessageId) {
    currentIndex = messages.findLastIndex(message => message.role === 'user'
      && message.metadata?.[USER_MESSAGE_ID_METADATA_KEY] === userMessageId)
  } else if (currentIndex < 0) {
    const trailingIndex = messages.findLastIndex(message => message.role !== 'system')
    const trailing = messages[trailingIndex]
    if (trailing?.role === 'user' && !trailing.metadata?.[USER_MESSAGE_ID_METADATA_KEY]
      && contentEquals(trailing.content, content)) {
      currentIndex = trailingIndex
    }
  }

  if (currentIndex < 0) {
    return [...messages, {
      role: 'user',
      content,
      metadata: currentUserMetadata(undefined, instruction, userMessageId),
    }]
  }

  return messages.map((message, index) => {
    if (index !== currentIndex) return message
    const metadata = currentUserMetadata(message.metadata, instruction, userMessageId)
    if (!contentEquals(message.content, content)) delete metadata.repeatedPromptSections
    return { ...message, content, metadata }
  })
}

export function beginCurrentAgentTurnUserMessage(
  messages: Message[],
  content: Message['content'],
  instruction?: string,
  userMessageId?: string,
): Message[] {
  return markCurrentAgentTurnUserMessage(
    clearCurrentAgentTurnMarkers(messages),
    content,
    instruction,
    userMessageId,
  )
}

export function ensureCurrentAgentTurnUserMessage(
  messages: Message[],
  content: Message['content'],
  instruction?: string,
  userMessageId?: string,
): Message[] {
  const markedIndexes = messages.flatMap((message, index) =>
    message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY] === true ? [index] : [],
  )
  const currentIndex = markedIndexes.findLast((index) => {
    const message = messages[index]!
    const storedId = message.metadata?.[USER_MESSAGE_ID_METADATA_KEY]
    if (message.role !== 'user') return false
    if (storedId && userMessageId) return storedId === userMessageId
    return contentEquals(message.content, content)
  })
  if (markedIndexes.length === 1 && currentIndex !== undefined) {
    const current = messages[currentIndex]!
    if ((!userMessageId || current.metadata?.[USER_MESSAGE_ID_METADATA_KEY] === userMessageId)
      && contentEquals(current.content, content)
      && (!instruction || current.metadata?.[CURRENT_AGENT_TURN_INSTRUCTION_METADATA_KEY] === instruction)) {
      return messages
    }
  }

  return markCurrentAgentTurnUserMessage(
    clearCurrentAgentTurnMarkers(messages),
    content,
    instruction,
    userMessageId,
    currentIndex,
  )
}

const FOLLOWUP_CONTINUITY_HEADING = '[Follow-up continuity]\n'
const SIMPLE_AFFIRMATION_PATTERN = /^(?:yes|y|ok|okay|sure|go ahead|please do|do it|continue|proceed|sounds good|that works|응|네|예|ㅇㅇ|그래|좋아|좋습니다|좋아요|알겠어|알겠습니다|오케이)(?:[.!?~\s]+.*)?$/i
const ACTIONABLE_FOLLOWUP_PATTERN = /(?:그렇게|그거|그걸|그대로|방금|이어서|나머지).*(?:해|해줘|해주세요|진행|계속|하라고|해봐)|^(?:진행해|진행해줘|계속해|계속 진행해|해줘|해주세요|부탁해|부탁드립니다)(?:[.!?~\s]+.*)?$/i

function normalizeText(value: string): string {
  return replayConversationTextControls(value).trim().replace(/\s+/g, ' ')
}

const conversationGraphemeSegmenter = new Intl.Segmenter(undefined, {
  granularity: 'grapheme',
})

export function replayConversationTextControls(input: string): string {
  let value = ''
  for (const ch of input) {
    if (ch === '\x7f' || ch === '\b') {
      const segments = [...conversationGraphemeSegmenter.segment(value)]
      const previous = segments.at(-1)
      value = previous ? value.slice(0, previous.index) : ''
      continue
    }
    if (ch < ' ' && ch !== '\n' && ch !== '\t') continue
    value += ch
  }
  return value.normalize('NFC')
}

function extractTextContent(message: Message): string {
  if (typeof message.content === 'string') {
    return message.content
  }

  if (Array.isArray(message.content)) {
    return message.content
      .filter((part): part is Extract<typeof part, { type: 'text' }> => part.type === 'text')
      .map((part) => part.text)
      .join(' ')
  }

  return ''
}

export function isLikelyShortFollowup(input: string): boolean {
  const normalized = normalizeText(input)
  if (!normalized || normalized.length > 80) {
    return false
  }

  return SIMPLE_AFFIRMATION_PATTERN.test(normalized)
    || ACTIONABLE_FOLLOWUP_PATTERN.test(normalized)
}

export function stripTrailingDuplicateUserMessage(
  input: string,
  previousMessages?: Message[],
): Message[] | undefined {
  if (!previousMessages?.length) {
    return previousMessages
  }

  const normalizedInput = normalizeText(input)
  if (!normalizedInput) {
    return previousMessages
  }

  let end = previousMessages.length
  while (end > 0) {
    const candidate = previousMessages[end - 1]
    if (candidate.role !== 'user' || candidate.metadata?.[USER_MESSAGE_ID_METADATA_KEY]) {
      break
    }

    const content = normalizeText(extractTextContent(candidate))
    if (content !== normalizedInput) {
      break
    }

    end -= 1
  }

  return end === previousMessages.length
    ? previousMessages
    : previousMessages.slice(0, end)
}

export function stripFollowupContinuityMessages(messages: readonly Message[]): Message[] {
  return messages.filter(message => message.role !== 'system'
    || typeof message.content !== 'string'
    || !message.content.startsWith(FOLLOWUP_CONTINUITY_HEADING))
}

export function followupContinuityRenderer(history: readonly Message[]): ((selected: Message[]) => Message[]) | undefined {
  const index = history.findLastIndex(message => message.role === 'user'
    && message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY] === true)
  if (index < 1) return
  const current = history[index]!
  const primaryInstruction = current.metadata?.[CURRENT_AGENT_TURN_INSTRUCTION_METADATA_KEY]
  const input = typeof primaryInstruction === 'string' ? primaryInstruction : current.content
  if (typeof input !== 'string' || !isLikelyShortFollowup(input)) return
  const previous = history.slice(0, index).findLast(message =>
    message.role !== 'system' && message.metadata?.[RUNTIME_CONTROLS_METADATA_KEY] !== true)
  if (previous?.role !== 'assistant' || previous.toolCalls?.length || !extractTextContent(previous).trim()) return

  return selected => {
    const index = selected.indexOf(current)
    if (index < 1 || !selected.includes(previous)) return selected
    const note: Message = {
      role: 'system',
      metadata: { [TURN_SCOPED_SYSTEM_METADATA_KEY]: true },
      content: FOLLOWUP_CONTINUITY_HEADING + [
        'A brief reply may refer to the preceding assistant response.',
        'Resolve that reference using the complete current user message, including its scope, corrections, and cancellations.',
        'Apply the ordinary tool policy and any required approval steps to the action the user requests.',
      ].join(' '),
    }
    return [...selected.slice(0, index), note, ...selected.slice(index)]
  }
}

export function preparePreviousMessagesForTurn(
  input: string,
  previousMessages?: Message[],
  userMessageId?: string,
): Message[] | undefined {
  if (!previousMessages) return undefined
  const history = stripFollowupContinuityMessages(previousMessages)
  return userMessageId ? history : stripTrailingDuplicateUserMessage(input, history)
}
