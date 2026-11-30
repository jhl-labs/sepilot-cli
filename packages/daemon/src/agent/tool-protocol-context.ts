import type { ContentPart, Message, ToolCall } from '@sepilotd/core'
import { CURRENT_AGENT_TURN_USER_METADATA_KEY, USER_MESSAGE_ID_METADATA_KEY } from './turn-context.js'

function hasOnlyEmptyTextContent(message: Message): boolean {
  return message.content === ''
    || (
      Array.isArray(message.content)
      && message.content.every((part) => part.type === 'text' && part.text.trim() === '')
    )
}

function isAdjacentToolCallFragment(previous: Message | undefined, message: Message): previous is Message {
  return previous?.role === 'assistant' && message.role === 'assistant'
    && !!previous.toolCalls?.length && !!message.toolCalls?.length
    && hasOnlyEmptyTextContent(previous) && hasOnlyEmptyTextContent(message)
}

function mergeToolCalls(
  existing: ToolCall[],
  incoming: ToolCall[],
): ToolCall[] {
  const seenIds = new Set(existing.map((toolCall) => toolCall.id))
  return [
    ...existing,
    ...incoming.filter((toolCall) => !seenIds.has(toolCall.id)),
  ]
}

export function coalesceAdjacentAssistantToolCallMessages(
  messages: readonly Message[],
): Message[] {
  const normalized: Message[] = []

  for (const message of messages) {
    const previous = normalized.at(-1)
    if (isAdjacentToolCallFragment(previous, message)) {
      normalized[normalized.length - 1] = {
        ...previous,
        toolCalls: mergeToolCalls(previous.toolCalls!, message.toolCalls!),
        ...(
          previous.metadata || message.metadata
            ? { metadata: { ...previous.metadata, ...message.metadata } }
            : {}
        ),
      }
      continue
    }

    normalized.push(message)
  }

  return normalized
}

export function visualToolCallId(message: Message): string | null {
  if (message.role !== 'user' || !Array.isArray(message.content)
    || message.metadata?.[CURRENT_AGENT_TURN_USER_METADATA_KEY]
    || message.metadata?.[USER_MESSAGE_ID_METADATA_KEY]
    || !message.content.some(part => part.type === 'image')) return null
  const text = message.content.find(
    (part): part is Extract<ContentPart, { type: 'text' }> => part.type === 'text',
  )?.text
  if (!text?.startsWith('[Visual output from ')) return null
  return text.match(/^Tool call id: (\S+)\.$/m)?.[1] ?? null
}

export interface ToolObservation {
  call: ToolCall
  result: Message
  assistantIndex: number
  resultIndex: number
  visualIndexes: number[]
}

export function collectToolObservations(messages: readonly Message[]): ToolObservation[] {
  const observations: ToolObservation[] = []
  let exchange: {
    calls: Map<string, { call: ToolCall; assistantIndex: number }>
    results: Map<string, ToolObservation>
  } | undefined
  for (const [index, message] of messages.entries()) {
    if (message.role === 'assistant') {
      if (!exchange || !isAdjacentToolCallFragment(messages[index - 1], message)) {
        exchange = message.toolCalls?.length ? { calls: new Map(), results: new Map() } : undefined
      }
      for (const call of message.toolCalls ?? []) {
        if (call.id && !exchange?.calls.has(call.id)) exchange?.calls.set(call.id, { call, assistantIndex: index })
      }
    } else if (message.role === 'tool') {
      const id = message.toolCallId
      const pending = id && exchange?.calls.get(id)
      if (!pending || !id || !exchange || exchange.results.has(id)) continue
      const observation = { ...pending, result: message, resultIndex: index, visualIndexes: [] }
      observations.push(observation)
      exchange.results.set(id, observation)
    } else if (message.role === 'user') {
      const id = visualToolCallId(message)
      const observation = id ? exchange?.results.get(id) : undefined
      if (observation) observation.visualIndexes.push(index)
      else exchange = undefined
    }
  }
  return observations
}
