import type { Message } from '../../types.js'

const REPEATABLE_OBSERVATIONS = new Set(['fs.read', 'fs.list', 'fs.glob', 'fs.search', 'git.status', 'git.diff'])

function canonicalValue(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalValue).join(',')}]`
  if (value !== null && typeof value === 'object') {
    return `{${Object.entries(value).sort(([a], [b]) => a.localeCompare(b))
      .map(([key, item]) => `${JSON.stringify(key)}:${canonicalValue(item)}`).join(',')}}`
  }
  return JSON.stringify(value) ?? 'undefined'
}

export function sameObservationRequest(left: Message, right: Message): boolean {
  const a = left.toolCall
  const b = right.toolCall
  return left.role === 'tool' && right.role === 'tool'
    && a !== undefined && b !== undefined
    && REPEATABLE_OBSERVATIONS.has(a.name)
    && a.name === b.name
    && !a.approvalRequestId && !b.approvalRequestId
    && !a.approvalState && !b.approvalState
    && (!right.toolProgress || left.toolProgress === right.toolProgress)
    && canonicalValue(a.input) === canonicalValue(b.input)
}

export function conversationPresentation(messages: Message[], isStreaming: boolean, sealedRepeatCounts?: ReadonlyMap<string, number>): Message[] {
  const rows: Message[] = []
  let pendingProgress: Message | undefined
  for (let message of messages) {
    if (message.variant === 'progress') {
      pendingProgress = message
      continue
    }
    if (message.role === 'user' || (message.role === 'assistant' && message.variant !== 'thinking')) {
      pendingProgress = undefined
    }
    if (message.toolCall && pendingProgress?.progressToolNames?.length) {
      if (pendingProgress.progressToolNames.includes(message.toolCall.name)) {
        message = { ...message, toolProgress: pendingProgress.content.split('\n', 1)[0]?.trim() }
      }
      pendingProgress = undefined
    }
    const previous = rows.at(-1)
    if (previous && sameObservationRequest(previous, message)
      && (previous.toolCall?.repeatCount ?? 1) < (sealedRepeatCounts?.get(previous.id) ?? Infinity)
      && previous.toolCall?.status === 'success' && message.toolCall?.status === 'success'
      && typeof previous.toolCall.output === 'string'
      && previous.toolCall.output === message.toolCall.output
      && previous.toolCall.meta === message.toolCall.meta
      && previous.content === message.content) {
      rows[rows.length - 1] = {
        ...previous,
        toolCall: { ...previous.toolCall, repeatCount: (previous.toolCall.repeatCount ?? 1) + 1 },
      }
    } else {
      rows.push(message)
    }
  }
  if (isStreaming && pendingProgress) rows.push(pendingProgress)
  return rows
}
