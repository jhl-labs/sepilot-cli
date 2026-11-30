import { ThinkingLevel, type ILLMProvider } from '@sepilotd/core'
import { runAuxiliaryLlmChat, type AuxiliaryLlmTurnBudget } from './auxiliary-llm.js'
import type { ProviderCircuitBreaker } from '../providers/circuit-breaker.js'

const MAX_TITLE_LENGTH = 60

export function fallbackSessionTitle(message: string): string {
  const normalized = message.trim().replace(/\s+/g, ' ')
  const firstSentence = normalized.match(/^[^.!?\n]+[.!?]?/)?.[0] ?? normalized
  if (firstSentence.length <= 50) return firstSentence || '새 대화'
  return `${firstSentence.slice(0, 47)}...`
}

export function cleanGeneratedTitle(raw: string): string {
  const line = raw.split('\n').map((part) => part.trim()).find((part) => part.length > 0) ?? ''
  let title = line
    .replace(/^(?:title|제목)\s*[:：]\s*/i, '')
    .replace(/^#+\s*/, '')
    .replace(/^[*_`]+|[*_`]+$/g, '')
    .trim()
  const quotes: Array<[string, string]> = [['"', '"'], ["'", "'"], ['“', '”'], ['‘', '’'], ['「', '」'], ['『', '』']]
  for (const [open, close] of quotes) {
    if (title.length >= 2 && title.startsWith(open) && title.endsWith(close)) title = title.slice(open.length, -close.length).trim()
  }
  return title.replace(/[.。]$/, '').trim()
}

export async function generateSessionTitle(
  provider: ILLMProvider,
  model: string,
  firstMessage: string,
  assistantReply: string,
  options: { signal?: AbortSignal; breaker?: ProviderCircuitBreaker; budget?: AuxiliaryLlmTurnBudget } = {},
): Promise<string> {
  try {
    const response = await runAuxiliaryLlmChat({
      provider,
      request: {
        model,
        messages: [{
          role: 'user',
          content: `Generate a short title (max 50 chars) for a conversation that starts with:\nUser: ${firstMessage.slice(0, 200)}\nAssistant: ${assistantReply.slice(0, 200)}\n\nReturn ONLY the title, no quotes, no explanation, in the same language as the user's message.`,
        }],
        maxTokens: 30,
        thinkingLevel: ThinkingLevel.Off,
      },
      label: 'Session title generator',
      signal: options.signal,
      breaker: options.breaker,
      budget: options.budget,
    })
    const title = typeof response.message.content === 'string' ? cleanGeneratedTitle(response.message.content) : ''
    return title.length > 0 && title.length <= MAX_TITLE_LENGTH ? title : fallbackSessionTitle(firstMessage)
  } catch {
    return fallbackSessionTitle(firstMessage)
  }
}
