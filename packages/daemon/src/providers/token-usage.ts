import type { TokenUsage } from '@sepilotd/core'

export function accumulateTokenUsage(target: TokenUsage, source: TokenUsage): void {
  const inclusive = target.inputTokensIncludeCache === true || source.inputTokensIncludeCache === true
  const cacheTokens = (usage: TokenUsage) => (usage.cacheReadTokens ?? 0) + (usage.cacheCreationTokens ?? 0)
  if (inclusive && target.inputTokensIncludeCache !== true) target.inputTokens += cacheTokens(target)
  target.inputTokens += source.inputTokens + (inclusive && source.inputTokensIncludeCache !== true ? cacheTokens(source) : 0)
  target.outputTokens += source.outputTokens
  for (const field of ['thinkingTokens', 'cacheReadTokens', 'cacheCreationTokens', 'generationMs'] as const) {
    if (source[field] !== undefined) target[field] = (target[field] ?? 0) + source[field]
  }
  if (inclusive) target.inputTokensIncludeCache = true
  else if (source.inputTokensIncludeCache !== undefined) target.inputTokensIncludeCache = source.inputTokensIncludeCache
  if (source.firstTokenMs !== undefined) target.firstTokenMs ??= source.firstTokenMs
}
