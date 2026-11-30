export interface ClaudeResultAliasInput {
  content?: string
  sessionId?: string
  failed: boolean
  durationMs?: number
  usage?: unknown
}

function usageWithClaudeKeys(usage: unknown): Record<string, unknown> | undefined {
  if (!usage || typeof usage !== 'object') return undefined
  const record = usage as Record<string, unknown>
  const input = record.inputTokens
  const output = record.outputTokens
  if (typeof input !== 'number' && typeof output !== 'number') return undefined
  return {
    ...record,
    ...(typeof input === 'number' ? { input_tokens: input } : {}),
    ...(typeof output === 'number' ? { output_tokens: output } : {}),
  }
}

export function claudeResultAliases(input: ClaudeResultAliasInput): Record<string, unknown> {
  return {
    is_error: input.failed,
    ...(input.content !== undefined ? { result: input.content } : {}),
    ...(input.sessionId !== undefined ? { session_id: input.sessionId } : {}),
    ...(input.durationMs !== undefined ? { duration_ms: input.durationMs } : {}),
    ...(usageWithClaudeKeys(input.usage) ? { usage: usageWithClaudeKeys(input.usage) } : {}),
  }
}

export function resultSubtype(failed: boolean, stopReason?: unknown): 'success' | 'error' | 'error_max_turns' {
  if (!failed) return 'success'
  const code = stopReason && typeof stopReason === 'object' ? (stopReason as { code?: unknown }).code : undefined
  return code === 'iteration_budget' ? 'error_max_turns' : 'error'
}
