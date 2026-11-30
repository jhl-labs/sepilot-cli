export type SessionExportFormat = 'markdown' | 'json'

export type SessionExportView = 'full' | 'transcript'

export interface SessionExportOptions {
  format: SessionExportFormat
  outputPath: string | null
  view: SessionExportView
}

const SESSION_EXPORT_FORMAT_ALIASES: Record<string, SessionExportFormat> = {
  markdown: 'markdown',
  md: 'markdown',
  json: 'json',
}

export function parseSessionExportArgs(
  args: string[],
): SessionExportOptions {
  const tokens = args.filter((arg) => arg.trim().length > 0)
  let view: SessionExportView = 'transcript'
  if (tokens[0]?.toLowerCase() === 'full') {
    view = 'full'
    tokens.shift()
  }
  const [firstArg, ...restArgs] = tokens
  const normalizedFormat = firstArg
    ? SESSION_EXPORT_FORMAT_ALIASES[firstArg.trim().toLowerCase()]
    : undefined
  const pathTokens = normalizedFormat ? restArgs : tokens
  const outputPath = pathTokens.join(' ').trim()
  return {
    format: normalizedFormat ?? 'markdown',
    outputPath: outputPath.length > 0 ? outputPath : null,
    view,
  }
}

export function buildSessionExportFilename(
  sessionId: string,
  format: SessionExportFormat,
): string {
  const trimmed = sessionId.replace(/^session-/, '')
  const safe = trimmed.replace(/[^A-Za-z0-9_-]/g, '-').slice(0, 8) || 'unknown'
  return `session-${safe}.${format === 'json' ? 'json' : 'md'}`
}
