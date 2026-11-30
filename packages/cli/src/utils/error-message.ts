import chalk from 'chalk'
import { detectCliLocale, type CliLocale } from './locale.js'
import { ApiHttpError } from '@sepilotd/api-client'
import { resolveCliStreamIdleMs } from './stream-idle.js'
import { resolveCliStreamConnectMs } from './stream-connect.js'
import { getOutputFormat, writeOutputText } from '../output/formatter.js'

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message
  if (typeof err === 'string') return err
  return String(err)
}

export function friendlyErrorMessage(err: unknown): string {
  if (err instanceof ApiHttpError) {
    if (err.code) return `${err.status} ${err.code}: ${err.message}`
    const legacyMatch = /^(\d{3}):\s*(\{.*\})\s*$/s.exec(err.message)
    if (legacyMatch) {
      try {
        const body = JSON.parse(legacyMatch[2])
        const inner = body?.error
        const message =
          typeof inner === 'string'
            ? inner
            : typeof inner?.message === 'string'
              ? inner.message
              : typeof body?.message === 'string'
                ? body.message
                : null
        if (message) return `${legacyMatch[1]}: ${message}`
      } catch {}
    }
    return err.message
  }

  const raw = errorMessage(err)
  const match = /^(\d{3}):\s*(\{.*\})\s*$/s.exec(raw)
  if (!match) return raw
  try {
    const body = JSON.parse(match[2])
    const inner = body?.error
    const message =
      typeof inner === 'string'
        ? inner
        : typeof inner?.message === 'string'
          ? inner.message
          : typeof body?.message === 'string'
            ? body.message
            : null
    if (message) return `${match[1]}: ${message}`
  } catch {
  }
  return raw
}

interface ParsedJsonError {
  inner: string
  code?: string
  details?: Readonly<Record<string, unknown>>
}

function parseJsonError(text: string): ParsedJsonError {
  try {
    const parsed = JSON.parse(text) as Record<string, unknown> | null
    if (!parsed || typeof parsed !== 'object') return { inner: text }
    const e = parsed.error
    if (typeof e === 'string') {
      const hasContractMessage = typeof parsed.message === 'string'
      const details = Object.fromEntries(
        Object.entries(parsed).filter(([key]) => !['error', 'message', 'requestId'].includes(key)),
      )
      return {
        inner: typeof parsed.message === 'string' ? parsed.message : e,
        code: hasContractMessage ? e : undefined,
        details: Object.keys(details).length > 0 ? details : undefined,
      }
    }
    if (e && typeof e === 'object' && !Array.isArray(e)) {
      const errorRecord = e as Record<string, unknown>
      const details = Object.fromEntries(
        Object.entries(errorRecord).filter(([key]) => !['code', 'message', 'requestId'].includes(key)),
      )
      return {
        inner: typeof errorRecord.message === 'string'
          ? errorRecord.message
          : typeof errorRecord.code === 'string'
            ? errorRecord.code
            : text,
        code: typeof errorRecord.code === 'string' ? errorRecord.code : undefined,
        details: Object.keys(details).length > 0 ? details : undefined,
      }
    }
    if (typeof parsed.message === 'string') return { inner: parsed.message }
  } catch {}
  return { inner: text }
}

function extractStatus(err: unknown): {
  status: number
  inner: string
  code?: string
  details?: Readonly<Record<string, unknown>>
} | null {
  if (err instanceof ApiHttpError) {
    const stripped = err.message.replace(/^\d{3}:\s*/, '')
    const parsed = parseJsonError(stripped)
    return {
      status: err.status,
      inner: parsed.inner,
      code: err.code ?? parsed.code,
      details: err.details ?? parsed.details,
    }
  }
  const raw = errorMessage(err)
  const streamFailure = /^chat stream failed \((\d{3})\):\s*(.+)$/s.exec(raw)
  if (streamFailure) {
    return {
      status: Number.parseInt(streamFailure[1], 10),
      ...parseJsonError(streamFailure[2]),
    }
  }
  const m = /^(\d{3}):\s*(.+)$/s.exec(raw)
  if (!m) return null
  return { status: Number.parseInt(m[1], 10), ...parseJsonError(m[2]) }
}

export interface PrintApiErrorOptions {
  hint?: string
}

export interface PrintStreamErrorOptions {
  sessionId?: string
  reachedDaemon?: boolean
}

function isTransportDropMessage(message: string): boolean {
  return (
    /^terminated$/i.test(message)
    || /socket connection was closed unexpectedly/i.test(message)
    || /\bfetch failed\b/i.test(message)
    || /\bECONNRESET\b/i.test(message)
    || /\bECONNREFUSED\b/i.test(message)
  )
}

function sanitizeTransportDropDetail(message: string): string {
  return message
    .replace(
      /\s*For more information, pass ['"]?verbose['"]?\s*:\s*true\b[\s\S]*$/i,
      '',
    )
    .trim()
}

export function classifyDaemonTransportFailure(
  err: unknown,
  reachedDaemon?: boolean,
): 'unreachable' | 'lost' | null {
  if (reachedDaemon === false && isConnectFailure(err)) return 'unreachable'
  return isRecoverableStreamDrop(err) ? 'lost' : null
}

function isConnectFailure(err: unknown): boolean {
  const cause = (err as { cause?: { code?: string } }).cause
  return cause?.code === 'ECONNREFUSED'
    || cause?.code === 'ENOTFOUND'
    || /^fetch failed$/i.test(errorMessage(err).trim())
}

export function isRecoverableStreamDrop(err: unknown): boolean {
  const message = errorMessage(err)
  const cause = (err as { cause?: { code?: string } }).cause
  return (
    isTransportDropMessage(message)
    || cause?.code === 'UND_ERR_SOCKET'
    || cause?.code === 'ECONNRESET'
    || cause?.code === 'ECONNREFUSED'
  )
}

export function formatStreamError(
  err: unknown,
  opts: PrintStreamErrorOptions = {},
): string | null {
  const message = errorMessage(err)
  if (/stream-connect-timeout/i.test(message)) {
    const connectSec = Math.round(resolveCliStreamConnectMs() / 1000)
    return [
      `The daemon did not open the chat stream within ${connectSec}s — aborted.`,
      'The request stalled during daemon preflight or intent routing, before SSE keepalive began.',
      'Check `sepilot status`, then retry. Tune SEPILOTD_STREAM_CONNECT_MS only when slow preflight is expected.',
    ].join('\n')
  }
  if (
    /stream-idle-timeout/i.test(message)
    || /This operation was aborted/i.test(message)
  ) {
    const idleSec = Math.round(
      resolveCliStreamIdleMs() / 1000,
    )
    const hint = opts.sessionId
      ? `Resume with \`sepilot sessions resume ${opts.sessionId}\`, or re-run with --session ${opts.sessionId} to retry. Tune SEPILOTD_STREAM_IDLE_MS=900000 or higher for slower models.`
      : 'Pass --session <id> next time, and tune SEPILOTD_STREAM_IDLE_MS=900000 or higher for slower models.'
    return [
      `Stream went silent for ${idleSec}s — aborted.`,
      'The daemon may be alive but the SSE reader did not see EOF.',
      hint,
    ].join('\n')
  }
  if (/Daemon chat stream ended before completion/i.test(message)) {
    const hint = opts.sessionId
      ? `Resume with \`sepilot sessions resume ${opts.sessionId}\`, or re-run with --session ${opts.sessionId} to retry.`
      : 'Pass --session <id> next time so an interrupted run can be resumed.'
    return [
      'Stream ended before the daemon sent completion.',
      'The visible response may be partial, so the CLI is treating this run as failed.',
      hint,
    ].join('\n')
  }
  const transport = classifyDaemonTransportFailure(err, opts.reachedDaemon)
  if (transport === 'unreachable') {
    const lines = [
      'Could not reach the daemon, so this message was not sent.',
      'Check it with `sepilot status` (start it with `sepilot start`), then send the message again.',
    ]
    const detail = sanitizeTransportDropDetail(message)
    if (detail) lines.push(`Detail: ${detail}`)
    return lines.join('\n')
  }
  if (transport === 'lost') {
    const lines = [
      'Connection to the daemon was lost mid-run.',
      'Check the daemon with `sepilot status`, then resume with /resume.',
    ]
    if (opts.sessionId) {
      lines.push(`CLI resume: \`sepilot sessions resume ${opts.sessionId}\`.`)
    } else {
      lines.push('For non-interactive retries, pass --session <id> next time.')
    }
    const detail = sanitizeTransportDropDetail(message)
    if (detail) lines.push(`Detail: ${detail}`)
    return lines.join('\n')
  }
  return null
}

export function formatApiError(
  err: unknown,
  opts: PrintApiErrorOptions = {},
): string | null {
  const parsed = extractStatus(err)
  if (!parsed) return null
  const { status, inner } = parsed
  if (parsed.code === 'SKILL_AUTONOMY_REQUIRED') {
    const name = typeof parsed.details?.name === 'string' ? parsed.details.name : null
    const required = typeof parsed.details?.requiredAutonomy === 'string'
      ? parsed.details.requiredAutonomy
      : null
    const current = typeof parsed.details?.currentAutonomy === 'string'
      ? parsed.details.currentAutonomy
      : null
    const lines = ['Selected skill requires a higher autonomy level (403).']
    lines.push(name && required
      ? `  Skill "${name}" requires autonomy "${required}"${current ? ` (current: "${current}")` : ''}.`
      : `  ${inner}`)
    if (required) lines.push(`Re-run with --autonomy ${required}.`)
    return lines.join('\n')
  }
  let header: string
  let detail = `  ${inner}`
  let trailer: string | null = null
  if (status === 503) {
    header = 'Daemon is unable to serve the request right now (503).'
    trailer = 'All providers may be busy or rate-limited. Retry in a moment.'
  } else if (status >= 500) {
    header = `Daemon error (${status}).`
  } else if (status >= 400) {
    header = `Request rejected (${status}).`
  } else {
    header = `Error: ${status}: ${inner}`
    detail = ''
  }
  const lines = [header]
  if (detail) lines.push(detail)
  if (trailer) lines.push(trailer)
  if (opts.hint) lines.push(opts.hint)
  return lines.join('\n')
}

function emitFriendlyMultiline(text: string): void {
  const [first, ...rest] = text.split('\n')
  console.error(chalk.red(first))
  for (const line of rest) console.error(chalk.gray(line))
}

export function printStreamError(
  err: unknown,
  opts: PrintStreamErrorOptions = {},
): boolean {
  const text = formatStreamError(err, opts)
  if (text == null) return false
  emitFriendlyMultiline(text)
  return true
}

export function apiErrorFields(err: unknown): { error: string; status?: number; code?: string } {
  const parsed = extractStatus(err)
  if (parsed) return { error: parsed.inner, status: parsed.status, ...(parsed.code ? { code: parsed.code } : {}) }
  return { error: friendlyErrorMessage(err) }
}

export function printApiError(err: unknown, opts: PrintApiErrorOptions = {}): boolean {
  const text = formatApiError(err, opts)
  if (text == null) return false
  if (getOutputFormat() === 'json') {
    const parsed = extractStatus(err)!
    writeOutputText(JSON.stringify({
      ok: false,
      error: parsed.inner,
      status: parsed.status,
      ...(parsed.code ? { code: parsed.code } : {}),
      ...(opts.hint ? { hint: opts.hint } : {}),
    }, null, 2))
    return true
  }
  emitFriendlyMultiline(text)
  return true
}

export function isDaemonUnreachable(err: unknown): boolean {
  const cause = (err as { cause?: { code?: string } }).cause
  if (
    cause?.code === 'ECONNREFUSED' ||
    cause?.code === 'ECONNRESET' ||
    cause?.code === 'ENOTFOUND'
  ) {
    return true
  }
  if (err instanceof TypeError && /fetch failed/i.test(err.message)) {
    return true
  }
  return false
}

const DAEMON_UNREACHABLE_COPY = {
  en: { headline: 'Cannot connect to sepilotd.', hint: 'Is the daemon running? Start with: sepilot start' },
  ko: { headline: 'sepilotd에 연결할 수 없습니다.', hint: 'daemon이 실행 중인가요? 시작: sepilot start' },
} as const

export function daemonUnreachableMessage(locale: CliLocale = detectCliLocale()): { headline: string; hint: string } {
  return DAEMON_UNREACHABLE_COPY[locale] ?? DAEMON_UNREACHABLE_COPY.en
}

export function daemonUnreachableText(locale?: CliLocale): string {
  const message = daemonUnreachableMessage(locale)
  return `${message.headline} ${message.hint}`
}
