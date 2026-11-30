const ISO_UTC = /\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z)\b/g

function pad(value: number): string {
  return String(value).padStart(2, '0')
}

function relative(deltaMs: number): string {
  const minutes = Math.round(Math.abs(deltaMs) / 60_000)
  const span = minutes < 1 ? 'now'
    : minutes < 60 ? `${minutes}m`
      : minutes < 48 * 60 ? `${Math.round(minutes / 60)}h`
        : `${Math.round(minutes / 1440)}d`
  if (span === 'now') return 'now'
  return deltaMs >= 0 ? `in ${span}` : `${span} ago`
}

export function formatLocalDateTime(
  value: string | number,
  layout: 'date' | 'date-minute' | 'date-second' | 'clock' = 'date-minute',
): string {
  const at = typeof value === 'number' ? value : Date.parse(value)
  if (!Number.isFinite(at)) return String(value)
  const local = new Date(at)
  const date = `${local.getFullYear()}-${pad(local.getMonth() + 1)}-${pad(local.getDate())}`
  const clock = `${pad(local.getHours())}:${pad(local.getMinutes())}:${pad(local.getSeconds())}`
  if (layout === 'date') return date
  if (layout === 'clock') return clock
  if (layout === 'date-second') return `${date} ${clock}`
  return `${date} ${clock.slice(0, 5)}`
}

export function formatLocalTimestamp(iso: string, now: number = Date.now()): string {
  const at = Date.parse(iso)
  if (!Number.isFinite(at)) return iso
  return `${formatLocalDateTime(at)} (${relative(at - now)})`
}

export function localizeIsoTimestamps(text: string, now: number = Date.now()): string {
  return text.replace(ISO_UTC, (iso) => formatLocalTimestamp(iso, now))
}
