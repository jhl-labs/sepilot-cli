const CONTEXT_CHARS = 40

export function findMatchSnippet(
  events: ReadonlyArray<{ type?: string; content?: unknown }>,
  query: string,
): { role: 'user' | 'assistant'; text: string } | null {
  const needle = query.trim().toLocaleLowerCase()
  if (!needle) return null
  for (const event of events) {
    if ((event.type !== 'user_message' && event.type !== 'assistant_message') || typeof event.content !== 'string') continue
    const flat = event.content.replace(/\s+/g, ' ').trim()
    const at = flat.toLocaleLowerCase().indexOf(needle)
    if (at < 0) continue
    const start = Math.max(0, at - CONTEXT_CHARS)
    const end = Math.min(flat.length, at + needle.length + CONTEXT_CHARS)
    const text = `${start > 0 ? '…' : ''}${flat.slice(start, end)}${end < flat.length ? '…' : ''}`
    return { role: event.type === 'user_message' ? 'user' : 'assistant', text }
  }
  return null
}
