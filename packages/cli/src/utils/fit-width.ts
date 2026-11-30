import stringWidth from 'string-width'

const segmenter = new Intl.Segmenter(undefined, { granularity: 'grapheme' })

export function fitToWidth(text: string, width: number): string {
  const total = stringWidth(text)
  if (total <= width) return text + ' '.repeat(width - total)
  let used = 0
  let out = ''
  for (const { segment } of segmenter.segment(text)) {
    const next = stringWidth(segment)
    if (used + next > width - 1) break
    out += segment
    used += next
  }
  return `${out}…${' '.repeat(Math.max(0, width - 1 - used))}`
}
