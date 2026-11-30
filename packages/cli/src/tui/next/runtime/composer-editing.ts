export interface ComposerEdit {
  value: string
  cursor: number
}

const isSpace = (char: string | undefined) => char !== undefined && /\s/u.test(char)

export function previousWordOffset(text: string, cursor: number, floor = 0): number {
  let index = cursor
  while (index > floor && isSpace(text[index - 1])) index -= 1
  while (index > floor && !isSpace(text[index - 1])) index -= 1
  return index
}

export function nextWordOffset(text: string, cursor: number): number {
  let index = cursor
  while (index < text.length && isSpace(text[index])) index += 1
  while (index < text.length && !isSpace(text[index])) index += 1
  return index
}

export function deleteWordBefore(text: string, cursor: number, floor = 0): ComposerEdit {
  const start = previousWordOffset(text, cursor, floor)
  return { value: text.slice(0, start) + text.slice(cursor), cursor: start }
}

export function killToLineStart(text: string, cursor: number, floor = 0): ComposerEdit {
  const lineStart = Math.max(floor, text.lastIndexOf('\n', cursor - 1) + 1)
  if (lineStart >= cursor) return { value: text, cursor }
  return { value: text.slice(0, lineStart) + text.slice(cursor), cursor: lineStart }
}

export function killToLineEnd(text: string, cursor: number): ComposerEdit {
  const newline = text.indexOf('\n', cursor)
  const lineEnd = newline === -1 ? text.length : newline
  return { value: text.slice(0, cursor) + text.slice(lineEnd), cursor }
}

export function lineUpOffset(text: string, cursor: number): number | null {
  const lineStart = text.lastIndexOf('\n', cursor - 1) + 1
  if (lineStart === 0) return null
  const column = cursor - lineStart
  const previousStart = text.lastIndexOf('\n', lineStart - 2) + 1
  const previousLength = lineStart - 1 - previousStart
  return previousStart + Math.min(column, previousLength)
}

export function lineDownOffset(text: string, cursor: number): number | null {
  const lineEnd = text.indexOf('\n', cursor)
  if (lineEnd === -1) return null
  const column = cursor - (text.lastIndexOf('\n', cursor - 1) + 1)
  const nextStart = lineEnd + 1
  const nextEnd = text.indexOf('\n', nextStart)
  const nextLength = (nextEnd === -1 ? text.length : nextEnd) - nextStart
  return nextStart + Math.min(column, nextLength)
}
