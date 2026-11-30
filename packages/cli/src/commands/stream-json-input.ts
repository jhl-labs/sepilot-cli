import { createInterface } from 'node:readline'

export class StreamJsonInputError extends Error {
  constructor(message: string, readonly lineNumber: number) {
    super(`stream-json input line ${lineNumber}: ${message}`)
    this.name = 'StreamJsonInputError'
  }
}

export function parseStreamJsonUserLine(line: string, lineNumber: number): string | null {
  const trimmed = line.trim()
  if (!trimmed) return null
  let record: unknown
  try {
    record = JSON.parse(trimmed)
  } catch {
    throw new StreamJsonInputError('not valid JSON', lineNumber)
  }
  if (!record || typeof record !== 'object' || Array.isArray(record)) {
    throw new StreamJsonInputError('expected a JSON object', lineNumber)
  }
  const { type, message } = record as { type?: unknown; message?: unknown }
  if (type !== 'user') return null
  const content = message && typeof message === 'object'
    ? (message as { content?: unknown }).content
    : undefined
  const text = typeof content === 'string'
    ? content
    : Array.isArray(content)
      ? content
          .map((part) => {
            if (part && typeof part === 'object' && (part as { type?: unknown }).type === 'text') {
              const value = (part as { text?: unknown }).text
              return typeof value === 'string' ? value : ''
            }
            throw new StreamJsonInputError('only text content parts are supported', lineNumber)
          })
          .join('\n')
      : ''
  if (!text.trim()) throw new StreamJsonInputError('user message has no text content', lineNumber)
  return text
}

export async function* readStreamJsonUserMessages(input: NodeJS.ReadableStream): AsyncGenerator<string> {
  const lines = createInterface({ input, crlfDelay: Number.POSITIVE_INFINITY })
  let lineNumber = 0
  try {
    for await (const line of lines) {
      lineNumber += 1
      const text = parseStreamJsonUserLine(line, lineNumber)
      if (text !== null) yield text
    }
  } finally {
    lines.close()
  }
}
