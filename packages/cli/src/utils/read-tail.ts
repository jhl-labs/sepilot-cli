import { open } from 'node:fs/promises'

const CHUNK_BYTES = 64 * 1024

export async function readTailLines(path: string, maxLines: number): Promise<{ lines: string[]; size: number }> {
  const handle = await open(path, 'r')
  try {
    const { size } = await handle.stat()
    let position = size
    let text = ''
    while (position > 0 && text.split('\n').filter(Boolean).length <= maxLines) {
      const length = Math.min(CHUNK_BYTES, position)
      position -= length
      const buffer = Buffer.alloc(length)
      await handle.read(buffer, 0, length, position)
      text = buffer.toString('utf-8') + text
    }
    const lines = text.split('\n').filter(Boolean)
    const complete = position === 0 ? lines : lines.slice(1)
    return { lines: complete.slice(-maxLines), size }
  } finally {
    await handle.close()
  }
}

export async function readAppendedLines(path: string, from: number): Promise<{ lines: string[]; offset: number }> {
  const handle = await open(path, 'r')
  try {
    const { size } = await handle.stat()
    const start = size < from ? 0 : from
    if (size === start) return { lines: [], offset: start }
    const buffer = Buffer.alloc(size - start)
    await handle.read(buffer, 0, buffer.length, start)
    const text = buffer.toString('utf-8')
    const lastNewline = text.lastIndexOf('\n')
    if (lastNewline < 0) return { lines: [], offset: start }
    const consumed = Buffer.byteLength(text.slice(0, lastNewline + 1), 'utf-8')
    return { lines: text.slice(0, lastNewline).split('\n').filter(Boolean), offset: start + consumed }
  } finally {
    await handle.close()
  }
}
