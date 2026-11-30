import type { Readable } from 'node:stream'

export const DEFAULT_STDIN_WAIT_MS = 1_000

export function resolveStdinWaitMs(env: Record<string, string | undefined> = process.env): number {
  const parsed = Number(env.SEPILOT_STDIN_WAIT_MS)
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : DEFAULT_STDIN_WAIT_MS
}

export function readPipedStdin(
  stream: Readable,
  waitMs: number,
): Promise<{ text: string; timedOut: boolean }> {
  return new Promise((resolve) => {
    let data = ''
    let started = false
    const finish = (timedOut: boolean) => {
      clearTimeout(timer)
      stream.off('data', onData)
      stream.off('end', onEnd)
      if (timedOut) stream.pause()
      resolve({ text: data, timedOut })
    }
    const onData = (chunk: Buffer | string) => {
      started = true
      data += typeof chunk === 'string' ? chunk : chunk.toString('utf8')
    }
    const onEnd = () => finish(false)
    const timer = setTimeout(() => { if (!started) finish(true) }, waitMs)
    stream.on('data', onData)
    stream.once('end', onEnd)
  })
}

export function combinePromptWithStdin(prompt: string, stdinText: string): string {
  const piped = stdinText.trim()
  return piped ? `${prompt}\n\n${piped}` : prompt
}
