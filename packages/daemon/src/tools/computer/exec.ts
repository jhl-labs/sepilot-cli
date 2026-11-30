import { spawn } from 'node:child_process'
import { access, constants } from 'node:fs/promises'
import { delimiter, join } from 'node:path'

export interface RunOptions {
  signal?: AbortSignal
  timeoutMs?: number
  input?: string
  env?: NodeJS.ProcessEnv
  allowFailure?: boolean
}

export interface RunResult {
  stdout: string
  stderr: string
  code: number
}

const DEFAULT_TIMEOUT_MS = 15_000
const MAX_OUTPUT_BYTES = 10 * 1024 * 1024

export function run(command: string, args: readonly string[], options: RunOptions = {}): Promise<RunResult> {
  return new Promise<RunResult>((resolve, reject) => {
    if (options.signal?.aborted) {
      reject(new Error(`${command} aborted`))
      return
    }
    const child = spawn(command, [...args], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: options.env ?? process.env,
      windowsHide: true,
    })
    let stdout = ''
    let stderr = ''
    let size = 0
    let settled = false
    const finish = (fn: () => void): void => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      options.signal?.removeEventListener('abort', onAbort)
      fn()
    }
    const onAbort = (): void => {
      child.kill('SIGKILL')
      finish(() => reject(new Error(`${command} aborted`)))
    }
    const timer = setTimeout(() => {
      child.kill('SIGKILL')
      finish(() => reject(new Error(`${command} timed out after ${options.timeoutMs ?? DEFAULT_TIMEOUT_MS}ms`)))
    }, options.timeoutMs ?? DEFAULT_TIMEOUT_MS)
    options.signal?.addEventListener('abort', onAbort, { once: true })

    const collect = (target: 'stdout' | 'stderr') => (chunk: Buffer): void => {
      size += chunk.length
      if (size > MAX_OUTPUT_BYTES) return
      if (target === 'stdout') stdout += chunk.toString('utf8')
      else stderr += chunk.toString('utf8')
    }
    child.stdout.on('data', collect('stdout'))
    child.stderr.on('data', collect('stderr'))
    child.on('error', (error) => finish(() => reject(error)))
    child.on('close', (code) => {
      finish(() => {
        const exit = code ?? 1
        if (exit !== 0 && !options.allowFailure) {
          const detail = (stderr || stdout).trim().slice(-2000)
          reject(new Error(`${command} exited with code ${exit}${detail ? `: ${detail}` : ''}`))
          return
        }
        resolve({ stdout, stderr, code: exit })
      })
    })
    child.stdin.on('error', () => {})
    if (options.input !== undefined) child.stdin.write(options.input)
    child.stdin.end()
  })
}

const whichCache = new Map<string, Promise<string | null>>()

export function which(command: string): Promise<string | null> {
  const key = `${process.env.PATH ?? ''}\0${command}`
  let cached = whichCache.get(key)
  if (!cached) {
    cached = (async () => {
      for (const dir of (process.env.PATH ?? '').split(delimiter)) {
        if (!dir) continue
        const candidate = join(dir, command)
        try {
          await access(candidate, constants.X_OK)
          return candidate
        } catch {
        }
      }
      return null
    })()
    whichCache.set(key, cached)
  }
  return cached
}

export async function firstAvailable(commands: readonly string[]): Promise<string | null> {
  for (const command of commands) {
    if (await which(command)) return command
  }
  return null
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error('aborted'))
      return
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    const onAbort = (): void => {
      clearTimeout(timer)
      reject(new Error('aborted'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}
