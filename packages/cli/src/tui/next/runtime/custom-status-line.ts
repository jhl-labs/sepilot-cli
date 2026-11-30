import { spawn } from 'node:child_process'
import { terminalSafeText } from '../../../utils/terminal-safe-text.js'

export interface StatusLineInput {
  session_id: string | null
  cwd: string
  workspace: { current_dir: string }
  model: { id: string; display_name: string }
  autonomy: string
  plan_mode: boolean
  cost: { total_cost_usd: number }
  context_window: {
    used_percentage: number | null
    used_tokens: number | null
    context_window_size: number | null
  }
}

export interface StatusLineFacts {
  sessionId: string | null
  cwd: string
  provider: string
  model: string
  autonomy: string
  planMode: boolean
  costUsd: number
  contextPercent: number | null
  contextTokens: number | null
  contextWindow: number | null
}

export function buildStatusLineInput(facts: StatusLineFacts): StatusLineInput {
  return {
    session_id: facts.sessionId,
    cwd: facts.cwd,
    workspace: { current_dir: facts.cwd },
    model: { id: `${facts.provider}/${facts.model}`, display_name: facts.model },
    autonomy: facts.autonomy,
    plan_mode: facts.planMode,
    cost: { total_cost_usd: facts.costUsd },
    context_window: {
      used_percentage: facts.contextPercent,
      used_tokens: facts.contextTokens,
      context_window_size: facts.contextWindow,
    },
  }
}

export const STATUS_LINE_TIMEOUT_MS = 2_000
const MAX_STATUS_LINE_OUTPUT_BYTES = 4_096
const MAX_STATUS_LINE_CHARS = 300

export function firstStatusLine(output: string): string {
  const line = terminalSafeText(output)
    .split('\n')
    .map((entry) => entry.replace(/\t/g, ' ').trimEnd())
    .find((entry) => entry.trim())
  return (line ?? '').slice(0, MAX_STATUS_LINE_CHARS)
}

export interface RunStatusLineOptions {
  cwd: string
  signal?: AbortSignal
  timeoutMs?: number
}

export function runStatusLineCommand(
  command: string,
  input: StatusLineInput,
  { cwd, signal, timeoutMs = STATUS_LINE_TIMEOUT_MS }: RunStatusLineOptions,
): Promise<string> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error('status line command aborted'))
      return
    }
    const child = spawn(command, { cwd, shell: true, stdio: ['pipe', 'pipe', 'ignore'], windowsHide: true })
    let output = ''
    let settled = false
    const finish = (error: Error | null) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      if (error) {
        child.kill('SIGKILL')
        reject(error)
      } else {
        resolve(firstStatusLine(output))
      }
    }
    const onAbort = () => finish(new Error('status line command aborted'))
    const timer = setTimeout(() => finish(new Error(`status line command timed out after ${timeoutMs}ms`)), timeoutMs)
    signal?.addEventListener('abort', onAbort, { once: true })
    child.stdout.setEncoding('utf8')
    child.stdout.on('data', (chunk: string) => {
      if (output.length < MAX_STATUS_LINE_OUTPUT_BYTES) output += chunk.slice(0, MAX_STATUS_LINE_OUTPUT_BYTES - output.length)
    })
    child.on('error', (error) => finish(error))
    child.on('close', (code) => finish(code === 0 ? null : new Error(`status line command exited with code ${code ?? 'null'}`)))
    child.stdin.on('error', () => {})
    child.stdin.end(JSON.stringify(input))
  })
}
