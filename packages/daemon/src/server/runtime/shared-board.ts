import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

export const MAX_SHARED_BOARD_ENTRIES = 200

export function isSharedBoardEnabled(): boolean {
  const raw = process.env.SEPILOTD_SHARED_BOARD?.trim().toLowerCase()
  return raw !== 'off' && raw !== '0' && raw !== 'false'
}

export type SharedBoardEntryKind = 'failed_attempt' | 'open_question' | 'evidence' | 'message'

export interface SharedBoardEntry {
  origin: { sessionId: string; category?: string }
  kind: SharedBoardEntryKind
  payload: Record<string, unknown>
  ts: number
}

export interface SharedBoardAppend {
  origin: { sessionId: string; category?: string }
  kind: SharedBoardEntryKind
  payload: Record<string, unknown>
}

export class SharedBoard {
  private readonly boards = new Map<string, SharedBoardEntry[]>()

  constructor(private readonly dir?: string) {}

  append(parentRunId: string, entry: SharedBoardAppend, now = Date.now()): void {
    const list = this.read(parentRunId).slice()
    const stored = { ...entry, ts: now }
    list.push(stored)
    if (list.length > MAX_SHARED_BOARD_ENTRIES) {
      list.splice(0, list.length - MAX_SHARED_BOARD_ENTRIES)
    }
    this.boards.set(parentRunId, list)
    const file = this.fileFor(parentRunId)
    if (!file) return
    try {
      mkdirSync(this.dir!, { recursive: true, mode: 0o700 })
      if (list.length === MAX_SHARED_BOARD_ENTRIES && existsSync(file) && statSync(file).size > BOARD_FILE_REWRITE_BYTES) {
        writeFileSync(file, list.map((item) => JSON.stringify(item)).join('\n') + '\n', { mode: 0o600 })
      } else {
        appendFileSync(file, `${JSON.stringify(stored)}\n`, { mode: 0o600 })
      }
    } catch {
    }
  }

  read(parentRunId: string): SharedBoardEntry[] {
    const inMemory = this.boards.get(parentRunId)
    if (inMemory) return inMemory
    const loaded = this.load(parentRunId)
    if (loaded.length > 0) this.boards.set(parentRunId, loaded)
    return loaded
  }

  clear(parentRunId: string): void {
    this.boards.delete(parentRunId)
    const file = this.fileFor(parentRunId)
    if (file) rmSync(file, { force: true })
  }

  private fileFor(parentRunId: string): string | undefined {
    return this.dir ? join(this.dir, `${encodeURIComponent(parentRunId)}.jsonl`) : undefined
  }

  private load(parentRunId: string): SharedBoardEntry[] {
    const file = this.fileFor(parentRunId)
    if (!file) return []
    let raw: string
    try {
      raw = readFileSync(file, 'utf-8')
    } catch {
      return []
    }
    const entries: SharedBoardEntry[] = []
    for (const line of raw.split('\n')) {
      if (!line.trim()) continue
      try {
        const parsed = JSON.parse(line) as SharedBoardEntry
        if (parsed && typeof parsed === 'object' && typeof parsed.kind === 'string' && parsed.origin && parsed.payload) entries.push(parsed)
      } catch {
      }
    }
    return entries.slice(-MAX_SHARED_BOARD_ENTRIES)
  }
}

const BOARD_FILE_REWRITE_BYTES = 512 * 1024

export function appendSubagentFindingsToSharedBoard(
  board: SharedBoard,
  parentRunId: string,
  findings: {
    sessionId: string
    category?: string
    failedAttempts: Array<{ signature: string; tool: string; reason: string }>
    openQuestions: Array<{ id: string; text: string; blocking: boolean }>
  },
): void {
  const origin = { sessionId: findings.sessionId, category: findings.category }
  for (const attempt of findings.failedAttempts) {
    board.append(parentRunId, {
      origin,
      kind: 'failed_attempt',
      payload: { signature: attempt.signature, tool: attempt.tool, reason: attempt.reason },
    })
  }
  for (const question of findings.openQuestions) {
    board.append(parentRunId, {
      origin,
      kind: 'open_question',
      payload: { id: question.id, text: question.text, blocking: question.blocking },
    })
  }
}
