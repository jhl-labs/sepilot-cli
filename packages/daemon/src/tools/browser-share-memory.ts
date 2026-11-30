import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { createLogger } from '../logger.js'

export type BrowserShareEndReason = 'tab_closed' | 'browser_disconnected' | 'daemon_restarted'

export interface BrowserShareRecord {
  sessionId: string
  targetId: string
  origin: string
  label: string
  attachedAt: number
  endedAt?: number
  endReason?: BrowserShareEndReason
}

export interface BrowserShareSeal {
  encrypt(plaintext: string): string
  decrypt(ciphertext: string): string
}

const logger = createLogger('browser.share-memory')
const RECORD_TTL_MS = 24 * 60 * 60_000
const MAX_RECORDS = 50
const FILE_VERSION = 1

export function originOf(url: string): string | undefined {
  try {
    const parsed = new URL(url)
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.origin : undefined
  } catch {
    return undefined
  }
}

export class BrowserShareMemory {
  private records = new Map<string, BrowserShareRecord>()
  private writes: Promise<void> = Promise.resolve()

  constructor(
    private readonly options: { file?: string; seal?: BrowserShareSeal; now?: () => number } = {},
  ) {}

  private now(): number {
    return (this.options.now ?? Date.now)()
  }

  async load(): Promise<void> {
    if (!this.options.file) return
    let raw: string
    try {
      raw = await readFile(this.options.file, 'utf8')
    } catch {
      return
    }
    try {
      const text = this.options.seal ? this.options.seal.decrypt(raw.trim()) : raw
      const parsed = JSON.parse(text) as { version?: number; records?: BrowserShareRecord[] }
      if (parsed.version !== FILE_VERSION || !Array.isArray(parsed.records)) return
      const endedAt = this.now()
      for (const record of parsed.records) {
        if (!isRecord(record)) continue
        this.records.set(
          record.sessionId,
          record.endedAt ? record : { ...record, endedAt, endReason: 'daemon_restarted' },
        )
      }
      this.prune()
    } catch (error) {
      logger.warn('Ignoring unreadable browser share memory', {
        error: error instanceof Error ? error.message : String(error),
      })
    }
  }

  remember(input: { sessionId: string; targetId: string; url: string; label: string }): void {
    const origin = originOf(input.url)
    if (!origin) return
    this.records.set(input.sessionId, {
      sessionId: input.sessionId,
      targetId: input.targetId,
      origin,
      label: input.label.slice(0, 100),
      attachedAt: this.now(),
    })
    this.persist()
  }

  ended(sessionId: string, reason: BrowserShareEndReason): void {
    const record = this.records.get(sessionId)
    if (!record || record.endedAt) return
    this.records.set(sessionId, { ...record, endedAt: this.now(), endReason: reason })
    this.persist()
  }

  forget(sessionId: string): void {
    if (this.records.delete(sessionId)) this.persist()
  }

  restorable(sessionId: string): BrowserShareRecord | undefined {
    this.prune()
    const record = this.records.get(sessionId)
    return record?.endedAt ? { ...record } : undefined
  }

  flush(): Promise<void> {
    return this.writes
  }

  private prune(): void {
    const cutoff = this.now() - RECORD_TTL_MS
    for (const [sessionId, record] of this.records) {
      if ((record.endedAt ?? record.attachedAt) < cutoff) this.records.delete(sessionId)
    }
    const overflow = this.records.size - MAX_RECORDS
    if (overflow > 0) {
      const oldest = [...this.records.values()]
        .sort((a, b) => (a.endedAt ?? a.attachedAt) - (b.endedAt ?? b.attachedAt))
        .slice(0, overflow)
      for (const record of oldest) this.records.delete(record.sessionId)
    }
  }

  private persist(): void {
    const file = this.options.file
    if (!file) return
    this.prune()
    const body = JSON.stringify({ version: FILE_VERSION, records: [...this.records.values()] })
    const content = this.options.seal ? this.options.seal.encrypt(body) : body
    this.writes = this.writes
      .then(async () => {
        await mkdir(dirname(file), { recursive: true, mode: 0o700 })
        const temp = `${file}.${process.pid}.tmp`
        await writeFile(temp, content, { mode: 0o600 })
        await rename(temp, file)
      })
      .catch((error) => {
        logger.warn('Could not persist browser share memory', {
          error: error instanceof Error ? error.message : String(error),
        })
      })
  }
}

function isRecord(value: unknown): value is BrowserShareRecord {
  if (!value || typeof value !== 'object') return false
  const record = value as Partial<BrowserShareRecord>
  return typeof record.sessionId === 'string'
    && typeof record.targetId === 'string'
    && typeof record.origin === 'string'
    && typeof record.label === 'string'
    && typeof record.attachedAt === 'number'
    && originOf(record.origin) === record.origin
}
