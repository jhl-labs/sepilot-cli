import { randomUUID } from 'node:crypto'
import type { ChannelMessage, IChannel } from '@sepilotd/core'
import type { SqliteDatabase } from '../db/sqlite.js'
import { createLogger } from '../logger.js'
import { openDomainDb } from '../storage/domain-db.js'
import { safeSchedulerDeliveryError } from './delivery-error.js'

const log = createLogger('scheduler:delivery-outbox')
const DEFAULT_RETRY_BACKOFF_MS = 30_000
const DEFAULT_MAX_BACKOFF_MS = 60 * 60_000
const DEFAULT_CLAIM_STALE_MS = 5 * 60_000

export type SchedulerDeliveryStatus = 'pending' | 'delivering' | 'delivered' | 'failed' | 'revoked'

export interface SchedulerDeliveryInput {
  id?: string
  jobId: string
  jobRevision?: string | null
  runId: string | null
  idempotencyKey: string
  channelType: string
  channelId: string
  channelTarget: string
  replyToMessageId: string | null
  text: string
  format?: NonNullable<ChannelMessage['format']>
  commitJobMetadata?: Record<string, unknown> | null
}

export interface SchedulerDeliveryRecord {
  id: string
  jobId: string
  jobRevision: string | null
  runId: string | null
  idempotencyKey: string
  channelType: string
  channelId: string
  channelTarget: string
  replyToMessageId: string | null
  text: string
  format: NonNullable<ChannelMessage['format']>
  status: SchedulerDeliveryStatus
  attempt: number
  nextAttemptAt: number
  lastError: string | null
  createdAt: number
  updatedAt: number
  deliveredAt: number | null
}

export interface SchedulerDeliveryOutboxSummary {
  total: number
  pending: number
  delivering: number
  failed: number
  delivered: number
  revoked?: number
  nextAttemptAt: number | null
  nextRetryAt: number | null
}

export interface SchedulerDeliveryOutbox {
  enqueue(input: SchedulerDeliveryInput): SchedulerDeliveryRecord
  get(id: string): SchedulerDeliveryRecord | null
  getByIdempotencyKey(key: string): SchedulerDeliveryRecord | null
  list(filter?: { status?: SchedulerDeliveryStatus[] }): SchedulerDeliveryRecord[]
  listRecent(limit?: number): SchedulerDeliveryRecord[]
  summary(): SchedulerDeliveryOutboxSummary
  claimDue(now: number, limit: number): SchedulerDeliveryRecord[]
  markDelivered(id: string, deliveredAt?: number, attempt?: number): void
  markFailed(id: string, error: string, nextAttemptAt: number, attempt?: number): void
  drainDue(deliver: (record: SchedulerDeliveryRecord) => Promise<void>, limit?: number): Promise<number>
}

export interface SchedulerDeliveryChannelLookup {
  get(channelType: string): IChannel | undefined
}

export interface SchedulerDeliveryWorker {
  start(): void
  stop(): void
  drainOnce(): Promise<number>
}

interface DeliveryRow {
  id: string
  job_id: string
  job_revision: string | null
  run_id: string | null
  idempotency_key: string
  channel_type: string
  channel_id: string
  channel_target: string
  reply_to_message_id: string | null
  text: string
  format: NonNullable<ChannelMessage['format']>
  status: SchedulerDeliveryStatus
  attempt: number
  next_attempt_at: number
  last_error: string | null
  created_at: number
  updated_at: number
  delivered_at: number | null
}

interface DeliverySummaryRow {
  total: number
  pending: number
  delivering: number
  failed: number
  delivered: number
  revoked: number
  next_attempt_at: number | null
  next_retry_at: number | null
}

function ensureSchema(db: SqliteDatabase): void {
  db.prepare(
    `CREATE TABLE IF NOT EXISTS scheduler_delivery_outbox (
      id TEXT PRIMARY KEY,
      job_id TEXT NOT NULL,
      job_revision TEXT,
      run_id TEXT,
      idempotency_key TEXT NOT NULL UNIQUE,
      channel_type TEXT NOT NULL,
      channel_id TEXT NOT NULL,
      channel_target TEXT NOT NULL,
      reply_to_message_id TEXT,
      text TEXT NOT NULL,
      format TEXT NOT NULL DEFAULT 'markdown',
      status TEXT NOT NULL DEFAULT 'pending',
      attempt INTEGER NOT NULL DEFAULT 0,
      next_attempt_at INTEGER NOT NULL,
      last_error TEXT,
      created_at INTEGER NOT NULL,
      updated_at INTEGER NOT NULL,
      delivered_at INTEGER
    )`,
  ).run()
  const columns = db.prepare('PRAGMA table_info(scheduler_delivery_outbox)').all() as Array<{ name: string }>
  if (!columns.some(column => column.name === 'job_revision')) {
    db.exec('ALTER TABLE scheduler_delivery_outbox ADD COLUMN job_revision TEXT')
  }
  db.prepare(
    `CREATE INDEX IF NOT EXISTS idx_scheduler_delivery_due
     ON scheduler_delivery_outbox(status, next_attempt_at)`,
  ).run()
  db.prepare(
    `CREATE INDEX IF NOT EXISTS idx_scheduler_delivery_job
     ON scheduler_delivery_outbox(job_id, created_at DESC)`,
  ).run()
}

const toDeliveryRecord = (row: DeliveryRow): SchedulerDeliveryRecord => ({
  id: row.id,
  jobId: row.job_id,
  jobRevision: row.job_revision,
  runId: row.run_id,
  idempotencyKey: row.idempotency_key,
  channelType: row.channel_type,
  channelId: row.channel_id,
  channelTarget: row.channel_target,
  replyToMessageId: row.reply_to_message_id,
  text: row.text,
  format: row.format,
  status: row.status,
  attempt: row.attempt,
  nextAttemptAt: row.next_attempt_at,
  lastError: row.last_error,
  createdAt: row.created_at,
  updatedAt: row.updated_at,
  deliveredAt: row.delivered_at,
})

const SELECT_COLS = [
  'id',
  'job_id',
  'job_revision',
  'run_id',
  'idempotency_key',
  'channel_type',
  'channel_id',
  'channel_target',
  'reply_to_message_id',
  'text',
  'format',
  'status',
  'attempt',
  'next_attempt_at',
  'last_error',
  'created_at',
  'updated_at',
  'delivered_at',
].join(', ')

function stringifyMetadata(value: Record<string, unknown> | null | undefined): string | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  return JSON.stringify(value)
}

function nextBackoffMs(attempt: number): number {
  const exp = Math.max(0, attempt - 1)
  return Math.min(DEFAULT_MAX_BACKOFF_MS, DEFAULT_RETRY_BACKOFF_MS * (2 ** exp))
}

export function createSchedulerDeliveryOutbox(): SchedulerDeliveryOutbox {
  const db = openDomainDb({ name: 'scheduler' })
  ensureSchema(db)

  const getRow = (id: string): SchedulerDeliveryRecord | null => {
    const row = db.prepare(
      `SELECT ${SELECT_COLS} FROM scheduler_delivery_outbox WHERE id = ?`,
    ).get(id) as DeliveryRow | undefined
    return row ? toDeliveryRecord(row) : null
  }

  const getByKey = (key: string): SchedulerDeliveryRecord | null => {
    const row = db.prepare(
      `SELECT ${SELECT_COLS} FROM scheduler_delivery_outbox WHERE idempotency_key = ?`,
    ).get(key) as DeliveryRow | undefined
    return row ? toDeliveryRecord(row) : null
  }

  const canDeliver = (delivery: Pick<SchedulerDeliveryRecord, 'jobId' | 'jobRevision' | 'channelType' | 'channelTarget' | 'replyToMessageId'>): boolean =>
    !!db.prepare(`SELECT 1 FROM scheduler_jobs WHERE id = ? AND status != 'cancelled'
      AND delivery_revision IS ? AND channel_type = ? AND channel_target = ? AND reply_to_message_id IS ?`)
      .get(delivery.jobId, delivery.jobRevision, delivery.channelType, delivery.channelTarget, delivery.replyToMessageId)

  const revokeClaim = (delivery: SchedulerDeliveryRecord): void => {
    db.prepare(`UPDATE scheduler_delivery_outbox SET status = 'revoked', last_error = NULL, updated_at = ?
      WHERE id = ? AND status = 'delivering' AND attempt = ?`)
      .run(Date.now(), delivery.id, delivery.attempt)
  }

  return {
    enqueue(input) {
      const existing = getByKey(input.idempotencyKey)
      if (existing) return existing

      const now = Date.now()
      const id = input.id ?? randomUUID()
      const tx = db.transaction(() => {
        db.prepare(
          `INSERT INTO scheduler_delivery_outbox (
             id, job_id, job_revision, run_id, idempotency_key, channel_type, channel_id, channel_target,
             reply_to_message_id, text, format, status, attempt, next_attempt_at,
             last_error, created_at, updated_at, delivered_at
           )
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, NULL, ?, ?, NULL)`,
        ).run(
          id,
          input.jobId,
          input.jobRevision ?? null,
          input.runId,
          input.idempotencyKey,
          input.channelType,
          input.channelId,
          input.channelTarget,
          input.replyToMessageId,
          input.text,
          input.format ?? 'markdown',
          now,
          now,
          now,
        )
        if (input.commitJobMetadata !== undefined && canDeliver({ ...input, jobRevision: input.jobRevision ?? null })) {
          db.prepare(
            `UPDATE scheduler_jobs SET metadata_json = ?, updated_at = ? WHERE id = ?`,
          ).run(stringifyMetadata(input.commitJobMetadata), now, input.jobId)
        }
      })
      tx()
      const record = getRow(id)
      if (!record) throw new Error(`queued scheduler delivery disappeared: ${id}`)
      return record
    },
    get: getRow,
    getByIdempotencyKey: getByKey,
    list(filter) {
      const params: unknown[] = []
      const where = filter?.status?.length
        ? `WHERE status IN (${filter.status.map(() => '?').join(',')})`
        : ''
      if (filter?.status?.length) params.push(...filter.status)
      return (
        db.prepare(
          `SELECT ${SELECT_COLS} FROM scheduler_delivery_outbox ${where} ORDER BY created_at`,
        ).all(...params) as DeliveryRow[]
      ).map(toDeliveryRecord)
    },
    listRecent(limit) {
      const lim = Math.max(1, Math.min(limit ?? 50, 200))
      return (
        db.prepare(
          `SELECT ${SELECT_COLS} FROM scheduler_delivery_outbox
           ORDER BY created_at DESC LIMIT ?`,
        ).all(lim) as DeliveryRow[]
      ).map(toDeliveryRecord)
    },
    summary() {
      const row = db.prepare(
        `SELECT
          COUNT(*) AS total,
          COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending,
          COALESCE(SUM(CASE WHEN status = 'delivering' THEN 1 ELSE 0 END), 0) AS delivering,
          COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed,
          COALESCE(SUM(CASE WHEN status = 'delivered' THEN 1 ELSE 0 END), 0) AS delivered,
          COALESCE(SUM(CASE WHEN status = 'revoked' THEN 1 ELSE 0 END), 0) AS revoked,
          MIN(CASE WHEN status IN ('pending', 'failed') THEN next_attempt_at END) AS next_attempt_at,
          MIN(CASE WHEN status = 'failed' THEN next_attempt_at END) AS next_retry_at
        FROM scheduler_delivery_outbox`,
      ).get() as DeliverySummaryRow
      return {
        total: row.total,
        pending: row.pending,
        delivering: row.delivering,
        failed: row.failed,
        delivered: row.delivered,
        ...(row.revoked > 0 ? { revoked: row.revoked } : {}),
        nextAttemptAt: row.next_attempt_at,
        nextRetryAt: row.next_retry_at,
      }
    },
    claimDue(now, limit) {
      const lim = Math.max(1, Math.min(limit, 100))
      const staleCutoff = now - DEFAULT_CLAIM_STALE_MS
      const tx = db.transaction(() => {
        const rows = db.prepare(
          `SELECT ${SELECT_COLS} FROM scheduler_delivery_outbox
           WHERE (
             status IN ('pending', 'failed') AND next_attempt_at <= ?
           ) OR (
             status = 'delivering' AND updated_at <= ?
           )
           ORDER BY next_attempt_at, created_at
           LIMIT ?`,
        ).all(now, staleCutoff, lim) as DeliveryRow[]
        const update = db.prepare(
          `UPDATE scheduler_delivery_outbox
           SET status = 'delivering', attempt = attempt + 1, updated_at = ?
           WHERE id = ?`,
        )
        for (const row of rows) {
          update.run(now, row.id)
          row.status = 'delivering'
          row.attempt += 1
          row.updated_at = now
        }
        return rows.map(toDeliveryRecord)
      })
      return tx.immediate()
    },
    markDelivered(id, deliveredAt, attempt) {
      const now = deliveredAt ?? Date.now()
      db.prepare(
        `UPDATE scheduler_delivery_outbox
         SET status = 'delivered', delivered_at = ?, updated_at = ?, last_error = NULL
         WHERE id = ? AND (? IS NULL OR (status = 'delivering' AND attempt = ?))`,
      ).run(now, now, id, attempt ?? null, attempt ?? null)
    },
    markFailed(id, error, nextAttemptAt, attempt) {
      db.prepare(
        `UPDATE scheduler_delivery_outbox
         SET status = 'failed', last_error = ?, next_attempt_at = ?, updated_at = ?
         WHERE id = ? AND (? IS NULL OR (status = 'delivering' AND attempt = ?))`,
      ).run(error, nextAttemptAt, Date.now(), id, attempt ?? null, attempt ?? null)
    },
    async drainDue(deliver, limit = 20) {
      const claimed = this.claimDue(Date.now(), limit)
      let delivered = 0
      for (const record of claimed) {
        const current = getRow(record.id)
        if (current?.status !== 'delivering' || current.attempt !== record.attempt) continue
        if (!canDeliver(record)) {
          revokeClaim(record)
          continue
        }
        try {
          await deliver(record)
          this.markDelivered(record.id, undefined, record.attempt)
          delivered++
        } catch (err) {
          if (!canDeliver(record)) {
            revokeClaim(record)
            continue
          }
          const message = safeSchedulerDeliveryError(err)
          const nextAttemptAt = Date.now() + nextBackoffMs(record.attempt)
          this.markFailed(record.id, message, nextAttemptAt, record.attempt)
          log.warn('scheduled delivery retry failed', {
            deliveryId: record.id,
            jobId: record.jobId,
            attempt: record.attempt,
            nextAttemptAt,
            error: message,
          })
        }
      }
      return delivered
    },
  }
}

export function createSchedulerDeliveryWorker(
  outbox: SchedulerDeliveryOutbox,
  channels: SchedulerDeliveryChannelLookup,
  opts: { intervalMs?: number; batchSize?: number } = {},
): SchedulerDeliveryWorker {
  const intervalMs = opts.intervalMs ?? 30_000
  const batchSize = opts.batchSize ?? 20
  let timer: NodeJS.Timeout | null = null

  const deliver = async (record: SchedulerDeliveryRecord): Promise<void> => {
    const channel = channels.get(record.channelType)
    if (!channel) throw new Error(`channel ${record.channelType} unavailable`)
    await channel.sendMessage(
      { id: record.channelId, type: 'channel' },
      {
        text: record.text,
        format: record.format,
        ...(record.replyToMessageId ? { replyTo: record.replyToMessageId } : {}),
      },
    )
  }

  let activeDrain: Promise<number> | null = null
  const drainOnce = (): Promise<number> => {
    if (activeDrain) return activeDrain
    activeDrain = Promise.resolve().then(() => outbox.drainDue(deliver, batchSize))
      .finally(() => { activeDrain = null })
    return activeDrain
  }
  const tick = () => {
    void drainOnce().catch(error => {
      log.warn('scheduled delivery worker failed', { error: safeSchedulerDeliveryError(error) })
    })
  }

  return {
    start() {
      if (timer) return
      tick()
      timer = setInterval(tick, intervalMs)
      timer.unref?.()
    },
    stop() {
      if (timer) clearInterval(timer)
      timer = null
    },
    drainOnce,
  }
}
