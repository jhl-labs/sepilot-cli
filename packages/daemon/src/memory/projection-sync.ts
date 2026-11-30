import { createLogger } from '../logger.js'
import { memoryResetOwner, type OwnedFileReset } from './reset.js'
import { retractDerivedMemories } from './retractions.js'
import { boundMemorySourceCondition } from './search-filter.js'
import { createHash, randomUUID } from 'node:crypto'
import { dirname } from 'node:path'
import type { SqliteDatabase } from '../db/sqlite.js'
import { retractJournalTurns, withoutRetiredTurns } from './journal-lifecycle.js'
import { canonicalFileMemoryScopeKey, type ScopedFileMemoryRegistry } from './scoped-file-memory.js'
import { hasScopeTag } from './scope.js'
import type { JournalMemorySource } from '@sepilotd/core'
import { editMarkdownMemorySections, type FileMemorySection, type FileMemoryRevision } from './file-memory.js'

export const normalizeProjectionText = (text: string) => text.normalize('NFKC').trim().replace(/\s+/g, ' ')
export const projectionItems = (text: string) => text.split('\n')
  .filter((line) => /^\s*-\s+/.test(line)).map((line) => normalizeProjectionText(line.replace(/^\s*-\s+/, '')))

function fileChangeItems(before: string, after: string) {
  const previous = new Set(projectionItems(before))
  const next = new Set(projectionItems(after))
  const removed = new Set([...previous].filter(item => !next.has(item)))
  const added = [...next].filter(item => !previous.has(item))
  return { removed, replacement: removed.size === 1 && added.length === 1 ? added[0] : undefined }
}

function belongsToFile(key: string, tags: string[]): boolean {
  return key === 'global' ? !hasScopeTag(tags) : canonicalFileMemoryScopeKey(tags) === key
}

const log = createLogger('memory-projection')

class MemoryFileProjectionError extends AggregateError {
  constructor(errors: unknown[]) {
    const first = errors[0]
    super(errors, errors.length === 1 && first instanceof Error ? first.message : 'Memory file projection failed')
  }
}

interface ProjectionChange {
  sequence: number
  memory_id: string
  old_content: string
  old_tags: string
  new_content: string | null
  section_title: string | null
  expected_revision: string | null
}

type JournalRetirement = JournalMemorySource & { owner: string; date: string }

function replaceProjection(old: string, replacement: string | null) {
  const oldContent = normalizeProjectionText(old)
  return ({ content }: FileMemorySection): string | undefined => {
    if (!projectionItems(content).includes(oldContent)) return
    return content.split('\n').flatMap(line => {
      if (!/^\s*-\s+/.test(line) || normalizeProjectionText(line.replace(/^\s*-\s+/, '')) !== oldContent) return [line]
      return replacement ? [`${line.match(/^\s*/)?.[0] ?? ''}- ${replacement}`] : []
    }).join('\n').trim()
  }
}

function journalBucket(owner: string): string {
  return canonicalFileMemoryScopeKey(owner === 'global' ? [] : [owner])
}

interface FileResetRow {
  bucket: string
  owner: string
  reset_id: string
  files: string | null
  projection_through: number
}

export class MemoryProjectionSync {
  private flushing?: Promise<void>
  constructor(private readonly db: SqliteDatabase, private readonly registry: ScopedFileMemoryRegistry) {}

  fileResetState(bucket: string): { id: string; pending: boolean } | undefined {
    const row = this.db.prepare('SELECT reset_id, files IS NOT NULL AS pending FROM memory_file_resets WHERE bucket = ?')
      .get(bucket) as { reset_id: string; pending: number } | undefined
    return row ? { id: row.reset_id, pending: !!row.pending } : undefined
  }

  stageFileReset(owner: string, reset: OwnedFileReset): string {
    if (canonicalFileMemoryScopeKey(owner === 'global' ? [] : [owner]) !== reset.bucket) {
      throw new Error('File memory reset bucket does not match its owner')
    }
    const resetId = randomUUID()
    const result = this.db.prepare(`INSERT INTO memory_file_resets(bucket, owner, reset_id, files, projection_through)
      VALUES (?, ?, ?, ?, (SELECT COALESCE(MAX(sequence), 0) FROM memory_projection_changes))
      ON CONFLICT(bucket) DO UPDATE SET reset_id = excluded.reset_id, files = excluded.files, projection_through = excluded.projection_through
      WHERE owner = excluded.owner`).run(reset.bucket, owner, resetId, JSON.stringify(reset.files))
    if (!result.changes) throw new Error('File memory reset bucket is already bound to a different owner')
    return resetId
  }

  async completeFileReset(bucket: string, id: string): Promise<void> {
    const row = this.db.prepare('SELECT * FROM memory_file_resets WHERE bucket = ? AND reset_id = ? AND files IS NOT NULL')
      .get(bucket, id) as FileResetRow | undefined
    if (!row?.files) return
    const tags = row.owner === 'global' ? [] : [row.owner]
    if (canonicalFileMemoryScopeKey(tags) !== bucket) throw new Error('File memory reset bucket does not match its owner')
    const file = this.registry.list().find(entry => entry.key === bucket)?.fileMemory ?? this.registry.get(tags)
    await file.clearAll(false, {
      owner: row.owner,
      files: JSON.parse(row.files) as OwnedFileReset['files'],
      isCurrent: () => {
        const current = this.fileResetState(bucket)
        return current?.id === id && current.pending
      },
    })
    this.db.transaction(() => {
      if (!this.db.prepare('UPDATE memory_file_resets SET files = NULL WHERE bucket = ? AND reset_id = ?').run(bucket, id).changes) return
      const changes = this.db.prepare('SELECT sequence, old_tags FROM memory_projection_changes WHERE sequence <= ?')
        .all(row.projection_through) as Array<{ sequence: number; old_tags: string }>
      const remove = this.db.prepare('DELETE FROM memory_projection_changes WHERE sequence = ?')
      for (const change of changes) {
        const scope = JSON.parse(change.old_tags) as string[]
        if (memoryResetOwner(scope) === row.owner && belongsToFile(bucket, scope)) remove.run(change.sequence)
      }
    })()
  }

  async recoverFileResets(): Promise<void> {
    const rows = this.db.prepare('SELECT bucket, reset_id FROM memory_file_resets WHERE files IS NOT NULL')
      .all() as Array<Pick<FileResetRow, 'bucket' | 'reset_id'>>
    for (const row of rows) {
      try { await this.completeFileReset(row.bucket, row.reset_id) }
      catch (error) { log.warn('File memory reset still pending; suppressing recall for its bucket', { bucket: row.bucket, error: String(error) }) }
    }
  }

  flush(): Promise<void> {
    const next = (this.flushing ?? Promise.resolve()).catch(() => {}).then(() => this.drain())
    this.flushing = next
    void next.finally(() => { if (this.flushing === next) this.flushing = undefined }).catch(() => {})
    return next
  }

  async flushForRead(): Promise<void> {
    try { await this.flush() }
    catch (error) {
      if (!(error instanceof MemoryFileProjectionError)) throw error
      log.warn('Some memory file projections are still pending', { error: error.message })
    }
  }

  projectLongTermRead(bucket: string, content: string): string {
    const changes = this.db.prepare(`SELECT old_content, old_tags, new_content
      FROM memory_projection_changes WHERE section_title IS NULL ORDER BY sequence`).all() as Array<Pick<ProjectionChange, 'old_content' | 'old_tags' | 'new_content'>>
    for (const change of changes) {
      if (canonicalFileMemoryScopeKey(JSON.parse(change.old_tags) as string[]) !== bucket) continue
      content = editMarkdownMemorySections(content, undefined, replaceProjection(change.old_content, change.new_content))
    }
    for (const sources of this.pendingJournalRetirements(bucket)) {
      content = withoutRetiredTurns(content, sources, this.activeJournalSources(sources), true)
    }
    return content
  }

  journalProjectionPending(bucket: string): boolean {
    const pending = this.db.prepare('SELECT DISTINCT owner FROM memory_journal_sources WHERE projection_retirement = 1')
      .all() as Array<{ owner: string }>
    return pending.some(({ owner }) => journalBucket(owner) === bucket)
  }

  private async drain(): Promise<void> {
    retractDerivedMemories(this.db)
    this.db.prepare(`INSERT INTO memory_projection_changes(memory_id, old_content, old_tags, new_content)
      SELECT id, content, COALESCE(tags, '[]'), NULL FROM memories m
      WHERE COALESCE(json_extract(metadata, '$.memory.status'), 'active') != 'active'
        OR json_extract(metadata, '$.memory.validUntil') IS NOT NULL
        OR json_extract(metadata, '$.memory.validFrom') IS NOT NULL
        OR ${boundMemorySourceCondition('m', 'time-bound')}
        OR json_extract(metadata, '$.memory.subject') IS NOT NULL
        OR json_extract(metadata, '$.memory.reality') IS NOT NULL
        OR (EXISTS(SELECT 1 FROM json_each(tags) WHERE value = 'journal-promotion')
          AND EXISTS(SELECT 1 FROM json_each(tags) WHERE lower(value) IN ('archived', 'superseded')
            OR lower(value) LIKE 'archived-by:%' OR lower(value) LIKE 'superseded-by:%'))
      EXCEPT SELECT memory_id, old_content, old_tags, NULL
        FROM memory_projection_changes WHERE section_title IS NULL AND new_content IS NULL`).run()
    const errors: unknown[] = []
    const blocked = new Set<string>()
    let cursor = 0
    for (;;) {
      const change = this.db.prepare('SELECT * FROM memory_projection_changes WHERE sequence > ? ORDER BY sequence LIMIT 1')
        .get(cursor) as ProjectionChange | undefined
      if (!change) break
      cursor = change.sequence
      const tags = JSON.parse(change.old_tags) as string[]
      const bucket = canonicalFileMemoryScopeKey(tags)
      if (blocked.has(bucket)) continue
      const file = this.registry.get(tags)
      if (file.isResetPending()) continue
      try {
        if (change.section_title !== null) {
          const current = this.db.prepare(`SELECT 1 FROM memories WHERE id = ? AND memory_revision = ?
            AND json_extract(metadata, '$.memory.status') = 'active'`)
          const oldContent = normalizeProjectionText(change.old_content)
          await file.editMemorySections(change.section_title, ({ content }) =>
            projectionItems(content).includes(oldContent) ? undefined : [content, `- ${change.old_content}`].filter(Boolean).join('\n'),
          { reconcileSemantic: false, isCurrent: () => Boolean(current.get(change.memory_id, change.expected_revision)) })
        } else {
          await file.editMemorySections(undefined, replaceProjection(change.old_content, change.new_content), { reconcileSemantic: false })
        }
        this.db.prepare('DELETE FROM memory_projection_changes WHERE sequence = ?').run(change.sequence)
      } catch (error) {
        blocked.add(bucket)
        errors.push(error)
      }
    }
    await this.drainJournalRetirements(errors)
    if (errors.length) throw new MemoryFileProjectionError(errors)
  }

  private pendingJournalRetirements(bucket?: string): JournalRetirement[][] {
    const pending = this.db.prepare(`
      SELECT j.owner, j.date, j.session_id AS sessionId, j.user_event_id AS userEventId,
        j.assistant_event_id AS assistantEventId, j.completed_at AS completedAt
      FROM memory_journal_sources j WHERE j.projection_retirement = 1
      ORDER BY j.owner, j.date`).all() as JournalRetirement[]
    const batches = new Map<string, JournalRetirement[]>()
    for (const source of pending) {
      if (bucket !== undefined && journalBucket(source.owner) !== bucket) continue
      const key = JSON.stringify([source.owner, source.date])
      const distinct = batches.get(key) ?? []
      distinct.push(source)
      batches.set(key, distinct)
    }
    return [...batches.values()]
  }

  private activeJournalSources(sources: JournalRetirement[]): JournalMemorySource[] {
    const timestamps = [...new Set(sources.map(source => source.completedAt))]
    return this.db.prepare(`SELECT session_id AS sessionId, user_event_id AS userEventId,
      assistant_event_id AS assistantEventId, completed_at AS completedAt
      FROM memory_journal_sources j WHERE owner = ? AND projection_retirement = 0
        AND completed_at IN (SELECT value FROM json_each(?))
        AND NOT EXISTS (SELECT 1 FROM memory_retired_sessions r WHERE r.session_id = j.session_id)`)
      .all(sources[0]!.owner, JSON.stringify(timestamps)) as JournalMemorySource[]
  }

  private async drainJournalRetirements(errors: unknown[]): Promise<void> {
    for (const sources of this.pendingJournalRetirements()) {
      const { owner, date } = sources[0]!
      const file = owner === 'global' ? this.registry.global() : this.registry.get([owner])
      if (file.isResetPending()) continue
      try {
        await retractJournalTurns(dirname(file.getMemoryPath()), date, sources, this.activeJournalSources(sources))
        const mark = this.db.prepare(`UPDATE memory_journal_sources SET projection_retirement = 2
          WHERE owner = ? AND date = ? AND session_id = ? AND assistant_event_id = ?`)
        this.db.transaction(() => {
          for (const source of sources) mark.run(owner, date, source.sessionId, source.assistantEventId)
        })()
      } catch (error) { errors.push(error) }
    }
  }

  captureFileRevisions(key: string, before: string, after: string): FileMemoryRevision[] {
    const { removed } = fileChangeItems(before, after)
    if (!removed.size) return []
    const rows = this.db.prepare(`SELECT id, content, tags, memory_revision AS revision FROM memories
      WHERE document_id IS NULL AND source != 'document'`).all() as Array<FileMemoryRevision & { content: string; tags: string | null }>
    return rows.filter(row => removed.has(normalizeProjectionText(row.content))
      && belongsToFile(key, JSON.parse(row.tags ?? '[]') as string[])).map(({ id, revision }) => ({ id, revision }))
  }

  async reconcileFile(key: string, before: string, after: string, revisions?: readonly FileMemoryRevision[]): Promise<void> {
    const targets = revisions ?? this.captureFileRevisions(key, before, after)
    if (!targets.length) return
    const { removed, replacement } = fileChangeItems(before, after)
    const find = this.db.prepare(`SELECT content, source, tags FROM memories WHERE id = ? AND memory_revision = ?
      AND document_id IS NULL AND source != 'document'`)
    this.db.transaction(() => {
      const last = this.db.prepare('SELECT COALESCE(MAX(sequence), 0) AS sequence FROM memory_projection_changes').get() as { sequence: number }
      const removeEcho = this.db.prepare('DELETE FROM memory_projection_changes WHERE memory_id = ? AND sequence > ?')
      for (const { id, revision } of targets) {
        const row = find.get(id, revision) as { content: string; source: string; tags: string | null } | undefined
        if (!row || !removed.has(normalizeProjectionText(row.content))) continue
        const tags = JSON.parse(row.tags ?? '[]') as string[]
        if (!belongsToFile(key, tags)) continue
        const prior = { id, content: row.content, source: row.source, tags }
        this.db.prepare(`INSERT INTO memory_audit(id, memory_id, action, actor, reason, before_json, after_json, created_at)
          VALUES(?, ?, ?, 'file-memory', 'Long-term file correction or forgetting', ?, ?, ?)`)
          .run(randomUUID(), id, replacement ? 'updated' : 'deleted', JSON.stringify(prior), replacement ? JSON.stringify({ ...prior, content: replacement }) : null, new Date().toISOString())
        if (replacement) {
          this.db.prepare(`UPDATE memories SET content = ?, updated_at = datetime('now'),
            embedding = NULL, embedding_model = NULL, embedding_state = 'pending' WHERE id = ?`).run(replacement, id)
        } else this.db.prepare('DELETE FROM memories WHERE id = ?').run(id)
        removeEcho.run(id, last.sequence)
      }
    })()
  }
}

export function projectionFingerprint(content: string): string {
  return createHash('sha256').update(normalizeProjectionText(content)).digest('hex')
}
