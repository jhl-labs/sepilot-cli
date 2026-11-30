import { createLogger } from '../logger.js'
import { memoryResetOwner, type OwnedFileReset } from './reset.js'
import { MemoryEvidenceRetractedError, retractDerivedMemories, retireUnverifiedMemory } from './retractions.js'
import { MemoryProjectionSync } from './projection-sync.js'
import { inheritedMemoryEvidenceIds } from './turn-policy.js'
import { MemorySelectionError, validateMemorySelection } from './forget-selected.js'
import { dateKey } from './journal-checkpoint.js'
import { GRAPH_AUTO_RECALL_LIMITS, snapshotGraphRecall, snapshotDocumentMetadata, snapshotMemoryRecall } from './auto-retrieve.js'
import { canonicalFileMemoryScopeKey, type ScopedFileMemoryRegistryImpl } from './scoped-file-memory.js'
import { evidenceForWrite, memoryEvidenceSchema, memoryBackupBindingsSchema, isEvidenceActive, manualMemoryMergeEvidence, MemoryMergeProvenanceError, mergeDuplicateMemoryEvidence } from './evidence.js'
import { attachScopeTags, isMemoryArchived, isMemorySuperseded, isMemoryVisibleInScope, isMemoryWritableInScope, memoryMaintenanceScope } from './scope.js'
import { isAppIndexMemoryEntry } from './internal-app-index.js'
import { redactSensitive } from './sensitive.js'
import { buildMemorySearchFilter } from './search-filter.js'
import { mkdir } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { createHash, randomUUID } from 'node:crypto'
import { isDeepStrictEqual } from 'node:util'
import type {
  DocumentIngestInput,
  DocumentUpdateInput,
  DocumentWriteOptions,
  DocumentListOptions,
  DocumentReadOptions,
  DocumentSearchOptions,
  IDreamingMemoryStore,
  ISessionStore,
  SessionEvent,
  JournalMemorySection,
  JournalMemorySource,
  MemoryAccessHotEntry,
  MemoryAccessStats,
  MemoryDocument,
  MemoryDocumentChunk,
  MemoryEntry,
  ProcedureObservation,
  MemoryPinnedEntry,
  MemoryPinnedListOptions,
  MemoryRecentListOptions,
  MemoryRecallSnapshot,
  MergeMemoriesInput,
  MergeMemoriesResult,
  SemanticSearchOptions,
} from '@sepilotd/core'
import { openDatabase, type SqliteDatabase } from '../db/sqlite.js'
import { chunkDocumentForRag } from './document-chunker.js'
import { enrichDocumentChunk, MemoryDocumentChunkMutationError, MemoryDocumentRevisionConflictError, MemoryDocumentWriteScopeError, sourceDocumentId } from './document-citations.js'
import { runMigrations } from './migrations.js'
import { recoverSqliteDatabaseIfCorrupt } from './sqlite-recovery.js'
import { MEMORY_GRAPH_NODE_KINDS } from './types.js'
import {
  blobToFloat32Array,
  cosineDistance,
  createVectorBackend,
  type CustomApiMemoryConfig,
  type MeilisearchMemoryConfig,
  type QdrantMemoryConfig,
  type SearchEngineMemoryConfig,
  type MemoryVectorBackend,
  type VectorSearchMatch,
} from './vector-backend.js'
import type {
  ManualMemoryMergeDraft,
  ManualMemoryMergeInput,
  MemoryAddOptions,
  MemoryBackupEntry,
  MemoryBackupImportOptions,
  MemoryBackupImportResult,
  MemoryDeletionOptions,
  MemoryEditInput,
  MemoryAuditEntry,
  MemoryAuditListOptions,
  MemoryAuditRecordInput,
  MemoryAuditSnapshot,
  MemoryGraphEdge,
  MemoryGraphEvidenceEntry,
  MemoryGraphMaintenanceResult,
  MemoryGraphNode,
  MemoryGraphNeighbors,
  MemoryGraphNodeInput,
  MemoryGraphQualityReport,
  MemoryGraphQualitySignal,
  MemoryGraphRepairDecisionInput,
  MemoryGraphRepairDecisionResult,
  MemoryGraphRepairDecisionSkip,
  MemoryGraphRepairDecisionUpdate,
  MemoryGraphRepairAction,
  MemoryGraphRepairProposal,
  MemoryGraphRepairResult,
  MemoryGraphSearchResult,
  MemoryGraphStats,
  MemoryGraphWikiPage,
  MemoryGraphUpsertInput,
  MemoryLifecycleOptions,
  MemoryLifecycleStatus,
  MemoryMaintenanceOptions,
  MemoryMaintenanceResult,
  MemorySemanticStatus,
  MemoryScopeTransferInput,
  MemorySourceRevision,
  SemanticIndexRuntimeStatus,
  SemanticMemoryStore,
  MemoryVectorBackendKind,
} from './types.js'

export type {
  MemoryAuditEntry,
  MemoryAuditListOptions,
  MemoryAuditRecordInput,
  MemoryAuditSnapshot,
  MemoryGraphEdge,
  MemoryGraphEvidenceEntry,
  MemoryGraphMaintenanceResult,
  MemoryGraphNode,
  MemoryGraphNodeInput,
  MemoryGraphQualityReport,
  MemoryGraphQualitySignal,
  MemoryGraphSearchResult,
  MemoryGraphStats,
  MemoryGraphStore,
  MemoryGraphWikiPage,
  MemoryGraphUpsertInput,
  MemoryLifecycleOptions,
  MemoryLifecycleStatus,
  MemoryMaintenanceOptions,
  MemoryMaintenanceResult,
  MemorySemanticStatus,
  SemanticIndexRuntimeStatus,
  SemanticMemoryStore,
  MemoryVectorBackendKind,
} from './types.js'

export interface MemoryEmbedder {
  providerId: string
  embed(texts: string[], model?: string): Promise<number[][]>
}

function resolveEmbedMaxAttempts(): number {
  const raw = Number(process.env.SEPILOTD_EMBED_MAX_ATTEMPTS)
  return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : 5
}

function resolveEmbedRetryMinutes(): number {
  const raw = Number(process.env.SEPILOTD_EMBED_RETRY_MINUTES)
  return Number.isFinite(raw) && raw >= 0 ? raw : 5
}

interface SqliteSemanticIndexOptions {
  embedder?: MemoryEmbedder
  embeddingModel?: string
  configuredProviderId?: string
  vectorBackend?: 'auto' | MemoryVectorBackendKind
  qdrant?: QdrantMemoryConfig
  opensearch?: SearchEngineMemoryConfig
  elasticsearch?: SearchEngineMemoryConfig
  meilisearch?: MeilisearchMemoryConfig
  customApi?: CustomApiMemoryConfig
}

interface SemanticIndexStateRow {
  provider_id: string | null
  model: string | null
  dimensions: number | null
  status: MemorySemanticStatus
  last_error: string | null
}

interface MemoryRow {
  rowid: number
  id: string
  content: string
  revision: string
}

interface DocumentRow {
  id: string
  title: string
  path: string | null
  mime_type: string | null
  source_file_id: string | null
  tags: string | null
  chunk_count: number
  created_at: string
  updated_at: string
  recall_revision?: string
}

const DOCUMENT_METADATA_COLUMNS = 'id, title, path, mime_type, source_file_id, tags, chunk_count, created_at, updated_at, recall_revision'

interface DocumentChunkRow {
  id: string
  content: string
  tags: string | null
  document_id: string
  chunk_index: number
  chunk_count: number
  chunk_start: number
  chunk_end: number
  chunk_title: string | null
  document_title: string
  path: string | null
  mime_type: string | null
  source_file_id: string | null
}

interface MemoryEvidenceRow {
  metadata: string | null
  created_at: string
  updated_at: string
  memory_revision: string
}

interface MemorySnapshotRow {
  id: string
  content: string
  source: MemoryEntry['source']
  tags: string | null
}

interface MemoryAuditRow {
  id: string
  memory_id: string
  action: MemoryAuditEntry['action']
  actor: string
  reason: string | null
  before_json: string | null
  after_json: string | null
  created_at: string
}

interface MemoryLifecycleCountRow {
  total: number
  conversation: number
  document: number
  skill: number
  user: number
  staleConversation: number
  lowImportanceConversation: number
  pruneCandidate: number
}

interface MemoryGraphNodeRow {
  id: string
  label: string
  kind: string
  aliases: string | null
  tags: string | null
  evidence_memory_ids: string | null
  confidence: number
  created_at: string
  updated_at: string
  last_seen_at: string
}

interface MemoryGraphEdgeRow {
  id: string
  from_node_id: string
  to_node_id: string
  relation: string
  tags: string | null
  evidence_memory_ids: string | null
  confidence: number
  created_at: string
  updated_at: string
  last_seen_at: string
}

interface MemoryGraphEvidenceStats {
  evidenceIds: string[]
  activeIds: string[]
  inactiveIds: string[]
  missingIds: string[]
}

const RRF_K = 60
const MEMORY_MAINTENANCE_ID = '__memory_maintenance__'
type GraphReadSelection = NonNullable<NonNullable<MemoryRecallSnapshot['graph']>['selection']>
type IndexedMemorySearchOptions = SemanticSearchOptions & { linkedDocumentOnly?: boolean }

const GRAPH_LOW_CONFIDENCE_THRESHOLD = 0.45
const GRAPH_STALE_AFTER_DAYS = 180
const DOCUMENT_EMBEDDING_BATCH_SIZE = 32
const STORED_SCOPE_TAGS = `SELECT 1 FROM json_each(CASE WHEN json_valid(tags) THEN tags ELSE '[]' END) AS scope_tag
  WHERE typeof(scope_tag.key) = 'integer' AND scope_tag.type = 'text'`
const EXACT_SCOPE_MATCH = `EXISTS (${STORED_SCOPE_TAGS} AND lower(scope_tag.value) = @scope)`
const MAX_DOCUMENT_CHUNKS = 2_000

function keywordTerms(text: string): string[] {
  return [...new Set(text.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').match(/[\p{L}\p{N}]+/gu) ?? [])]
}

function firstNonEmpty<T>(...attempts: Array<() => T[]>): T[] {
  for (const attempt of attempts) {
    const rows = attempt()
    if (rows.length > 0) return rows
  }
  return []
}

const log = createLogger('semantic-index')

export class SqliteSemanticIndex implements SemanticMemoryStore {
  private static readonly vectorMutations = new Map<string, Promise<unknown>>()
  private projectionSync?: MemoryProjectionSync
  async configureFileMemory(registry: ScopedFileMemoryRegistryImpl): Promise<void> {
    this.projectionSync = new MemoryProjectionSync(this.db, registry)
    const sync = this.projectionSync
    registry.setFileResetGuard(bucket => sync.fileResetState(bucket))
    await sync.recoverFileResets()
    registry.setProjectionHooks({
      change: (key, before, after, revisions) => sync.reconcileFile(key, before, after, revisions),
      flush: () => sync.flush(),
      capture: (key, before, after) => sync.captureFileRevisions(key, before, after),
      projectLongTermRead: (key, content) => sync.projectLongTermRead(key, content),
      journalProjectionPending: key => sync.journalProjectionPending(key),
      beforePromptRead: () => sync.flushForRead(),
    })
    await registry.global().init(new Date(), false)
    await registry.recoverPendingScopedEdits()
    await sync.flushForRead()
  }

  readonly db: SqliteDatabase
  private closed = false
  private readonly embedder?: MemoryEmbedder
  private readonly embeddingModel?: string
  private readonly configuredProviderId?: string
  private readonly vectorBackend: MemoryVectorBackend
  private readonly vectorMutationKey: string
  private activeDimensions?: number
  private backfillPromise?: Promise<number>

  constructor(dbPath: string, options: SqliteSemanticIndexOptions = {}) {
    this.db = openDatabase(dbPath)
    this.vectorMutationKey = dbPath === ':memory:' ? randomUUID() : resolve(dbPath)
    this.db.pragma('journal_mode = WAL')
    this.embedder = options.embedder
    this.embeddingModel = options.embeddingModel
    this.configuredProviderId = options.configuredProviderId ?? options.embedder?.providerId
    this.vectorBackend = createVectorBackend({
      db: this.db,
      dbPath,
      requested: options.vectorBackend,
      qdrant: options.qdrant,
      opensearch: options.opensearch,
      elasticsearch: options.elasticsearch,
      meilisearch: options.meilisearch,
      customApi: options.customApi,
    })

    runMigrations(this.db)
  }

  static async create(
    dbPath: string,
    options: SqliteSemanticIndexOptions = {},
  ): Promise<SqliteSemanticIndex> {
    await mkdir(dirname(dbPath), { recursive: true })
    recoverSqliteDatabaseIfCorrupt(dbPath)
    const index = new SqliteSemanticIndex(dbPath, options)
    await index.bootstrap()
    return index
  }

  async reconcileInheritedMemoryEvidence(sessions: ISessionStore): Promise<{ memories: number; journalTurns: number }> {
    const managed = `FROM memory_session_sources link JOIN memories m ON m.id = link.memory_id
      WHERE m.source = 'conversation' AND m.document_id IS NULL
        AND json_extract(m.metadata, '$.memory.origin') = 'inferred'
        AND json_extract(m.metadata, '$.memory.status') != 'retracted'
        AND EXISTS (SELECT 1 FROM json_each(m.tags)
          WHERE value IN ('source:auto', 'journal-promotion', 'rag-promotion', 'learned-procedure'))`
    const linked = this.db.prepare(`SELECT link.session_id ${managed}
      UNION SELECT session_id FROM memory_journal_sources WHERE projection_retirement = 0`)
      .all() as Array<{ session_id: string }>
    const readHistory = (id: string): Promise<SessionEvent[]> => sessions.getEvents(id).catch(error => {
      log.warn('Cannot verify session history for inherited memory', { sessionId: id, error: String(error) })
      return []
    })

    const inheritedBySession = new Map<string, Set<string>>()
    for (const { session_id: id } of linked) {
      const session = await sessions.get(id)
      if (!session) continue
      const ancestors = new Set(session.tags.filter(tag => tag.startsWith('branch:')).map(tag => tag.slice('branch:'.length)))
      if (session.branchOrigin) ancestors.add(session.branchOrigin.sessionId)
      ancestors.delete(id)
      ancestors.delete('')
      if (!ancestors.size) continue
      const history = await readHistory(id)
      const parentId = [...ancestors].at(-1)
      const parentHistory = !session.branchOrigin && parentId && await sessions.get(parentId)
        ? await readHistory(parentId)
        : []
      const inherited = inheritedMemoryEvidenceIds(history, session, ancestors, parentHistory)
      if (inherited.size) inheritedBySession.set(id, inherited)
    }
    if (!inheritedBySession.size) return { memories: 0, journalTurns: 0 }

    const { rows, journalTurns } = this.db.transaction(() => {
      const candidates = this.db.prepare(`SELECT m.id, m.rowid, m.metadata ${managed} AND link.session_id = ?`)
      const journalCandidates = this.db.prepare(`SELECT DISTINCT user_event_id FROM memory_journal_sources
        WHERE session_id = ? AND projection_retirement = 0`)
      const retireJournal = this.db.prepare(`UPDATE memory_journal_sources SET projection_retirement = 1
        WHERE session_id = ? AND user_event_id = ? AND projection_retirement = 0`)
      const retired: number[] = []
      let journalTurns = 0
      for (const [id, inherited] of inheritedBySession) {
        for (const { user_event_id: user } of journalCandidates.all(id) as Array<{ user_event_id: string }>) {
          if (inherited.has(user)) journalTurns += retireJournal.run(id, user).changes
        }
        const prefix = `scope:session:${id}/event:`
        const memories = candidates.all(id) as Array<{ id: string; rowid: number; metadata: string }>
        for (const memory of memories) {
          const evidence = memoryEvidenceSchema.safeParse(JSON.parse(memory.metadata).memory)
          if (!evidence.success || !evidence.data.sourceIds.some(source =>
            inherited.has(source) || (source.startsWith(prefix) && inherited.has(source.slice(prefix.length))))) continue
          if (retireUnverifiedMemory(this.db, memory.id)) retired.push(memory.rowid)
        }
      }
      if (retired.length) retractDerivedMemories(this.db)
      return { rows: retired, journalTurns }
    }).immediate()
    if (rows.length || journalTurns) await this.finishPrunedMemories(rows, [], { tolerateProjectionFailure: true })
    return { memories: rows.length, journalTurns }
  }

  async getRetractedSourceIds(scopeTags: string[]): Promise<string[]> {
    const owner = memoryResetOwner(scopeTags)
    const rows = this.db.prepare('SELECT tags, source_ids FROM memory_retractions WHERE blocks_relearning = 1').all() as Array<{ tags: string; source_ids: string }>
    return [...new Set(rows.filter((row) => memoryResetOwner(JSON.parse(row.tags)) === owner)
      .flatMap((row) => JSON.parse(row.source_ids) as string[]))]
  }

  async add(
    entry: Omit<MemoryEntry, 'score'>,
    options: MemoryAddOptions = {},
  ): Promise<void> {
    const stored = { ...entry, id: entry.id || randomUUID() }
    this.db.transaction(() => this.writeEntry(stored, options)).immediate()
    await this.finishEntryWrite(stored)
  }

  async commitProcedureObservation(observation: ProcedureObservation): Promise<boolean> {
    const { id, sessionId, content, tags, resultIds, startedAt, observedAt, outcome } = observation
    const start = Date.parse(startedAt), observed = Date.parse(observedAt)
    if (!sessionId || !resultIds.length || !Number.isFinite(start) || !Number.isFinite(observed) || start > observed) return false
    const owner = memoryResetOwner(tags)
    let entry: MemoryEntry | null
    try {
      entry = this.db.transaction(() => {
        const resetAt = this.readMemoryResetAt(owner)
        if ((resetAt && start <= Date.parse(resetAt)) || this.isSessionSourceRetired(sessionId)) return null
        const previous = this.readStoredEntry(id)
        const evidence = previous?.evidence
        if (previous && (previous.source !== 'conversation' || previous.content !== content
          || !isMemoryWritableInScope(previous.tags, tags) || memoryResetOwner(previous.tags) !== owner
          || evidence?.kind !== 'procedural' || evidence.origin !== 'inferred' || evidence.status === 'retracted'
          || isMemoryArchived(previous.tags) || isMemorySuperseded(previous.tags))) return null

        const session = `scope:session:${sessionId}`
        const incoming = [`episode:${session}`, ...resultIds.map(result => `${session}/event:${result}`)]
        const existing = new Set(evidence?.sourceIds)
        if (outcome === 'success' && incoming.every(source => existing.has(source))) return null
        for (const source of incoming) existing.add(source)
        const episodeIds = [...existing].filter(source => source.startsWith('episode:scope:session:')).slice(-80)
        const resultSources = [...existing].filter(source => !source.startsWith('episode:scope:session:'))
        const merged: MemoryEntry = {
          id, content, source: 'conversation', tags: previous?.tags ?? tags,
          evidence: {
            ...evidence, kind: 'procedural', origin: 'inferred',
            observedAt: evidence && Date.parse(evidence.observedAt) > observed ? evidence.observedAt : observedAt,
            status: outcome === 'counterexample' ? 'retracted' : episodeIds.length >= 2 ? 'active' : 'candidate',
            sourceIds: [...episodeIds, ...resultSources.slice(-(100 - episodeIds.length))],
          },
        }
        this.writeEntry(merged)
        return merged
      }).immediate()
    } catch (error) {
      if (error instanceof MemoryEvidenceRetractedError) return false
      throw error
    }
    if (!entry) return false
    await this.finishEntryWrite(entry)
    return true
  }

  isSessionSourceRetired(sessionId: string): boolean {
    return Boolean(this.db.prepare('SELECT 1 FROM memory_retired_sessions WHERE session_id = ?').get(sessionId))
  }

  async recordJournalSource(owner: string, date: string, source: JournalMemorySource): Promise<void> {
    this.db.prepare(`INSERT OR IGNORE INTO memory_journal_sources
      (owner, date, session_id, user_event_id, assistant_event_id, completed_at)
      SELECT ?, ?, ?, ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM memory_retired_sessions WHERE session_id = ?)`)
      .run(owner, date, source.sessionId, source.userEventId, source.assistantEventId, source.completedAt, source.sessionId)
  }

  async listJournalSources(owner: string, date: string, limit: number): Promise<JournalMemorySource[]> {
    return this.db.prepare(`SELECT session_id AS sessionId, user_event_id AS userEventId, assistant_event_id AS assistantEventId,
      completed_at AS completedAt FROM memory_journal_sources j WHERE owner = ? AND date = ?
      AND j.projection_retirement = 0
      AND NOT EXISTS (SELECT 1 FROM memory_retired_sessions r WHERE r.session_id = j.session_id)
      ORDER BY completed_at DESC, assistant_event_id ASC LIMIT ?`).all(owner, date, limit) as JournalMemorySource[]
  }

  async commitJournalPromotion(entry: MemoryEntry, section: JournalMemorySection, options: { sessionId?: string } = {}): Promise<boolean> {
    if (!this.projectionSync) return false
    const committed = this.db.transaction(() => {
      if (this.readStoredEntry(entry.id)) return false
      this.writeEntry(entry, options)
      const stored = this.readStoredEntry(entry.id)!
      this.db.prepare(`INSERT INTO memory_projection_changes
        (memory_id, old_content, old_tags, new_content, section_title, expected_revision)
        VALUES (?, ?, ?, NULL, ?, ?)`).run(entry.id, stored.content, JSON.stringify(stored.tags), section, stored.revision)
      return true
    })()
    if (committed) await this.finishEntryWrite(entry)
    else await this.projectionSync.flush()
    return committed
  }

  async commitDocumentRecallPromotion(input: Parameters<NonNullable<IDreamingMemoryStore['commitDocumentRecallPromotion']>>[0]): Promise<boolean> {
    const { item, sessionId, eventId, observedAt, scopeTags, readScopeTags, previouslyPromoted } = input
    if (!item.documentId || !item.documentFingerprint) return false
    const entry = this.db.transaction(() => {
      if (this.isSessionSourceRetired(sessionId)) return null
      const row = this.currentRecallRows([item.id], { scopeTags: readScopeTags }).get(item.id)
      if (!row || row.document_id !== item.documentId || !row.document_title || !row.document_recall_revision) return null
      const previous = this.db.prepare('SELECT source_revision FROM memory_document_recall_commits WHERE session_id=? AND document_id=?')
        .get(sessionId, item.documentId) as { source_revision: string } | undefined
      if (previous ? previous.source_revision === row.document_recall_revision : previouslyPromoted) return null
      const chunk = this.attachStoredEvidence(this.mapDocumentChunkRow(row), row)
      if (isAppIndexMemoryEntry(chunk) || !isEvidenceActive(chunk)
        || snapshotMemoryRecall(chunk, '').fingerprint !== item.documentFingerprint) return null

      const snippet = item.snippet.trim().replace(/^\.\.\.|(?:\.\.\.|…)$/gu, '').trim()
      if (!snippet || item.snippet.length > 420 || !chunk.content.replace(/\s+/gu, ' ').includes(snippet)) return null
      const hash = (value: string) => createHash('sha256').update(value).digest('hex').slice(0, 24)
      const id = `rag-promotion:${hash(JSON.stringify([sessionId, item.documentId, item.documentFingerprint]))}`
      if (this.readStoredEntry(id)) return null
      const sourceScope = chunk.tags.filter(tag => tag.toLowerCase().startsWith('scope:'))
      const personalSource = sourceScope.length > 0 && !sourceScope.some(tag => tag.toLowerCase() === 'scope:public')
      if (personalSource && memoryResetOwner(sourceScope) !== memoryResetOwner(scopeTags)) return null
      const destination = personalSource ? sourceScope : scopeTags
      const path = chunk.documentPath ? ` (${chunk.documentPath})` : ''
      const stored: MemoryEntry = {
        id, source: 'conversation',
        content: redactSensitive(`Document recall anchor from "${chunk.documentTitle}"${path}: ${item.snippet}`).redacted,
        tags: attachScopeTags(['rag', 'rag-promotion', 'document-recall', `session:${sessionId.slice(0, 8)}`, `document:${hash(item.documentId).slice(0, 12)}`], destination),
        evidence: { kind: 'semantic', origin: 'inferred', status: 'active', observedAt, sourceIds: [eventId] },
      }
      this.writeEntry(stored, { sessionId })
      this.db.prepare('INSERT INTO memory_document_recall_sources(memory_id, document_id, chunk_id) VALUES (?, ?, ?)').run(id, item.documentId, item.id)
      this.db.prepare(`INSERT INTO memory_document_recall_commits(session_id, document_id, source_revision) VALUES (?, ?, ?)
        ON CONFLICT(session_id, document_id) DO UPDATE SET source_revision=excluded.source_revision`)
        .run(sessionId, item.documentId, row.document_recall_revision)
      return stored
    }).immediate()
    if (!entry) return false
    try {
      await this.finishEntryWrite(entry)
    } catch (error) {
      log.warn('Saved document recall follow-up failed', { memoryId: entry.id, error: String(error) })
    }
    return true
  }

  private writeEntry(entry: Omit<MemoryEntry, 'score'>, options: MemoryAddOptions = {}, restoreHistoricalSources = false): void {
    const { id } = entry
    const previous = this.readStoredEntry(id)
    if (previous?.documentId) throw new MemoryDocumentChunkMutationError(previous.documentId)
    const evidence = evidenceForWrite(entry, previous, options.sessionId)
    const boundSources = this.validateMemorySourceRevisions(entry, evidence, options.sourceRevisions ?? [], restoreHistoricalSources)
    const entryOwner = memoryResetOwner(entry.tags)
    this.assertCurrentMemoryEvidence(entryOwner, evidence)
    const sessions = this.entrySessionSources(entry, evidence, options.sessionId)
    if (sessions.some(session => this.isSessionSourceRetired(session))) throw new MemoryEvidenceRetractedError()
    if (!previous && evidence.origin !== 'user') {
      const retired = this.db.prepare(`SELECT memory_id, content, tags FROM memory_retractions
        WHERE memory_id = @id OR memory_id IN (SELECT value FROM json_each(@sources))
          OR (blocks_relearning = 1 AND (content = @content
            OR EXISTS (SELECT 1 FROM json_each(source_ids) oldSource WHERE oldSource.value IN (SELECT value FROM json_each(@sources)))))`)
        .all({ id, content: entry.content, sources: JSON.stringify(evidence.sourceIds.filter(source => !boundSources.has(source))) }) as Array<{ memory_id: string; content: string; tags: string }>
      if (retired.some((row) => memoryResetOwner(JSON.parse(row.tags)) === entryOwner)) {
        throw new MemoryEvidenceRetractedError()
      }
    }
    const tags = JSON.stringify(entry.tags ?? [])
    const initialEmbeddingState = this.isSemanticConfigured() ? 'pending' : 'disabled'

    this.db.prepare(`
      INSERT INTO memories (
        id,
        content,
        source,
        tags,
        session_id,
        document_id,
        chunk_index,
        chunk_count,
        chunk_start,
        chunk_end,
        chunk_title,
        metadata,
        updated_at,
        embedding_state,
        embedding_error
      )
      VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, ?, datetime('now'), ?, NULL)
      ON CONFLICT(id) DO UPDATE SET
        content = excluded.content,
        source = excluded.source,
        tags = excluded.tags,
        session_id = excluded.session_id,
        document_id = excluded.document_id,
        chunk_index = excluded.chunk_index,
        chunk_count = excluded.chunk_count,
        chunk_start = excluded.chunk_start,
        chunk_end = excluded.chunk_end,
        chunk_title = excluded.chunk_title,
        metadata = excluded.metadata,
        updated_at = excluded.updated_at,
        embedding_state = excluded.embedding_state,
        embedding_error = NULL,
        embedding = NULL, embedding_model = NULL, embedding_updated_at = NULL
    `).run(
      id,
      entry.content,
      entry.source,
      tags,
      options.sessionId ?? null,
      JSON.stringify({ memory: evidence }),
      initialEmbeddingState,
    )

    this.bindMemorySourceRevisions(id, boundSources)
    if (evidence.origin === 'user') {
      this.db.prepare('DELETE FROM memory_session_sources WHERE memory_id = ?').run(id)
    } else {
      const addSource = this.db.prepare('INSERT OR IGNORE INTO memory_session_sources VALUES (?, ?)')
      for (const session of sessions) addSource.run(id, session)
    }
    retractDerivedMemories(this.db)
  }

  private validateMemorySourceRevisions(
    entry: Pick<MemoryEntry, 'id' | 'tags'>, evidence: ReturnType<typeof evidenceForWrite>, requested: readonly MemorySourceRevision[],
    includeInactive = false,
  ): Map<string, string> {
    const verified = new Map<string, string>()
    if (!requested.length) return verified
    const scope = memoryMaintenanceScope(entry.tags)
    const citations = new Set(evidence.sourceIds)
    const currentSources = this.currentRecallRows(requested.map(source => source.id), { excludeSuperseded: true, includeInactive })
    for (const { id, revision } of requested) {
      const source = currentSources.get(id)
      if (evidence.origin === 'user' || id === entry.id || !citations.has(id) || verified.has(id)
        || !source?.memory_revision || source.memory_revision !== revision || memoryMaintenanceScope(this.parseTags(source.tags)) !== scope) {
        throw new MemoryEvidenceRetractedError('A cited memory is no longer current or cannot support this entry. Read current in-scope evidence and derive the memory again.')
      }
      verified.set(id, revision)
    }
    return verified
  }

  private bindMemorySourceRevisions(memoryId: string, revisions: Map<string, string>): void {
    if (!revisions.size) return
    const bind = this.db.prepare(`INSERT INTO memory_source_revisions(memory_id, source_id, source_revision) VALUES (?, ?, ?)
      ON CONFLICT(memory_id, source_id) DO UPDATE SET source_revision=excluded.source_revision, invalidated=0`)
    for (const [source, revision] of revisions) bind.run(memoryId, source, revision)
  }

  private entrySessionSources(entry: MemoryEntry, evidence: ReturnType<typeof evidenceForWrite>, sessionId?: string): string[] {
    if (evidence.origin === 'user') return []
    const stored = this.db.prepare('SELECT session_id FROM memory_session_sources WHERE memory_id = ?')
      .all(entry.id) as Array<{ session_id: string }>
    const sessions = new Set(stored.map(row => row.session_id))
    if (sessionId) sessions.add(sessionId)
    if (entry.source === 'conversation' && !sessionId && entry.tags.includes('source:auto')) {
      for (const tag of entry.tags) {
        if (tag.startsWith('scope:session:')) sessions.add(tag.slice('scope:session:'.length))
      }
    }
    if (entry.source === 'conversation' && !sessionId && entry.tags.includes('journal-promotion')) {
      const journal = this.db.prepare(`SELECT DISTINCT session_id FROM memory_journal_sources WHERE owner = ? AND projection_retirement = 0
        AND user_event_id IN (SELECT value FROM json_each(?))`)
        .all(memoryResetOwner(entry.tags), JSON.stringify(evidence.sourceIds)) as Array<{ session_id: string }>
      for (const reference of journal) sessions.add(reference.session_id)
    }
    if (entry.source === 'conversation' && evidence.kind === 'procedural' && entry.tags.includes('learned-procedure')) {
      for (const source of evidence.sourceIds) {
        if (source.startsWith('episode:scope:session:')) sessions.add(source.slice('episode:scope:session:'.length))
      }
    }
    sessions.delete('')
    return [...sessions]
  }

  private assertCurrentMemoryEvidence(owner: string, evidence: ReturnType<typeof evidenceForWrite>): void {
    if (evidence.origin === 'user') return
    const resetAt = this.readMemoryResetAt(owner)
    if (resetAt && Date.parse(evidence.observedAt) <= Date.parse(resetAt)) {
      throw new Error('Automatic memory predates the owner memory reset')
    }
  }

  async commitMemoryEdit({ expected, replacement, actor, reason, userConfirmedEvidence }: MemoryEditInput): Promise<MemoryEntry | null> {
    if (!expected.revision) return null
    const next = { ...replacement, id: expected.id }
    const evidence = evidenceForWrite(next, expected)
    const owner = memoryResetOwner(next.tags)
    const adoptsIndependentEvidence = userConfirmedEvidence === true && evidence.origin === 'user'
      && evidence.status === 'active' && evidence.sourceIds.length === 0 && !owner.startsWith('scope:session:')
    const outcome = this.db.transaction(() => {
      const source = this.readStoredEntry(next.id)
      if (source?.documentId) throw new MemoryDocumentChunkMutationError(source.documentId)
      const changed = this.db.prepare(`UPDATE memories SET content = @content, source = @source, tags = @tags,
        session_id = CASE WHEN @adopt THEN NULL ELSE session_id END,
        metadata = json_set(CASE WHEN json_valid(metadata) THEN metadata ELSE '{}' END, '$.memory', json(@evidence)),
        updated_at = datetime('now'),
        embedding_state = @embeddingState, embedding = NULL, embedding_model = NULL,
        embedding_error = NULL, embedding_updated_at = NULL
        WHERE id = @id AND memory_revision = @revision`).run({
        id: next.id, revision: expected.revision, content: next.content, source: next.source,
        adopt: Number(adoptsIndependentEvidence),
        tags: JSON.stringify(next.tags), evidence: JSON.stringify(evidence),
        embeddingState: this.isSemanticConfigured() ? 'pending' : 'disabled',
      })
      if (!changed.changes) return null
      this.assertCurrentMemoryEvidence(owner, evidence)
      if (adoptsIndependentEvidence) this.db.prepare('DELETE FROM memory_session_sources WHERE memory_id = ?').run(next.id)
      retractDerivedMemories(this.db)
      const after = this.readStoredEntry(next.id)!
      const audit = this.recordAuditSync({ memoryId: next.id, action: 'updated', actor, reason, before: expected, after }, false)
      return { after, audit }
    }).immediate()
    if (!outcome) return null
    const finish = this.finishEntryWrite(next)
    this.publishMemoryAudit(outcome.audit)
    await finish.catch(error => this.persistDerivedStatus(this.toErrorMessage(error)))
    return outcome.after
  }

  private async finishEntryWrite({ id, content }: Pick<MemoryEntry, 'id' | 'content'>): Promise<void> {
    const row = this.db.prepare(`SELECT rowid, id, content, embedding_revision AS revision
      FROM memories WHERE id = ? AND content = ?`).get(id, content) as MemoryRow | undefined
    await this.projectionSync?.flush()

    if (!this.canWriteSemanticVectors()) {
      this.persistDerivedStatus()
      return
    }

    if (!row || !this.embeddingSnapshotIsCurrent(row)) return

    try {
      const embeddings = await this.embedTexts([content])
      const embedding = embeddings[0]
      this.validateEmbedding(embedding)
      if (await this.publishEmbeddingBatch([row], [embedding], embedding.length)) this.persistDerivedStatus(null)
    } catch (error) {
      const message = this.toErrorMessage(error)
      if (this.markRowsFailed([row], message)) this.persistDerivedStatus(message)
    }
  }

  async get(id: string): Promise<MemoryEntry | null> {
    return this.readStoredEntry(id)
  }

  private readStoredEntry(id: string): (MemoryEntry & { documentId?: string }) | null {
    const row = this.db.prepare(`
      SELECT id, content, source, tags, metadata, created_at, updated_at, memory_revision, document_id
      FROM memories
      WHERE id = ?
    `).get(id) as (MemoryEvidenceRow & {
      id: string
      content: string
      source: MemoryEntry['source']
      tags: string | null
      document_id: string | null
    }) | undefined

    if (!row) {
      return null
    }

    return this.attachStoredEvidence({
      id: row.id,
      content: row.content,
      source: row.source,
      tags: this.parseTags(row.tags),
      ...(row.document_id ? { documentId: row.document_id } : {}),
    }, row)
  }

  areCurrentMemorySnapshots(expected: readonly MemoryEntry[]): boolean {
    const current = this.retainCurrentSearchMatches([...expected])
    return current.length === expected.length && current.every((entry, i) => (
      entry.revision === expected[i]?.revision && entry.createdAt === expected[i]?.createdAt && entry.updatedAt === expected[i]?.updatedAt
      && isDeepStrictEqual(entry.evidence, expected[i]?.evidence)
    ))
  }

  publishIfMemorySnapshotsCurrent(expected: readonly MemoryEntry[], publish: () => void): boolean {
    this.db.exec('BEGIN IMMEDIATE')
    try {
      if (!this.areCurrentMemorySnapshots(expected)) return false
      publish()
      return true
    } finally {
      this.db.exec('ROLLBACK')
    }
  }

  async applyMaintenance({ expected, tagUpdates, summary }: Parameters<IDreamingMemoryStore['applyMaintenance']>[0]): Promise<string[]> {
    const ids = new Set(expected.map((entry) => entry.id))
    const scope = memoryMaintenanceScope(expected[0]?.tags)
    if (expected.some(entry => memoryMaintenanceScope(entry.tags) !== scope)
      || tagUpdates.some(update => !ids.has(update.id) || memoryMaintenanceScope(update.tags) !== scope)
      || (summary && memoryMaintenanceScope(summary.tags) !== scope)) return []
    const changed = this.db.transaction(() => {
      if (!this.areCurrentMemorySnapshots(expected)) return []
      const updateTags = this.db.prepare(`UPDATE memories SET tags = @tags, updated_at = datetime('now')
        WHERE id = @id AND (@skipPinned = 0 OR COALESCE(pinned, 0) = 0)`)
      const updated = tagUpdates.filter(update => updateTags.run({
        id: update.id, tags: JSON.stringify(update.tags), skipPinned: Number(update.skipPinned === true),
      }).changes > 0).map(update => update.id)
      if (summary && updated.length) {
        const sourceRevisions = expected.flatMap(({ id }) => {
          if (!summary.evidence?.sourceIds.includes(id)) return []
          const revision = this.readStoredEntry(id)?.revision
          return revision ? [{ id, revision }] : []
        })
        this.writeEntry(summary, { sourceRevisions })
      } else if (updated.length) retractDerivedMemories(this.db)
      return updated
    }).immediate()
    if (summary && changed.length) await this.finishEntryWrite(summary)
    else if (changed.length) await this.projectionSync?.flush()
    return changed
  }

  private withEvidence<T extends MemoryEntry>(entries: T[]): T[] {
    if (!entries.length) return entries
    const rows = this.db.prepare(`SELECT id, metadata, created_at, updated_at, memory_revision FROM memories
      WHERE id IN (SELECT value FROM json_each(?))`).all(JSON.stringify(entries.map((entry) => entry.id))) as Array<MemoryEvidenceRow & { id: string }>
    const byId = new Map(rows.map((row) => [row.id, row]))
    return entries.map((entry) => {
      const row = byId.get(entry.id)
      return row ? this.attachStoredEvidence(entry, row) : entry
    })
  }

  private attachStoredEvidence<T extends MemoryEntry>(entry: T, row: MemoryEvidenceRow): T {
    const { evidence: _previousEvidence, ...snapshot } = entry
    let evidence: MemoryEntry['evidence']
    try {
      const parsed = memoryEvidenceSchema.safeParse(JSON.parse(row.metadata ?? '{}').memory)
      if (parsed.success) evidence = parsed.data
    } catch {}
    return { ...snapshot, ...(evidence ? { evidence } : {}), createdAt: row.created_at, updatedAt: row.updated_at, revision: row.memory_revision } as T
  }

  retainCurrentSearchMatches<T extends MemoryEntry>(entries: T[], options?: IndexedMemorySearchOptions): T[] {
    if (!entries.length) return []
    const current = this.currentRecallRows(entries.map(entry => entry.id), options)
    return entries.flatMap(entry => {
      const row = current.get(entry.id)
      if (!row || !this.matchesSearchCandidate(entry, row, row.source)) return []
      if (entry.revision !== undefined && entry.revision !== row.memory_revision) return []
      if ('documentId' in entry && entry.documentId !== row.document_id) return []
      if ('documentTitle' in entry && !this.matchesDocumentProjection(entry, row)) return []
      return [this.attachStoredEvidence(entry, row)]
    })
  }

  retainCurrentRecall(snapshots: readonly MemoryRecallSnapshot[], options: SemanticSearchOptions): MemoryRecallSnapshot[] {
    if (!snapshots.length) return []
    const at = options.asOf ? Date.parse(options.asOf) : Date.now()
    const rowIds = snapshots.filter(snapshot => !snapshot.graph && !snapshot.documentMetadata).map(snapshot => snapshot.id)
    const current = rowIds.length ? this.currentRecallRows(rowIds, options) : undefined
    const pinIds = options.includeInactive ? snapshots.filter(snapshot => snapshot.pinned).map(snapshot => snapshot.id) : []
    const currentPins = pinIds.length ? this.currentRecallRows(pinIds, { ...options, includeInactive: false }) : current
    const documentIds = snapshots.filter(snapshot => snapshot.documentMetadata).map(snapshot => snapshot.id)
    const documents = documentIds.length ? new Map((this.db.prepare(`
      SELECT ${DOCUMENT_METADATA_COLUMNS} FROM memory_documents WHERE id IN (SELECT value FROM json_each(?))
    `).all(JSON.stringify(documentIds)) as DocumentRow[]).map(row => [row.id, this.mapDocumentRow(row, true)])) : undefined
    return snapshots.filter(snapshot => {
      if (snapshot.documentMetadata) {
        const document = documents?.get(snapshot.id)
        return !!document && !isAppIndexMemoryEntry({ ...document, source: 'document' })
          && (options.scopeTags === undefined || isMemoryVisibleInScope(document.tags, options.scopeTags))
          && snapshotDocumentMetadata(document)?.fingerprint === snapshot.fingerprint
      }
      if (snapshot.graph) {
        if (options.scopeTags?.length) return false
        const selection = snapshot.graph.selection
        if (selection) return this.db.transaction(() => this.matchesGraphRead(snapshot, selection))()
        const page = this.db.transaction(() => this.readGraphWikiPage('', snapshot.id, GRAPH_AUTO_RECALL_LIMITS, snapshot.graph))()
        return snapshotGraphRecall(page, '')?.fingerprint === snapshot.fingerprint
      }
      const row = current?.get(snapshot.id)
      if (!row || (snapshot.document && !row.document_title)) return false
      const entry = this.attachStoredEvidence<MemoryEntry>(snapshot.document ? this.mapDocumentChunkRow(row) : {
        id: row.id, content: row.content, source: row.source, tags: this.parseTags(row.tags),
      }, row)
      return (!snapshot.pinned || (currentPins?.has(snapshot.id)
        && row.pinned === 1 && !isMemoryArchived(entry.tags) && !isMemorySuperseded(entry.tags)))
        && ((options.includeInactive && !snapshot.pinned) || isEvidenceActive(entry, at))
        && snapshotMemoryRecall(entry, '').fingerprint === snapshot.fingerprint
    })
  }

  private currentRecallRows(ids: string[], options?: IndexedMemorySearchOptions) {
    const filter = this.buildSearchFilter('m', options)
    const rows = this.db.prepare(`SELECT m.id, m.content, m.source, m.tags, m.document_id, m.metadata, m.created_at, m.updated_at, m.memory_revision,
        m.chunk_index, m.chunk_count, m.chunk_start, m.chunk_end, m.chunk_title, m.pinned,
        d.title AS document_title, d.path, d.mime_type, d.source_file_id, d.recall_revision AS document_recall_revision
      FROM memories m LEFT JOIN memory_documents d ON d.id = m.document_id
      WHERE m.id IN (SELECT value FROM json_each(@ids)) ${filter.clause}`)
      .all({ ids: JSON.stringify(ids), ...filter.params }) as Array<DocumentChunkRow & MemoryEvidenceRow & { source: MemoryEntry['source']; pinned: number; document_recall_revision: string | null }>
    return new Map(rows.map(row => [row.id, row]))
  }

  private matchesSearchCandidate(entry: MemoryEntry, row: Pick<DocumentChunkRow, 'content' | 'tags'>, source: MemoryEntry['source']): boolean {
    const tags = this.parseTags(row.tags)
    return entry.content === row.content && entry.source === source
      && entry.tags.length === tags.length && entry.tags.every((tag, index) => tag === tags[index])
  }

  private matchesDocumentProjection(chunk: object, row: DocumentChunkRow): boolean {
    const currentCitation = {
      documentId: row.document_id, documentTitle: row.document_title, documentPath: row.path ?? undefined,
      mimeType: row.mime_type ?? undefined, sourceFileId: row.source_file_id ?? undefined,
      chunkTitle: row.chunk_title ?? undefined, chunkIndex: row.chunk_index, chunkCount: row.chunk_count,
      startOffset: row.chunk_start, endOffset: row.chunk_end,
    }
    return Object.entries(currentCitation).every(([key, value]) => Reflect.get(chunk, key) === value)
  }

  private assertDocumentWrite(current: MemoryDocument | null, options?: DocumentWriteOptions): void {
    if (current && options?.scopeTags?.length && !isMemoryWritableInScope(current.tags, options.scopeTags)) {
      throw new MemoryDocumentWriteScopeError()
    }
    if (options?.expectedRevision !== undefined && current?.revision !== options.expectedRevision) {
      throw new MemoryDocumentRevisionConflictError()
    }
  }

  async ingestDocument(input: DocumentIngestInput, options?: DocumentWriteOptions): Promise<MemoryDocument> {
    const title = input.title.trim()
    const content = input.content.trim()
    if (!title) throw new Error('Document title is required')
    if (!content) throw new Error('Document content is required')

    const tags = JSON.stringify(input.tags ?? [])
    const contentHash = createHash('sha256')
      .update(`${title}\n${tags}\n${content}`)
      .digest('hex')
    let id = input.id?.trim()
    if (!id) {
      const existing = this.db.prepare(
        'SELECT id FROM memory_documents WHERE content_hash = ? LIMIT 1',
      ).get(contentHash) as { id: string } | undefined
      id = existing?.id ?? randomUUID()
    }
    const chunks = chunkDocumentForRag({
      title,
      content,
      mimeType: input.mimeType,
    })
    if (chunks.length > MAX_DOCUMENT_CHUNKS) {
      throw new Error(
        `Document produces too many chunks: ${chunks.length} (max ${MAX_DOCUMENT_CHUNKS})`,
      )
    }
    const initialEmbeddingState = this.isSemanticConfigured() ? 'pending' : 'disabled'

    const replaceDocument = this.db.transaction(() => {
      if (options?.scopeTags?.length || options?.expectedRevision !== undefined) {
        this.assertDocumentWrite(this.readDocument(id, true), options)
      }
      const sameSource = this.db.prepare(`SELECT 1 FROM memory_documents
        WHERE id=? AND content=? AND title=? AND tags=? AND path IS ? AND mime_type IS ? AND source_file_id IS ? AND chunk_count=?`)
        .get(id, content, title, tags, input.path ?? null, input.mimeType ?? null, input.sourceFileId ?? null, chunks.length)
      if (sameSource) {
        const rows = this.db.prepare(`SELECT rowid, id, content, embedding_revision AS revision, tags, chunk_start, chunk_end, chunk_title
          FROM memories WHERE document_id = ? ORDER BY chunk_index`)
          .all(id) as Array<MemoryRow & Pick<DocumentChunkRow, 'chunk_start' | 'chunk_end' | 'chunk_title' | 'tags'>>
        if (rows.length === chunks.length && chunks.every((chunk, index) => {
          const row = rows[index]!
          return row.id === `${id}::chunk::${chunk.chunkIndex}` && row.content === chunk.content && row.tags === tags
            && row.chunk_start === chunk.startOffset && row.chunk_end === chunk.endOffset && row.chunk_title === (chunk.chunkTitle ?? null)
        })) return { replacedRowids: [], rows, document: this.readDocument(id, true)! }
      }
      const existingRows = this.db.prepare('SELECT rowid FROM memories WHERE document_id = ?').all(id) as Array<{ rowid: number }>

      this.db.prepare(`
        INSERT INTO memory_documents (
          id,
          title,
          path,
          mime_type,
          source_file_id,
          tags,
          chunk_count,
          content,
          content_hash,
          recall_revision,
          updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, lower(hex(randomblob(16))), datetime('now'))
        ON CONFLICT(id) DO UPDATE SET
          title = excluded.title,
          path = excluded.path,
          mime_type = excluded.mime_type,
          source_file_id = excluded.source_file_id,
          tags = excluded.tags,
          chunk_count = excluded.chunk_count,
          content = excluded.content,
          content_hash = excluded.content_hash,
          recall_revision = excluded.recall_revision,
          updated_at = excluded.updated_at
      `).run(
        id,
        title,
        input.path ?? null,
        input.mimeType ?? null,
        input.sourceFileId ?? null,
        tags,
        chunks.length,
        content,
        contentHash,
      )

      this.db.prepare('DELETE FROM memories WHERE document_id = ?').run(id)
      if (existingRows.length) retractDerivedMemories(this.db)

      const insertChunk = this.db.prepare(`
        INSERT INTO memories (
          id,
          content,
          source,
          tags,
          document_id,
          chunk_index,
          chunk_count,
          chunk_start,
          chunk_end,
          chunk_title,
          metadata,
          updated_at,
          embedding_state,
          embedding_error
        )
        VALUES (?, ?, 'document', ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), ?, NULL)
      `)

      for (const chunk of chunks) {
        insertChunk.run(
          `${id}::chunk::${chunk.chunkIndex}`,
          chunk.content,
          tags,
          id,
          chunk.chunkIndex,
          chunk.chunkCount,
          chunk.startOffset,
          chunk.endOffset,
          chunk.chunkTitle ?? null,
          JSON.stringify({
            documentId: id,
            title,
            path: input.path,
            mimeType: input.mimeType,
            sourceFileId: input.sourceFileId,
            chunkIndex: chunk.chunkIndex,
            chunkCount: chunk.chunkCount,
            startOffset: chunk.startOffset,
            endOffset: chunk.endOffset,
            chunkTitle: chunk.chunkTitle,
          }),
          initialEmbeddingState,
        )
      }

      const rows = this.db.prepare(`SELECT rowid, id, content, embedding_revision AS revision
        FROM memories WHERE document_id = ? ORDER BY chunk_index ASC`).all(id) as MemoryRow[]
      return { replacedRowids: existingRows.map(row => row.rowid), rows, document: this.readDocument(id, true)! }
    })

    const { replacedRowids, rows, document } = replaceDocument.immediate()
    const projection = this.projectionSync && this.db.prepare('SELECT 1 FROM memory_projection_changes LIMIT 1').get()
      ? this.projectionSync.flush() : undefined
    await Promise.all([this.deleteVectorRows(replacedRowids), projection])

    if (chunks.length === 0 || !this.canWriteSemanticVectors()) {
      this.persistDerivedStatus()
      return document
    }

    const lastEmbeddingError = await this.embedDocumentRowsInBatches(
      rows,
      DOCUMENT_EMBEDDING_BATCH_SIZE,
    )
    if (rows.some(row => this.embeddingSnapshotIsCurrent(row))) this.persistDerivedStatus(lastEmbeddingError)

    return document
  }

  async getDocument(id: string, options?: DocumentReadOptions): Promise<MemoryDocument | null> {
    return this.readDocument(id, options?.includeRevision)
  }

  getDocumentPreview(id: string, limit: number, scopeTags: string[]): ReturnType<SemanticMemoryStore['getDocumentPreview']> {
    return this.db.transaction(() => {
      const document = this.readDocument(id, true)
      if (!document || isAppIndexMemoryEntry({ ...document, source: 'document' })
        || !isMemoryVisibleInScope(document.tags, scopeTags)) return null

      return { document, chunks: this.readDocumentChunks(id, limit, scopeTags, true) }
    })()
  }

  private readDocument(id: string, includeRevision = false): MemoryDocument | null {
    const row = this.db.prepare(`
      SELECT ${DOCUMENT_METADATA_COLUMNS}
      FROM memory_documents
      WHERE id = ?
    `).get(id) as DocumentRow | undefined

    if (!row) return null
    return this.mapDocumentRow(row, includeRevision)
  }

  async listDocuments(options?: DocumentListOptions): Promise<MemoryDocument[]> {
    const limit = Math.max(1, options?.limit ?? 50)
    const query = options?.query?.trim()

    if (!query) {
      const rows = this.db.prepare(`
        SELECT ${DOCUMENT_METADATA_COLUMNS}
        FROM memory_documents
        ORDER BY updated_at DESC, created_at DESC
        LIMIT ?
      `).all(limit) as DocumentRow[]
      return rows.map((row) => this.mapDocumentRow(row, options?.includeRevision))
    }

    const pattern = `%${query.replaceAll('\\', '\\\\').replaceAll('%', '\\%').replaceAll('_', '\\_')}%`
    const rows = this.db.prepare(`
      SELECT ${DOCUMENT_METADATA_COLUMNS}
      FROM memory_documents
      WHERE title LIKE @pattern ESCAPE '\\'
         OR COALESCE(path, '') LIKE @pattern ESCAPE '\\'
         OR COALESCE(tags, '') LIKE @pattern ESCAPE '\\'
      ORDER BY updated_at DESC, created_at DESC
      LIMIT @limit
    `).all({ pattern, limit }) as DocumentRow[]
    return rows.map((row) => this.mapDocumentRow(row, options?.includeRevision))
  }

  async searchDocuments(
    query: string,
    options?: DocumentSearchOptions,
  ): Promise<MemoryDocumentChunk[]> {
    const searchOptions: IndexedMemorySearchOptions = {
      ...options,
      sources: ['document'],
      linkedDocumentOnly: true,
    }
    const results = await this.search(query, searchOptions)
    if (results.length === 0) return []

    const current = this.currentRecallRows(results.map(result => result.id), searchOptions)
    return results.flatMap(result => {
      const row = current.get(result.id)
      if (!row?.document_title || result.revision !== row.memory_revision
        || !this.matchesSearchCandidate(result, row, 'document')) return []
      return [this.attachStoredEvidence(this.mapDocumentChunkRow(row, result.score, query), row)]
    })
  }

  async listDocumentChunks(
    documentId: string,
    limit: number = 5,
  ): Promise<MemoryDocumentChunk[]> {
    return this.readDocumentChunks(documentId, limit)
  }

  private readDocumentChunks(documentId: string, limit: number, scopeTags?: string[], withRevision = false): MemoryDocumentChunk[] {
    const filter = this.buildSearchFilter('m', { scopeTags, includeInactive: true })
    const safeLimit = Math.max(1, Math.min(Math.floor(limit), 100))
    const rows = this.db.prepare(`
      SELECT
        m.id,
        m.content,
        m.tags,
        m.document_id,
        m.chunk_index,
        m.chunk_count,
        m.chunk_start,
        m.chunk_end,
        m.chunk_title,
        m.metadata,
        m.created_at,
        m.updated_at,
        m.memory_revision,
        d.title AS document_title,
        d.path,
        d.mime_type,
        d.source_file_id
      FROM memories m
      JOIN memory_documents d ON d.id = m.document_id
      WHERE m.document_id = @documentId
        ${filter.clause}
      ORDER BY m.chunk_index ASC
      LIMIT @limit
    `).all({ ...filter.params, documentId, limit: safeLimit }) as Array<DocumentChunkRow & MemoryEvidenceRow>
    return rows.map(row => {
      const chunk = this.mapDocumentChunkRow(row)
      return withRevision ? this.attachStoredEvidence(chunk, row) : chunk
    })
  }

  async updateDocument(
    id: string,
    input: DocumentUpdateInput,
    options?: DocumentWriteOptions,
  ): Promise<MemoryDocument | null> {
    if (input.content !== undefined) {
      const document = this.readDocument(id, true)
      this.assertDocumentWrite(document, options)
      if (!document) return null
      return this.ingestDocument({
        id, title: input.title?.trim() || document.title, content: input.content,
        path: input.path === undefined ? document.path : input.path || undefined,
        mimeType: input.mimeType === undefined ? document.mimeType : input.mimeType || undefined,
        sourceFileId: document.sourceFileId, tags: input.tags ?? document.tags,
      }, { expectedRevision: document.revision, scopeTags: options?.scopeTags })
    }

    const sets: string[] = []
    const params: Record<string, unknown> = { id }
    if (typeof input.title === 'string' && input.title.trim().length > 0) {
      sets.push('title = @title')
      params.title = input.title.trim()
    }
    if (input.path !== undefined) {
      sets.push('path = @path')
      params.path = input.path === '' ? null : input.path
    }
    if (input.mimeType !== undefined) {
      sets.push('mime_type = @mimeType')
      params.mimeType = input.mimeType === '' ? null : input.mimeType
    }
    if (input.tags !== undefined) {
      sets.push('tags = @tags')
      params.tags = JSON.stringify(input.tags)
    }
    sets.push("updated_at = datetime('now')")

    return this.db.transaction(() => {
      const existing = this.readDocument(id, true)
      this.assertDocumentWrite(existing, options)
      if (!existing || sets.length === 1) return existing
      this.db.prepare(`UPDATE memory_documents SET ${sets.join(', ')} WHERE id = @id`).run(params)
      if (input.tags !== undefined) {
        this.db.prepare('UPDATE memories SET tags = @tags WHERE document_id = @id').run({ id, tags: params.tags })
      }
      retractDerivedMemories(this.db)
      return this.readDocument(id, true)
    }).immediate()
  }

  async deleteDocument(id: string, options?: DocumentWriteOptions): Promise<boolean> {
    const tx = this.db.transaction((documentId: string) => {
      const existing = this.readDocument(documentId, true)
      this.assertDocumentWrite(existing, options)
      const rowids = this.db.prepare(`
        SELECT rowid
        FROM memories
        WHERE document_id = ?
      `).all(documentId) as Array<{ rowid: number }>
      this.db.prepare('DELETE FROM memories WHERE document_id = ?').run(documentId)
      this.db.prepare('DELETE FROM memory_documents WHERE id = ?').run(documentId)
      retractDerivedMemories(this.db)
      return {
        existed: existing !== null,
        rowids: rowids.map((row) => row.rowid),
      }
    })

    const deleted = tx.immediate(id)
    await this.finishPrunedMemories(deleted.rowids)
    return deleted.existed
  }

  async search(query: string, options?: IndexedMemorySearchOptions): Promise<MemoryEntry[]> {
    retractDerivedMemories(this.db)
    const trimmedQuery = query.trim()
    if (!trimmedQuery) return []

    const limit = options?.limit ?? 10
    const type = options?.type ?? (this.isSemanticQueryable() ? 'hybrid' : 'keyword')

    const tagFilterActive = Boolean(options?.tags?.length || options?.excludeTags?.length)
    const fetchLimit = tagFilterActive ? Math.min(Math.max(limit * 4, limit), 500) : limit
    const retainMatches = (entries: MemoryEntry[]) => this.retainCurrentSearchMatches(
      this.applyTagFilter(entries, options).filter(entry => options?.minScore === undefined || (entry.score ?? 0) >= options.minScore),
      options,
    )

    let raw: MemoryEntry[]
    if (type === 'keyword') {
      raw = retainMatches(this.keywordSearch(trimmedQuery, fetchLimit, options))
    } else if (type === 'semantic') {
      raw = retainMatches(await this.semanticSearch(trimmedQuery, fetchLimit, options))
    } else {
      const semantic = retainMatches(await this.semanticSearch(trimmedQuery, fetchLimit, options))
      const keyword = this.keywordSearch(trimmedQuery, fetchLimit, options)
      raw = retainMatches(this.mergeHybridResults(semantic, keyword, fetchLimit))
    }

    if (raw.length === 0 && type !== 'semantic' && options?.keywordMatch !== 'any') {
      raw = retainMatches(this.keywordSearch(trimmedQuery, fetchLimit, { ...options, widenWhenEmpty: true }))
    }

    if (options?.sortBy === 'createdAt' || options?.sortBy === 'updatedAt') {
      const key = options.sortBy
      raw.sort((a, b) => (Date.parse(b[key] ?? '') || 0) - (Date.parse(a[key] ?? '') || 0))
    }

    return raw.slice(0, limit)
  }

  private readMemoryResetAt(owner: string): string | null {
    const row = this.db.prepare('SELECT MAX(reset_at) AS reset_at FROM memory_resets WHERE owner = ? OR owner = ?').get(owner, owner.startsWith('scope:session:') ? 'global' : owner) as { reset_at: string | null } | undefined
    return row?.reset_at ?? null
  }

  async getMemoryResetAt(scopeTags: string[]): Promise<string | null> {
    return this.readMemoryResetAt(memoryResetOwner(scopeTags))
  }

  private ownedMemoryRows(scopeTags: string[]) {
    const owner = memoryResetOwner(scopeTags)
    const owns = (raw: string | null): boolean => {
      const tags: unknown = JSON.parse(raw ?? '[]')
      if (!Array.isArray(tags) || !tags.every((tag) => typeof tag === 'string')) throw new Error('Invalid memory ownership metadata')
      const entryOwner = memoryResetOwner(tags)
      return !tags.some((tag) => tag.toLowerCase() === 'scope:public') && (entryOwner === owner || (owner === 'global' && entryOwner.startsWith('scope:session:')))
    }
    const rows = (this.db.prepare('SELECT id, rowid, tags FROM memories').all() as Array<{ id: string; rowid: number; tags: string }>).filter((row) => owns(row.tags))
    const documents = (this.db.prepare('SELECT id, tags FROM memory_documents').all() as Array<{ id: string; tags: string }>).filter((row) => owns(row.tags))
    return { owner, rows, documents }
  }

  async previewForgetOwnedMemory(scopeTags: string[]) {
    const { rows, documents } = this.ownedMemoryRows(scopeTags)
    return { memories: rows.length, documents: documents.length }
  }

  async forgetOwnedMemory(scopeTags: string[], fileReset?: OwnedFileReset): Promise<{ memories: number; documents: number; resetAt: string }> {
    if (fileReset && !this.projectionSync) throw new Error('File memory reset is unavailable')
    let resetId: string | undefined
    const result = await this.queueVectorMutation(async () => {
      const { owner, rows, documents } = this.ownedMemoryRows(scopeTags)
      await this.vectorBackend.delete(rows.map(row => row.rowid))
      const resetAt = new Date().toISOString()
      this.db.transaction(() => {
        this.db.prepare('INSERT OR REPLACE INTO memory_resets(owner, reset_at) VALUES (?, ?)').run(owner, resetAt)
        this.db.prepare('DELETE FROM memory_journal_sources WHERE owner = ?').run(owner)
        for (const row of rows) this.db.prepare('DELETE FROM memories WHERE id = ?').run(row.id)
        for (const row of documents) this.db.prepare('DELETE FROM memory_documents WHERE id = ?').run(row.id)
        if (fileReset) resetId = this.projectionSync!.stageFileReset(owner, fileReset)
      })()
      return { memories: rows.length, documents: documents.length, resetAt }
    })
    retractDerivedMemories(this.db)
    if (fileReset && resetId) await this.projectionSync!.completeFileReset(fileReset.bucket, resetId)
    await this.projectionSync?.flush()
    this.persistDerivedStatus()
    return result
  }

  async delete(id: string): Promise<void>
  async delete(id: string, options: MemoryDeletionOptions): Promise<boolean>
  async delete(id: string, options?: MemoryDeletionOptions): Promise<boolean | void> {
    if (options) {
      const { selectedIds } = await this.deleteMemorySelection([id], options)
      return selectedIds.length > 0
    }

    const rowids = this.db.transaction(() => {
      const row = this.db.prepare('SELECT rowid, document_id FROM memories WHERE id = ?')
        .get(id) as { rowid: number; document_id: string | null } | undefined
      if (row?.document_id) throw new MemoryDocumentChunkMutationError(row.document_id)
      this.db.prepare('DELETE FROM memories WHERE id = ?').run(id)
      retractDerivedMemories(this.db)
      return row ? [row.rowid] : []
    }).immediate()
    await this.finishPrunedMemories(rowids)
  }

  async forgetSelectedMemories(ids: string[], scopeTags: string[], options: { dryRun?: boolean } = {}) {
    validateMemorySelection(ids)
    return this.deleteMemorySelection(ids, {
      scopeTags, actor: 'tool', reason: 'Explicit selection via memory.forget', dryRun: options.dryRun,
    })
  }

  private async deleteMemorySelection(
    ids: string[], { scopeTags, actor, reason, dryRun }: MemoryDeletionOptions & { dryRun?: boolean },
  ) {
    const operation = this.db.transaction(() => {
      const selected = [], missingIds: string[] = []
      for (const id of new Set(ids)) {
        const entry = this.readStoredEntry(id)
        if (entry) selected.push(entry)
        else missingIds.push(id)
      }
      if (scopeTags && selected.some(entry => !isMemoryWritableInScope(entry.tags, scopeTags))) {
        throw new MemorySelectionError('MEMORY_SCOPE_MISMATCH', 'One or more selected memories are outside the caller write scope; nothing was deleted.')
      }
      for (const entry of selected) {
        const documentId = sourceDocumentId(entry)
        if (documentId) throw new MemoryDocumentChunkMutationError(documentId)
      }

      const selectedIds = selected.map(entry => entry.id)
      const rowids: number[] = []
      const audits: MemoryAuditEntry[] = []
      if (!dryRun && selected.length) {
        const remove = this.db.prepare('DELETE FROM memories WHERE id = ? RETURNING rowid')
        for (const entry of selected) {
          const { rowid } = remove.get(entry.id) as { rowid: number }
          rowids.push(rowid)
          audits.push(this.recordAuditSync({
            memoryId: entry.id, action: 'deleted', actor, reason, before: entry,
          }, false))
        }
        retractDerivedMemories(this.db)
      }
      return { selectedIds, missingIds, rowids, audits }
    })
    const { selectedIds, missingIds, rowids, audits } = dryRun ? operation() : operation.immediate()
    if (!dryRun) await this.finishPrunedMemories(rowids, audits)
    return { selectedIds, missingIds }
  }

  async deleteScopeMemories(scopeTag: string, options: { dryRun: true } | { dryRun: false; reason: string }): Promise<number> {
    const params = { scope: scopeTag.toLowerCase() }
    const matchesScope = `(document_id IS NULL AND ${EXACT_SCOPE_MATCH})
      OR document_id IN (SELECT id FROM memory_documents WHERE ${EXACT_SCOPE_MATCH})`
    if (options.dryRun) {
      const row = this.db.prepare(`SELECT COUNT(*) AS count FROM memories WHERE ${matchesScope}`).get(params) as { count: number }
      return row.count
    }

    const outcome = this.db.transaction(() => {
      const rows = this.db.prepare(`DELETE FROM memories WHERE ${matchesScope}
        RETURNING rowid, id, content, source, tags`).all(params) as Array<{
        rowid: number; id: string; content: string; source: MemoryEntry['source']; tags: string | null
      }>
      this.db.prepare(`DELETE FROM memory_documents WHERE ${EXACT_SCOPE_MATCH}`).run(params)
      retractDerivedMemories(this.db)
      const audits = rows.map(({ id, content, source, tags }) => this.recordAuditSync({
        memoryId: id, action: 'deleted', actor: 'api', reason: options.reason,
        before: { id, content, source, tags: this.parseTags(tags) },
      }, false))
      return { rowids: rows.map(row => row.rowid), audits }
    })()
    await this.finishPrunedMemories(outcome.rowids, outcome.audits)
    return outcome.rowids.length
  }

  async transferMemoryScope(input: MemoryScopeTransferInput): Promise<{ matched: number; selected: number; sampleIds: string[] }> {
    const from = input.from.toLowerCase()
    const to = input.to.toLowerCase()
    const global = from === 'global'
    const membership = global
      ? `NOT EXISTS (${STORED_SCOPE_TAGS} AND lower(scope_tag.value) LIKE 'scope:%')`
      : EXACT_SCOPE_MATCH
    const where = `document_id IS NULL AND source IS NOT 'document' AND ${membership}
      ${input.ids?.length ? 'AND id IN (SELECT value FROM json_each(@ids))' : ''}`
    const params = { ...(global ? {} : { scope: from }), ...(input.ids?.length ? { ids: JSON.stringify(input.ids) } : {}) }
    const transfer = this.db.transaction(() => {
      const { count: matched } = this.db.prepare(`SELECT COUNT(*) AS count FROM memories WHERE ${where}`).get(params) as { count: number }
      const selected = Math.min(matched, input.limit ?? matched)
      const limit = input.dryRun ? Math.min(selected, 50) : selected
      const rows = this.db.prepare(`SELECT id FROM memories WHERE ${where} ORDER BY created_at DESC, id ASC LIMIT @limit`)
        .all({ ...params, limit }) as Array<{ id: string }>
      const sampleIds = rows.slice(0, 50).map(row => row.id)
      const audits: MemoryAuditEntry[] = []
      if (!input.dryRun && rows.length > 0) {
        const update = this.db.prepare('UPDATE memories SET tags = ? WHERE id = ?')
        const changes = rows.map(({ id }) => {
          const before = this.readStoredEntry(id)!
          const tags = [...new Set([...before.tags.filter(tag => global || tag.toLowerCase() !== from), to])]
          return { before, tags }
        })
        for (const { before, tags } of changes) {
          if (before.evidence) this.assertCurrentMemoryEvidence(memoryResetOwner(tags), before.evidence)
          update.run(JSON.stringify(tags), before.id)
        }
        this.retractSeparatedTransferEvidence(changes)
        retractDerivedMemories(this.db)
        for (const { before } of changes) {
          audits.push(this.recordAuditSync({
            memoryId: before.id, action: 'updated', actor: 'api', reason: input.reason,
            before, after: this.readStoredEntry(before.id)!,
          }, false))
        }
      }
      return { matched, selected, sampleIds, audits }
    })
    const { matched, selected, sampleIds, audits } = input.dryRun ? transfer() : transfer.immediate()
    if (!input.dryRun) {
      for (const audit of audits) this.publishMemoryAudit(audit)
      await this.projectionSync?.flush()
    }
    return { matched, selected, sampleIds }
  }

  private retractSeparatedTransferEvidence(changes: Array<{ before: MemoryEntry; tags: string[] }>): void {
    const priorOwners = new Map(changes.map(({ before }) => [before.id, memoryResetOwner(before.tags)]))
    const readSources = this.db.prepare('SELECT id, tags FROM memories WHERE id IN (SELECT value FROM json_each(?))')
    const retract = this.db.prepare("UPDATE memories SET metadata = json_set(metadata, '$.memory.status', 'retracted') WHERE id = ?")
    for (const { before, tags } of changes) {
      const evidence = before.evidence
      if (!evidence?.sourceIds.length || evidence.origin === 'user' || evidence.status === 'retracted') continue
      const priorOwner = priorOwners.get(before.id)
      const owner = memoryResetOwner(tags)
      if (priorOwner === owner) continue
      const sources = readSources.all(JSON.stringify(evidence.sourceIds)) as Array<{ id: string; tags: string | null }>
      if (sources.some(source => {
        const current = memoryResetOwner(this.parseTags(source.tags))
        return current !== owner && (priorOwners.get(source.id) ?? current) === priorOwner
      })) retract.run(before.id)
    }
  }

  async deleteBySession(sessionId: string, legacyJournalSources: readonly JournalMemorySource[] = []): Promise<number> {
    if (!sessionId) return 0
    const rows = this.db.transaction(() => {
      this.db.prepare('INSERT OR IGNORE INTO memory_retired_sessions(session_id) VALUES (?)').run(sessionId)
      this.db.prepare('DELETE FROM memory_document_recall_commits WHERE session_id = ?').run(sessionId)
      this.db.prepare('DELETE FROM memory_merge_previews WHERE session_id = ?').run(sessionId)
      const registerLegacy = this.db.prepare(`INSERT OR IGNORE INTO memory_journal_sources
        (owner, date, session_id, user_event_id, assistant_event_id, completed_at)
        SELECT 'global', @date, @session, @user, @assistant, @completed
        WHERE NOT EXISTS (SELECT 1 FROM memory_journal_sources WHERE session_id = @session AND assistant_event_id = @assistant)`)
      for (const source of legacyJournalSources) {
        const completed = new Date(source.completedAt)
        if (source.sessionId === sessionId && Number.isFinite(completed.getTime())) {
          registerLegacy.run({ date: dateKey(completed), session: sessionId, user: source.userEventId,
            assistant: source.assistantEventId, completed: source.completedAt })
        }
      }
      this.db.prepare(`UPDATE memory_journal_sources SET projection_retirement = 1
        WHERE session_id = ? AND projection_retirement = 0`).run(sessionId)
      const linked = this.db.prepare(`SELECT m.rowid FROM memory_session_sources s JOIN memories m ON m.id = s.memory_id
        WHERE s.session_id = @session
        UNION SELECT rowid FROM memories WHERE session_id = @session`)
        .all({ session: sessionId }) as Array<{ rowid: number }>
      const remove = this.db.prepare('DELETE FROM memories WHERE rowid = ?')
      for (const row of linked) remove.run(row.rowid)
      retractDerivedMemories(this.db)
      return linked
    })()
    await this.projectionSync?.flush()
    await this.deleteVectorRows(rows.map((row) => row.rowid))
    this.persistDerivedStatus()
    return rows.length
  }

  async deleteOlderThan(cutoffIso: string): Promise<number> {
    if (!cutoffIso) return 0
    const retired = this.db.transaction(() => {
      const beforeCutoff = 'julianday(updated_at) < julianday(@cutoff)'
      const params = { cutoff: cutoffIso }
      const rows = this.db.prepare(`DELETE FROM memories
        WHERE (document_id IS NULL AND ${beforeCutoff})
          OR document_id IN (SELECT id FROM memory_documents WHERE ${beforeCutoff})
        RETURNING rowid`).all(params) as Array<{ rowid: number }>
      this.db.prepare(`DELETE FROM memory_documents WHERE ${beforeCutoff}`).run(params)
      retractDerivedMemories(this.db)
      return rows
    })()
    await this.finishPrunedMemories(retired.map(row => row.rowid))
    return retired.length
  }

  private async finishPrunedMemories(rowids: number[], audits: MemoryAuditEntry[] = [], { tolerateProjectionFailure = false } = {}): Promise<void> {
    const cleanup = this.deleteVectorRows(rowids)
    for (const audit of audits) this.publishMemoryAudit(audit)
    await Promise.all([cleanup, tolerateProjectionFailure ? this.projectionSync?.flushForRead() : this.projectionSync?.flush()])
    this.persistDerivedStatus()
  }

  async mergeMemories(input: MergeMemoriesInput): Promise<MergeMemoriesResult> {
    const embeddingState = this.isSemanticConfigured() ? 'pending' : 'disabled'
    const tx = this.db.transaction(() => {
      if (input.expected && !this.areCurrentMemorySnapshots(input.expected)) {
        return { merged: false, removed: [], skippedPinned: [], staleRowids: [] as number[] }
      }
      const kept = this.db.prepare(
        'SELECT rowid FROM memories WHERE id = ?',
      ).get(input.keepId) as { rowid: number } | undefined
      const primary = this.readStoredEntry(input.keepId)
      if (!kept || !primary || primary.documentId) {
        return { merged: false, removed: [], skippedPinned: [], staleRowids: [] as number[] }
      }

      const duplicateIds = [...new Set(input.removeIds)].filter(id => id !== input.keepId)
      const duplicates = duplicateIds.flatMap(id => this.readStoredEntry(id) ?? [])
      const scope = memoryMaintenanceScope(primary.tags)
      const evidence = mergeDuplicateMemoryEvidence(primary.evidence, duplicates.map(duplicate => duplicate.evidence))
      if (evidence === null || memoryMaintenanceScope(input.tags ?? primary.tags) !== scope
        || duplicates.some(duplicate => duplicate.documentId || memoryMaintenanceScope(duplicate.tags) !== scope)) {
        return { merged: false, removed: [], skippedPinned: [], staleRowids: [] as number[] }
      }
      const inputIds = [input.keepId, ...duplicateIds]
      const sources = this.db.prepare(`SELECT binding.source_id AS id, source.memory_revision AS revision, MAX(binding.invalidated) AS invalidated
        FROM memory_source_revisions binding LEFT JOIN memories source ON source.id = binding.source_id
        WHERE binding.memory_id IN (SELECT value FROM json_each(?)) GROUP BY binding.source_id, source.memory_revision`)
        .all(JSON.stringify(inputIds)) as Array<MemorySourceRevision & { invalidated: number }>
      let boundSources = new Map<string, string>()
      if (sources.length) {
        if (!evidence || sources.some(source => source.invalidated || inputIds.includes(source.id))) {
          return { merged: false, removed: [], skippedPinned: [], staleRowids: [] as number[] }
        }
        try {
          boundSources = this.validateMemorySourceRevisions(primary, evidence, sources)
        } catch (error) {
          if (!(error instanceof MemoryEvidenceRetractedError)) throw error
          return { merged: false, removed: [], skippedPinned: [], staleRowids: [] as number[] }
        }
      }
      const lineage = this.db.prepare(`SELECT DISTINCT session_id FROM memory_session_sources
        WHERE memory_id IN (SELECT value FROM json_each(?))`).all(JSON.stringify(inputIds)) as Array<{ session_id: string }>
      if (lineage.length) {
        const members = [primary, ...duplicates]
        if (members.some(member => member.evidence?.origin === 'user') || new Set(members.map(member => memoryResetOwner(member.tags))).size > 1) {
          return { merged: false, removed: [], skippedPinned: [], staleRowids: [] as number[] }
        }
      }
      const addSource = this.db.prepare('INSERT OR IGNORE INTO memory_session_sources VALUES (?, ?)')
      for (const { session_id: session } of lineage) addSource.run(input.keepId, session)

      const removed: string[] = []
      const skippedPinned: string[] = []
      const staleRowids: number[] = [kept.rowid]
      for (const removeId of duplicateIds) {
        const row = this.db.prepare(
          'SELECT rowid, pinned FROM memories WHERE id = ?',
        ).get(removeId) as { rowid: number; pinned: number | null } | undefined
        if (!row) continue
        if (row.pinned) {
          skippedPinned.push(removeId)
          continue
        }
        this.db.prepare('DELETE FROM memories WHERE id = ?').run(removeId)
        removed.push(removeId)
        staleRowids.push(row.rowid)
      }

      this.db.prepare(`
        UPDATE memories SET
          content = @content,
          tags = COALESCE(@tags, tags),
          metadata = CASE WHEN @evidence IS NULL THEN metadata ELSE json_set(metadata, '$.memory', json(@evidence)) END,
          updated_at = datetime('now'),
          embedding = NULL,
          embedding_model = NULL,
          embedding_error = NULL,
          embedding_updated_at = NULL,
          embedding_state = @embeddingState
        WHERE id = @id
      `).run({
        id: input.keepId,
        content: input.content,
        tags: input.tags === undefined ? null : JSON.stringify(input.tags),
        evidence: evidence === undefined ? null : JSON.stringify(evidence),
        embeddingState,
      })

      this.bindMemorySourceRevisions(input.keepId, boundSources)
      retractDerivedMemories(this.db)
      return { merged: true, removed, skippedPinned, staleRowids }
    })

    const outcome = tx.immediate()
    await this.deleteVectorRows(outcome.staleRowids)
    this.persistDerivedStatus()
    return {
      merged: outcome.merged,
      removed: outcome.removed,
      skippedPinned: outcome.skippedPinned,
    }
  }

  private planManualMemoryMerge(input: ManualMemoryMergeDraft, now: number) {
    const winner = input.expected.find(entry => entry.id === input.winnerId)
    if (!winner || this.isSessionSourceRetired(input.sessionId)
      || !this.areCurrentMemorySnapshots(input.expected)) return null
    const scope = memoryMaintenanceScope(winner.tags)
    const scopeTags = [...input.scopeTags]
    if (memoryMaintenanceScope(input.tags) !== scope || input.expected.some(entry =>
      memoryMaintenanceScope(entry.tags) !== scope || !isMemoryWritableInScope(entry.tags, scopeTags)
      || isMemoryArchived(entry.tags) || isMemorySuperseded(entry.tags) || !isEvidenceActive(entry, now))) return null
    const losers = input.expected.filter(entry => entry.id !== winner.id)
    const cycle = this.db.prepare(`WITH RECURSIVE ancestors(id) AS (
      SELECT value FROM json_each(@losers)
      UNION
      SELECT binding.source_id FROM ancestors JOIN memory_source_revisions binding ON binding.memory_id = ancestors.id
    ) SELECT 1 FROM ancestors WHERE id = @winner`)
      .get({ losers: JSON.stringify(losers.map(entry => entry.id)), winner: winner.id })
    if (cycle) {
      throw new MemoryMergeProvenanceError('A selected input already depends on the winning memory. Choose inputs and a winner that do not create a dependency cycle.')
    }
    const evidence = manualMemoryMergeEvidence(winner, losers)
    return { winner, losers, evidence }
  }

  stageManualMemoryMerge(input: ManualMemoryMergeDraft): { previewId: string; expiresAt: string } | null {
    return this.db.transaction(() => {
      const now = Date.now()
      if (!this.planManualMemoryMerge(input, now)) return null
      const expiresAt = now + 24 * 60 * 60 * 1000
      const previewId = randomUUID()
      this.db.prepare('DELETE FROM memory_merge_previews WHERE expires_at <= ?').run(now)
      this.db.prepare('INSERT INTO memory_merge_previews (id, session_id, fingerprint, expires_at) VALUES (?, ?, ?, ?)')
        .run(previewId, input.sessionId, manualMergeFingerprint(input), expiresAt)
      return { previewId, expiresAt: new Date(expiresAt).toISOString() }
    }).immediate()
  }

  async commitManualMemoryMerge(input: ManualMemoryMergeInput): Promise<string[] | null> {
    const outcome = this.db.transaction(() => {
      const now = Date.now()
      const plan = this.planManualMemoryMerge(input, now)
      if (!plan) return null
      const preview = this.db.prepare(
        'DELETE FROM memory_merge_previews WHERE id = ? AND session_id = ? AND fingerprint = ? AND expires_at > ?',
      ).run(input.previewId, input.sessionId, manualMergeFingerprint(input), now)
      if (!preview.changes) return null

      const { winner, losers, evidence } = plan
      const inherited = this.db.prepare('SELECT source_id FROM memory_source_revisions WHERE memory_id = ?')
        .all(winner.id) as Array<{ source_id: string }>
      const archive = this.db.prepare("UPDATE memories SET tags = ?, updated_at = datetime('now') WHERE id = ?")
      for (const loser of losers) archive.run(JSON.stringify([...loser.tags, 'archived', `archived-by:${winner.id}`]), loser.id)

      const sourceIds = [...new Set([...inherited.map(row => row.source_id), ...losers.map(entry => entry.id)])]
      const sourceRows = this.currentRecallRows(sourceIds, { excludeSuperseded: true })
      const sourceRevisions = sourceIds.map(id => {
        const revision = sourceRows.get(id)?.memory_revision
        if (!revision) throw new MemoryMergeProvenanceError('A supporting memory is no longer current. Review the current records before merging.')
        return { id, revision }
      })
      const replacement = { ...winner, content: input.content, tags: input.tags, evidence }
      const session = this.db.prepare('SELECT session_id FROM memories WHERE id = ?')
        .get(winner.id) as { session_id: string | null }
      this.writeEntry(replacement, { sessionId: session.session_id ?? undefined, sourceRevisions })
      const saved = this.readStoredEntry(winner.id)!
      if (!isEvidenceActive(saved, now)) throw new MemoryMergeProvenanceError('The merge would invalidate its own supporting evidence.')

      const audits: MemoryAuditEntry[] = [this.recordAuditSync({
        memoryId: winner.id, action: 'updated', actor: 'agent', reason: input.reason,
        before: winner, after: saved,
      }, false)]
      for (const loser of losers) {
        audits.push(this.recordAuditSync({
          memoryId: loser.id, action: 'updated', actor: 'agent', reason: `archived as part of merge into ${winner.id}`,
          before: loser, after: this.readStoredEntry(loser.id)!,
        }, false))
      }
      return { audits, replacement, archivedIds: losers.map(loser => loser.id) }
    }).immediate()
    if (!outcome) return null
    for (const audit of outcome.audits) this.publishMemoryAudit(audit)
    await this.finishEntryWrite(outcome.replacement).catch(error => this.persistDerivedStatus(this.toErrorMessage(error)))
    return outcome.archivedIds
  }

  async listForScope(scopeTags: string[], options: { limit?: number; offset?: number; includeInactive?: boolean } = {}) {
    retractDerivedMemories(this.db)
    const limit = Math.max(1, Math.min(100, Math.floor(options.limit ?? 20)))
    const offset = Math.max(0, Math.floor(options.offset ?? 0))
    const filter = buildMemorySearchFilter('m', { scopeTags, includeInactive: options.includeInactive,
      excludeTags: options.includeInactive ? undefined : ['archived', 'superseded'] })
    const rows = this.db.prepare(`SELECT m.id, m.content, m.source, m.tags FROM memories m
      WHERE 1=1 ${filter.clause} ORDER BY m.created_at DESC, m.id ASC LIMIT @pageLimit OFFSET @offset`)
      .all({ ...filter.params, pageLimit: limit + 1, offset }) as Array<{ id: string; content: string; source: MemoryEntry['source']; tags: string | null }>
    return { memories: this.withEvidence(rows.slice(0, limit).map((row) => ({ ...row, tags: this.parseTags(row.tags) }))),
      nextOffset: rows.length > limit ? offset + limit : null }
  }

  async searchByTags(tags: string[], options: Pick<SemanticSearchOptions, 'scopeTags' | 'limit'>): Promise<MemoryEntry[]> {
    retractDerivedMemories(this.db)
    const required = [...new Set(tags.map(tag => tag.trim().toLowerCase()).filter(Boolean))]
    if (!required.length) return []
    const limit = Math.max(1, Math.min(100, Math.floor(options.limit ?? 20)))
    const readOptions = { scopeTags: options.scopeTags, asOf: new Date().toISOString() }
    const filter = buildMemorySearchFilter('m', readOptions)
    const batchSize = 256
    type Candidate = { id: string; tags: string | null; created_at: string }
    const page = (after: string) => this.db.prepare(`
      SELECT m.id, m.tags, m.created_at FROM memories m
      WHERE 1=1 ${filter.clause} ${after}
      ORDER BY m.created_at DESC, m.id ASC LIMIT ${batchSize}
    `)
    const initial = page('')
    const next = page('AND (m.created_at < @date OR (m.created_at = @date AND m.id > @id))')
    return this.db.transaction(() => {
      let cursor: Candidate | undefined
      const ids: string[] = []
      while (ids.length < limit) {
        const candidates = (cursor ? next.all({ ...filter.params, date: cursor.created_at, id: cursor.id })
          : initial.all(filter.params)) as Candidate[]
        for (const row of candidates) {
          const labels = this.parseTags(row.tags)
          if (isMemoryArchived(labels) || isMemorySuperseded(labels)) continue
          const keys = new Set(labels.map(tag => tag.toLowerCase()))
          if (!required.every(tag => keys.has(tag))) continue
          ids.push(row.id)
          if (ids.length === limit) break
        }
        if (candidates.length < batchSize) break
        cursor = candidates.at(-1)
      }
      if (!ids.length) return []
      const saved = this.currentRecallRows(ids, readOptions)
      return ids.flatMap(id => {
        const row = saved.get(id)
        return row ? [this.attachStoredEvidence({
          id, content: row.content, source: row.source, tags: this.parseTags(row.tags),
        }, row)] : []
      })
    })()
  }

  async listRecent(limit: number, options?: MemoryRecentListOptions): Promise<Array<Omit<MemoryEntry, 'score'>>> {
    if (options) return this.listRecentWithTimestamps(limit, options)
    const rows = this.db.prepare(`
      SELECT id, content, source, tags
      FROM memories
      ORDER BY created_at DESC
      LIMIT ?
    `).all(limit) as Array<{
      id: string
      content: string
      source: MemoryEntry['source']
      tags: string | null
    }>

    return this.withEvidence(rows.map((row) => ({
      id: row.id,
      content: row.content,
      source: row.source,
      tags: this.parseTags(row.tags),
    })))
  }

  async listRecentWithTimestamps(
    limit: number,
    options: MemoryRecentListOptions = {},
  ): Promise<Array<Omit<MemoryEntry, 'score'> & { createdAt: string; updatedAt: string }>> {
    return this.selectRecentMemories(limit, options)
  }

  private selectRecentMemories(
    limit: number,
    options: Omit<MemoryRecentListOptions, 'filter'> & { filter?: IndexedMemorySearchOptions },
  ): Array<Omit<MemoryEntry, 'score'> & { createdAt: string; updatedAt: string }> {
    if (limit === 0) return []
    type Row = {
      id: string
      content: string
      source: MemoryEntry['source']
      tags: string | null
      created_at: string
      updated_at: string
    }
    const filter = options.filter ? buildMemorySearchFilter('m', options.filter) : undefined
    const where: string[] = ['1=1']
    const params: Record<string, unknown> = { ...filter?.params }
    if (options.createdAfter) {
      where.push('created_at >= @createdAfter')
      params.createdAfter = options.createdAfter
    }
    if (options.createdBefore) {
      where.push('created_at <= @createdBefore')
      params.createdBefore = options.createdBefore
    }
    const byUpdate = options.sortBy === 'updatedAt'
    const order = byUpdate ? 'updated_at DESC, created_at DESC, id DESC' : 'created_at DESC, id DESC'
    const preparePage = (after?: string) => {
      const conditions = after ? [...where, after] : where
      return this.db.prepare(`
        SELECT id, content, source, tags, created_at, updated_at
        FROM memories m
        WHERE ${conditions.join(' AND ')} ${filter?.clause ?? ''}
        ORDER BY ${order}
        LIMIT @limit
      `)
    }
    const toEntry = (row: Row) => ({
      id: row.id,
      content: row.content,
      source: row.source,
      tags: this.parseTags(row.tags),
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    })

    const first = preparePage()
    const accepts = options.accepts
    if (!accepts) {
      return this.withEvidence((first.all({ ...params, limit }) as Row[]).map(toEntry))
    }

    const next = preparePage(byUpdate
      ? '(updated_at, created_at, id) < (@updated, @created, @id)'
      : '(created_at, id) < (@created, @id)')
    const batchSize = Math.max(256, limit)
    return this.db.transaction(() => {
      const selected: ReturnType<typeof toEntry>[] = []
      let rows = first.all({ ...params, limit: batchSize }) as Row[]
      while (rows.length) {
        for (const row of rows) {
          const entry = toEntry(row)
          if (accepts(entry)) selected.push(entry)
          if (selected.length === limit) return this.withEvidence(selected)
        }
        if (rows.length < batchSize) break
        const cursor = rows.at(-1)!
        rows = next.all({
          ...params, limit: batchSize, created: cursor.created_at, id: cursor.id,
          ...(byUpdate ? { updated: cursor.updated_at } : {}),
        }) as Row[]
      }
      return this.withEvidence(selected)
    })()
  }

  exportMemoryBackup(limit: number, { scopeTags, createdAfter, createdBefore }: {
    scopeTags?: string[]; createdAfter?: string; createdBefore?: string
  }): MemoryBackupEntry[] {
    return this.db.transaction(() => {
      const entries = this.selectRecentMemories(limit, { createdAfter, createdBefore, filter: { scopeTags, includeInactive: true } })
      const rows = this.db.prepare(`SELECT memory_id, source_id, invalidated FROM memory_source_revisions
        WHERE memory_id IN (SELECT value FROM json_each(?)) ORDER BY source_id`)
        .all(JSON.stringify(entries.map(entry => entry.id))) as Array<{ memory_id: string; source_id: string; invalidated: number }>
      const bindings = new Map<string, typeof rows>()
      for (const row of rows) {
        if (!bindings.has(row.memory_id)) bindings.set(row.memory_id, [])
        bindings.get(row.memory_id)!.push(row)
      }
      const fingerprints = new Map<string, string | null>()
      return entries.map(({ id, content, source, tags, evidence }) => {
        const links = bindings.get(id)
        const scope = memoryMaintenanceScope(tags)
        const sourceBindings = links?.map(link => {
          if (link.invalidated) return { id: link.source_id, fingerprint: null }
          const key = JSON.stringify([scope, link.source_id])
          if (!fingerprints.has(key)) fingerprints.set(key, this.backupSourceFingerprint(link.source_id, scope))
          return { id: link.source_id, fingerprint: fingerprints.get(key)! }
        })
        return { id, content, source, tags, evidence, ...(sourceBindings ? { sourceBindings } : {}) }
      })
    })()
  }

  private backupSourceFingerprint(id: string, scope: string): string | null {
    const rows = this.db.prepare(`WITH RECURSIVE lineage(id, invalidated) AS (
      VALUES (?, 0)
      UNION
      SELECT binding.source_id, binding.invalidated FROM memory_source_revisions binding JOIN lineage ON binding.memory_id = lineage.id
    )
    SELECT lineage.invalidated, source.id, source.content, source.source, source.tags, source.document_id,
      CASE WHEN json_valid(source.metadata) THEN source.metadata END AS metadata,
      (SELECT json_group_array(source_id) FROM (SELECT source_id FROM memory_source_revisions
        WHERE memory_id = source.id ORDER BY source_id)) AS links
    FROM lineage LEFT JOIN memories source ON source.id = lineage.id ORDER BY lineage.id`).all(id) as Array<{
      id: string | null; invalidated: number; content: string; source: string; tags: string | null
      metadata: string | null; document_id: string | null; links: string
    }>
    const hash = createHash('sha256').update('memory-backup-sources-v1\0')
    for (const row of rows) {
      const tags = this.parseTags(row.tags)
      if (!row.id || row.invalidated || memoryMaintenanceScope(tags) !== scope || isMemorySuperseded(tags)) return null
      const evidence = memoryEvidenceSchema.safeParse(JSON.parse(row.metadata ?? '{}').memory)
      if (!evidence.success || evidence.data.status !== 'active') return null
      hash.update(JSON.stringify([row.id, row.content, row.source, row.document_id, evidence.data, row.links]))
    }
    return hash.digest('hex')
  }

  async importMemoryBackup(entries: MemoryBackupEntry[], options: MemoryBackupImportOptions): Promise<MemoryBackupImportResult> {
    const result: MemoryBackupImportResult = { addIds: [], replaceIds: [], skipIds: [], warnings: [] }
    const written: MemoryBackupEntry[] = []
    const write = this.db.transaction((entry: MemoryBackupEntry, sourceRevisions: MemorySourceRevision[]) => {
      this.writeEntry(entry, { sourceRevisions }, true)
    })
    const apply = () => {
      const { ordered, stranded } = orderMemoryBackupEntries(entries)
      for (const entry of stranded) {
        result.skipIds.push(entry.id)
        result.warnings.push(`semantic ${entry.id}: backup source bindings contain a cycle`)
      }
      for (const entry of ordered) {
        const existing = this.readStoredEntry(entry.id)
        if (existing && options.conflict === 'skip') {
          result.skipIds.push(entry.id)
          continue
        }
        if (existing && !(options.allowUnscopedReplace && !options.scopeTags.length)
          && !isMemoryWritableInScope(existing.tags, options.scopeTags)) {
          result.skipIds.push(entry.id)
          result.warnings.push(`semantic ${entry.id}: scope mismatch (kept existing)`)
          continue
        }
        try {
          const sourceRevisions: MemorySourceRevision[] = []
          if (entry.sourceBindings !== undefined) {
            const scope = memoryMaintenanceScope(entry.tags)
            for (const reference of memoryBackupBindingsSchema.parse(entry.sourceBindings)) {
              const source = this.readStoredEntry(reference.id)
              if (!source?.revision || !reference.fingerprint || this.backupSourceFingerprint(reference.id, scope) !== reference.fingerprint) {
                throw new MemoryEvidenceRetractedError('backup source is missing or changed; restore the matching sources first')
              }
              sourceRevisions.push({ id: source.id, revision: source.revision })
            }
          }
          write(entry, sourceRevisions)
          const applied = existing ? result.replaceIds : result.addIds
          applied.push(entry.id)
          written.push(entry)
        } catch (error) {
          result.skipIds.push(entry.id)
          result.warnings.push(`semantic ${entry.id}: ${this.toErrorMessage(error)}`)
        }
      }
    }
    if (options.dryRun) {
      this.db.exec('BEGIN IMMEDIATE')
      try { apply() } finally { this.db.exec('ROLLBACK') }
    } else {
      this.db.transaction(apply).immediate()
      for (const entry of written) {
        await this.finishEntryWrite(entry).catch(error => {
          result.warnings.push(`semantic ${entry.id}: saved, follow-up failed: ${this.toErrorMessage(error)}`)
        })
      }
    }
    return result
  }

  async recordAccess(ids: string[]): Promise<void> {
    const counts = new Map<string, number>()
    for (const raw of ids) {
      const id = typeof raw === 'string' ? raw.trim() : ''
      if (!id) continue
      counts.set(id, (counts.get(id) ?? 0) + 1)
    }
    if (counts.size === 0) return
    const stmt = this.db.prepare(`
      UPDATE memories
      SET access_count = access_count + ?,
          last_accessed_at = datetime('now')
      WHERE id = ?
    `)
    const tx = this.db.transaction((entries: Array<[string, number]>) => {
      for (const [id, delta] of entries) {
        stmt.run(delta, id)
      }
    })
    tx([...counts.entries()])
  }

  async getAccessStats(id: string): Promise<MemoryAccessStats | null> {
    const row = this.db.prepare(`
      SELECT access_count, last_accessed_at
      FROM memories
      WHERE id = ?
    `).get(id) as { access_count: number | null; last_accessed_at: string | null } | undefined
    if (!row) return null
    return {
      accessCount: row.access_count ?? 0,
      lastAccessedAt: row.last_accessed_at ?? null,
    }
  }

  async listHotMemories(limit: number, options?: Pick<SemanticSearchOptions, 'scopeTags'>): Promise<MemoryAccessHotEntry[]> {
    retractDerivedMemories(this.db)
    const safeLimit = Math.max(1, Math.min(500, Math.floor(limit) || 10))
    const filter = buildMemorySearchFilter('m', { ...options, excludeArchived: true, excludeSuperseded: true })
    const rows = this.db.prepare(`
      SELECT m.id, m.content, m.source, m.tags, m.access_count, m.last_accessed_at,
        m.metadata, m.created_at, m.updated_at, m.memory_revision
      FROM memories m
      WHERE m.access_count > 0 ${filter.clause}
      ORDER BY m.access_count DESC, m.last_accessed_at DESC, m.id ASC
      LIMIT @limit
    `).all({ ...filter.params, limit: safeLimit }) as Array<MemorySnapshotRow & MemoryEvidenceRow & {
      access_count: number
      last_accessed_at: string | null
    }>
    return rows.map((row) => this.attachStoredEvidence({
      id: row.id,
      content: row.content,
      source: row.source,
      tags: this.parseTags(row.tags),
      accessCount: row.access_count,
      lastAccessedAt: row.last_accessed_at,
    }, row))
  }

  async pin(id: string): Promise<void> {
    const trimmed = id?.trim()
    if (!trimmed) return
    this.db.prepare(`
      UPDATE memories
      SET pinned = 1,
          last_accessed_at = datetime('now')
      WHERE id = ?
    `).run(trimmed)
  }

  async unpin(id: string): Promise<void> {
    const trimmed = id?.trim()
    if (!trimmed) return
    this.db.prepare(`
      UPDATE memories
      SET pinned = 0
      WHERE id = ?
    `).run(trimmed)
  }

  async isPinned(id: string): Promise<boolean | null> {
    const row = this.db.prepare(`
      SELECT pinned FROM memories WHERE id = ?
    `).get(id) as { pinned: number | null } | undefined
    if (!row) return null
    return Boolean(row.pinned)
  }

  async listPinned(limit: number, options?: MemoryPinnedListOptions): Promise<MemoryPinnedEntry[]> {
    retractDerivedMemories(this.db)
    const safeLimit = Math.max(1, Math.min(500, Math.floor(limit) || 50))
    const filter = buildMemorySearchFilter('m', { scopeTags: options?.scopeTags, excludeArchived: true, excludeSuperseded: true })
    type Row = MemoryEvidenceRow & {
      id: string
      content: string
      source: MemoryEntry['source']
      tags: string | null
      last_accessed_at: string | null
    }
    const page = (after = '') => this.db.prepare(`
      SELECT m.id, m.content, m.source, m.tags, m.last_accessed_at, m.metadata, m.created_at, m.updated_at, m.memory_revision
      FROM memories m
      WHERE m.pinned = 1 ${filter.clause} ${after}
      ORDER BY m.last_accessed_at DESC, m.id ASC
      LIMIT @limit
    `)
    const toEntry = (row: Row) => ({
      id: row.id, content: row.content, source: row.source, tags: this.parseTags(row.tags),
      pinnedAt: row.last_accessed_at,
    })
    const withEvidence = (entry: MemoryPinnedEntry, row: Row) =>
      options?.includeEvidence ? this.attachStoredEvidence(entry, row) : entry
    const first = page()
    const accepts = options?.accepts
    if (!accepts) {
      return (first.all({ ...filter.params, limit: safeLimit }) as Row[]).map(row => withEvidence(toEntry(row), row))
    }

    const next = page(`AND ((@at IS NOT NULL AND (m.last_accessed_at IS NULL OR m.last_accessed_at < @at))
      OR (m.last_accessed_at IS @at AND m.id > @id))`)
    const params = { ...filter.params, limit: Math.max(safeLimit, 256) }
    return this.db.transaction(() => {
      const entries: MemoryPinnedEntry[] = []
      let rows = first.all(params) as Row[]
      while (rows.length) {
        for (const row of rows) {
          const entry = toEntry(row)
          if (accepts(entry)) entries.push(withEvidence(entry, row))
          if (entries.length === safeLimit) return entries
        }
        if (rows.length < params.limit) break
        const cursor = rows.at(-1)!
        rows = next.all({ ...params, at: cursor.last_accessed_at, id: cursor.id }) as Row[]
      }
      return entries
    })()
  }

  async recordAudit(input: MemoryAuditRecordInput): Promise<MemoryAuditEntry> {
    return this.recordAuditSync(input)
  }

  async listAudit(options?: MemoryAuditListOptions): Promise<MemoryAuditEntry[]> {
    const limit = Math.min(Math.max(1, options?.limit ?? 50), 500)
    const memoryId = options?.memoryId?.trim()

    if (memoryId) {
      const rows = this.db.prepare(`
        SELECT id, memory_id, action, actor, reason, before_json, after_json, created_at
        FROM memory_audit
        WHERE memory_id = ?
        ORDER BY created_at DESC, rowid DESC
        LIMIT ?
      `).all(memoryId, limit) as MemoryAuditRow[]
      return rows.map((row) => this.mapAuditRow(row))
    }

    const rows = this.db.prepare(`
      SELECT id, memory_id, action, actor, reason, before_json, after_json, created_at
      FROM memory_audit
      ORDER BY created_at DESC, rowid DESC
      LIMIT ?
    `).all(limit) as MemoryAuditRow[]
    return rows.map((row) => this.mapAuditRow(row))
  }

  async getLifecycleStatus(options?: MemoryLifecycleOptions): Promise<MemoryLifecycleStatus> {
    const staleAfterDays = options?.staleAfterDays ?? 90
    const lowImportance = options?.lowImportance ?? 0.1
    const row = this.db.prepare(`
      SELECT
        COUNT(*) AS total,
        SUM(CASE WHEN source = 'conversation' THEN 1 ELSE 0 END) AS conversation,
        SUM(CASE WHEN source = 'document' THEN 1 ELSE 0 END) AS document,
        SUM(CASE WHEN source = 'skill' THEN 1 ELSE 0 END) AS skill,
        SUM(CASE WHEN source = 'user' THEN 1 ELSE 0 END) AS user,
        SUM(CASE
          WHEN source = 'conversation'
           AND julianday('now') - julianday(created_at) > @staleAfterDays
          THEN 1 ELSE 0 END) AS staleConversation,
        SUM(CASE
          WHEN source = 'conversation'
           AND (importance IS NULL OR importance < @lowImportance)
          THEN 1 ELSE 0 END) AS lowImportanceConversation,
        SUM(CASE
          WHEN source = 'conversation'
           AND julianday('now') - julianday(created_at) > @staleAfterDays
           AND (importance IS NULL OR importance < @lowImportance)
          THEN 1 ELSE 0 END) AS pruneCandidate
      FROM memories
    `).get({ staleAfterDays, lowImportance }) as MemoryLifecycleCountRow

    const audit = this.db.prepare(`
      SELECT MAX(created_at) AS lastAuditAt
      FROM memory_audit
    `).get() as { lastAuditAt: string | null }

    return {
      totalMemories: row.total ?? 0,
      conversationMemories: row.conversation ?? 0,
      documentMemories: row.document ?? 0,
      skillMemories: row.skill ?? 0,
      userMemories: row.user ?? 0,
      staleConversationMemories: row.staleConversation ?? 0,
      lowImportanceConversationMemories: row.lowImportanceConversation ?? 0,
      pruneCandidateMemories: row.pruneCandidate ?? 0,
      pendingEmbeddings: this.getPendingRowCount(),
      failedEmbeddings: this.getFailedRowCount(),
      lastAuditAt: audit.lastAuditAt ?? undefined,
    }
  }

  async runMaintenance(options?: MemoryMaintenanceOptions): Promise<MemoryMaintenanceResult> {
    const staleAfterDays = options?.staleAfterDays ?? 90
    const lowImportance = options?.lowImportance ?? 0.1
    const before = await this.getLifecycleStatus({ staleAfterDays, lowImportance })

    if (options?.dryRun) {
      return {
        dryRun: true,
        importanceUpdated: 0,
        pruned: 0,
        wouldPrune: before.pruneCandidateMemories,
        status: before,
      }
    }

    const actor = options?.actor ?? 'memory-maintenance'
    const reason = options?.reason ?? 'Recalculated importance and pruned stale conversation memories'
    const importanceUpdated = await this.recalculateImportanceScores()
    const pruned = await this.pruneStaleConversationMemoriesForActor({
      maxAgeDays: staleAfterDays,
      maxImportance: lowImportance,
      actor,
      reason,
    })
    const status = await this.getLifecycleStatus({ staleAfterDays, lowImportance })
    this.recordAuditSync({
      memoryId: MEMORY_MAINTENANCE_ID,
      action: 'maintenance',
      actor,
      reason,
    })

    return {
      dryRun: false,
      importanceUpdated,
      pruned,
      wouldPrune: before.pruneCandidateMemories,
      status,
    }
  }

  async recalculateImportanceScores(): Promise<number> {
    const result = this.db.prepare(`
      UPDATE memories SET
        base_importance = COALESCE(base_importance, importance, 0.5),
        importance = MAX(0.0, MIN(1.0,
          COALESCE(base_importance, importance, 0.5)
          + CASE
            WHEN julianday('now') - julianday(created_at) < 7 THEN 0.1
            WHEN julianday('now') - julianday(created_at) > 90 THEN -0.1
            ELSE 0
          END
          + CASE
            WHEN access_count >= 10 THEN 0.20
            WHEN access_count >= 3  THEN 0.10
            WHEN access_count >= 1  THEN 0.05
            ELSE 0
          END
        ))
      WHERE importance IS NOT NULL
    `).run()
    return result.changes
  }

  async pruneStaleConversationMemories(options?: {
    maxAgeDays?: number
    maxImportance?: number
  }): Promise<number> {
    return this.pruneStaleConversationMemoriesForActor({
      maxAgeDays: options?.maxAgeDays,
      maxImportance: options?.maxImportance,
      actor: 'memory-maintenance',
      reason: 'Pruned stale low-importance conversation memory',
    })
  }

  private async pruneStaleConversationMemoriesForActor(options?: {
    maxAgeDays?: number
    maxImportance?: number
    actor?: string
    reason?: string
  }): Promise<number> {
    const maxAgeDays = options?.maxAgeDays ?? 90
    const maxImportance = options?.maxImportance ?? 0.1
    const actor = options?.actor ?? 'memory-maintenance'
    const reason = options?.reason ?? 'Pruned stale low-importance conversation memory'
    const tx = this.db.transaction((ageDays: number, importance: number) => {
      const rows = this.db.prepare(`DELETE FROM memories
        WHERE julianday('now') - julianday(created_at) > ?
          AND (importance IS NULL OR importance < ?)
          AND source = 'conversation'
          AND COALESCE(pinned, 0) = 0
          AND (
            COALESCE(access_count, 0) = 0
            OR last_accessed_at IS NULL
            OR julianday('now') - julianday(last_accessed_at) > 30
          )
        RETURNING rowid, id, content, source, tags
      `).all(ageDays, importance) as Array<{ rowid: number } & MemorySnapshotRow>
      retractDerivedMemories(this.db)
      const audits = rows.map(row => this.recordAuditSync({
        memoryId: row.id,
        action: 'pruned',
        actor,
        reason,
        before: this.mapMemorySnapshotRow(row),
      }, false))
      return { rows, audits }
    })
    const { rows, audits } = tx(maxAgeDays, maxImportance)
    await this.finishPrunedMemories(rows.map(row => row.rowid), audits)
    return rows.length
  }

  async backfill(batchSize: number = 32): Promise<number> {
    if (this.backfillPromise) return this.backfillPromise
    if (!this.canWriteSemanticVectors()) return 0

    this.writeState({
      providerId: this.configuredProviderId ?? null,
      model: this.embeddingModel ?? null,
      dimensions: this.activeDimensions ?? undefined,
      status: 'backfilling',
      lastError: null,
    })

    const run = this.backfillInternal(batchSize)
    this.backfillPromise = run.finally(() => {
      this.backfillPromise = undefined
      this.persistDerivedStatus()
    })

    return this.backfillPromise
  }

  async reindex(batchSize: number = 32): Promise<number> {
    if (this.backfillPromise) {
      throw new Error('Semantic reindex is already in progress')
    }

    await this.prepareForReindex()
    return this.backfill(batchSize)
  }

  startBackgroundBackfill(batchSize: number = 32): void {
    if (this.backfillPromise || !this.canWriteSemanticVectors()) return
    if (this.getPendingRowCount() === 0) {
      this.persistDerivedStatus()
      return
    }

    void this.backfill(batchSize).catch(() => {
    })
  }

  startBackgroundReindex(batchSize: number = 32): boolean {
    if (this.backfillPromise) return false
    void this.reindex(batchSize).catch((error) => {
      this.writeState({
        status: 'degraded',
        lastError: this.toErrorMessage(error),
      })
    })

    return true
  }

  getStatus(): SemanticIndexRuntimeStatus {
    const state = this.readState()
    const pendingCount = this.isSemanticConfigured() ? this.getPendingRowCount() : 0
    const failedCount = this.isSemanticConfigured() ? this.getFailedRowCount() : 0

    let status: MemorySemanticStatus
    if (!this.isSemanticConfigured()) {
      status = 'disabled'
    } else if (this.isConfiguredStateMismatch(state)) {
      status = 'reindex_required'
    } else if (!this.vectorBackend.available || !this.embedder) {
      status = 'degraded'
    } else if (this.backfillPromise) {
      status = 'backfilling'
    } else if (failedCount > 0) {
      status = 'degraded'
    } else if (pendingCount > 0) {
      status = 'backfilling'
    } else {
      status = 'ready'
    }

    return {
      status,
      configuredProviderId: this.configuredProviderId,
      configuredModel: this.embeddingModel,
      indexedProviderId: state.provider_id ?? undefined,
      indexedModel: state.model ?? undefined,
      dimensions: state.dimensions ?? this.activeDimensions,
      pendingCount,
      failedCount,
      vecAvailable: this.vectorBackend.kind === 'sqlite-vec' && this.vectorBackend.available,
      vectorBackend: this.vectorBackend.kind,
      backendAvailable: this.vectorBackend.available,
      lastError: state.last_error ?? undefined,
    }
  }

  async upsertGraph(input: MemoryGraphUpsertInput, expected?: readonly MemoryEntry[]): Promise<{ nodesUpserted: number; edgesUpserted: number }> {
    const upsert = this.db.transaction(() => {
      if (expected && !this.areCurrentMemorySnapshots(expected)) return { nodesUpserted: 0, edgesUpserted: 0 }
      const nodesTouched = new Set<string>()
      const edgesTouched = new Set<string>()

      const ensureNode = (node: MemoryGraphNodeInput): MemoryGraphNode | null => {
        const label = this.normalizeGraphLabel(node.label)
        if (!label) return null
        const kind = this.normalizeGraphNodeKind(node.kind)
        const id = this.memoryGraphNodeId(kind, label)
        const incomingAliases = this.normalizeGraphStringList(node.aliases, 24, 120)
        const incomingTags = this.normalizeGraphStringList(node.tags, 48, 80)
        const incomingEvidence = this.normalizeGraphStringList(node.evidenceMemoryIds, 100, 160)
        const incomingConfidence = this.clampGraphConfidence(node.confidence)
        const existing = this.db.prepare(`
          SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
          FROM memory_graph_nodes
          WHERE id = ?
        `).get(id) as MemoryGraphNodeRow | undefined

        if (existing) {
          const aliases = this.mergeGraphStringLists(
            this.parseStringList(existing.aliases),
            incomingAliases,
          )
          const tags = this.mergeGraphStringLists(
            this.parseStringList(existing.tags),
            incomingTags,
          )
          const evidenceMemoryIds = this.mergeGraphStringLists(
            this.parseStringList(existing.evidence_memory_ids),
            incomingEvidence,
          )
          this.db.prepare(`
            UPDATE memory_graph_nodes
            SET
              label = ?,
              aliases = ?,
              tags = ?,
              evidence_memory_ids = ?,
              confidence = ?,
              updated_at = datetime('now'),
              last_seen_at = datetime('now')
            WHERE id = ?
          `).run(
            label,
            JSON.stringify(aliases),
            JSON.stringify(tags),
            JSON.stringify(evidenceMemoryIds),
            Math.max(Number(existing.confidence) || 0, incomingConfidence),
            id,
          )
        } else {
          this.db.prepare(`
            INSERT INTO memory_graph_nodes (
              id,
              label,
              kind,
              aliases,
              tags,
              evidence_memory_ids,
              confidence,
              created_at,
              updated_at,
              last_seen_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'), datetime('now'))
          `).run(
            id,
            label,
            kind,
            JSON.stringify(incomingAliases),
            JSON.stringify(incomingTags),
            JSON.stringify(incomingEvidence),
            incomingConfidence,
          )
        }

        nodesTouched.add(id)
        const row = this.db.prepare(`
          SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
          FROM memory_graph_nodes
          WHERE id = ?
        `).get(id) as MemoryGraphNodeRow
        return this.mapGraphNodeRow(row)
      }

      for (const node of input.nodes ?? []) {
        ensureNode(node)
      }

      for (const edge of input.edges ?? []) {
        const relation = this.normalizeGraphRelation(edge.relation)
        if (!relation) continue
        const from = ensureNode({
          label: edge.fromLabel,
          kind: edge.fromKind,
          evidenceMemoryIds: edge.evidenceMemoryIds,
        })
        const to = ensureNode({
          label: edge.toLabel,
          kind: edge.toKind,
          evidenceMemoryIds: edge.evidenceMemoryIds,
        })
        if (!from || !to) continue

        const id = this.memoryGraphEdgeId(from.id, relation, to.id)
        const incomingTags = this.normalizeGraphStringList(edge.tags, 48, 80)
        const incomingEvidence = this.normalizeGraphStringList(edge.evidenceMemoryIds, 100, 160)
        const incomingConfidence = this.clampGraphConfidence(edge.confidence)
        const existing = this.db.prepare(`
          SELECT id, from_node_id, to_node_id, relation, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
          FROM memory_graph_edges
          WHERE id = ?
        `).get(id) as MemoryGraphEdgeRow | undefined

        if (existing) {
          const tags = this.mergeGraphStringLists(
            this.parseStringList(existing.tags),
            incomingTags,
          )
          const evidenceMemoryIds = this.mergeGraphStringLists(
            this.parseStringList(existing.evidence_memory_ids),
            incomingEvidence,
          )
          this.db.prepare(`
            UPDATE memory_graph_edges
            SET
              tags = ?,
              evidence_memory_ids = ?,
              confidence = ?,
              updated_at = datetime('now'),
              last_seen_at = datetime('now')
            WHERE id = ?
          `).run(
            JSON.stringify(tags),
            JSON.stringify(evidenceMemoryIds),
            Math.max(Number(existing.confidence) || 0, incomingConfidence),
            id,
          )
        } else {
          this.db.prepare(`
            INSERT INTO memory_graph_edges (
              id,
              from_node_id,
              to_node_id,
              relation,
              tags,
              evidence_memory_ids,
              confidence,
              created_at,
              updated_at,
              last_seen_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'), datetime('now'))
          `).run(
            id,
            from.id,
            to.id,
            relation,
            JSON.stringify(incomingTags),
            JSON.stringify(incomingEvidence),
            incomingConfidence,
          )
        }
        edgesTouched.add(id)
      }

      return {
        nodesUpserted: nodesTouched.size,
        edgesUpserted: edgesTouched.size,
      }
    })

    return upsert()
  }

  async searchGraph(
    query: string,
    options: { limit?: number; kind?: string; forModel?: boolean } = {},
  ): Promise<MemoryGraphSearchResult> {
    if (!options.forModel) return this.readGraphSearch(query, options)
    return this.db.transaction(() => {
      const asOf = new Date().toISOString()
      const graph = this.readGraphSearch(query, options, asOf)
      return { ...graph, recallSources: this.graphReadSources(graph.nodes, graph.edges, asOf) }
    })()
  }

  private readGraphSearch(
    query: string, options: { limit?: number; kind?: string }, asOf?: string,
  ): MemoryGraphSearchResult {
    const limit = this.clampGraphLimit(options.limit, 20)
    const trimmed = query.trim().toLowerCase()
    const nodeParams: Record<string, unknown> = { limit }
    const nodeConditions: string[] = []
    if (trimmed) {
      nodeParams.query = `%${trimmed}%`
      nodeConditions.push(`(
        lower(label) LIKE @query
        OR lower(aliases) LIKE @query
        OR lower(tags) LIKE @query
      )`)
    }
    if (typeof options.kind === 'string' && options.kind.trim().length > 0) {
      nodeParams.kind = this.normalizeGraphNodeKind(options.kind)
      nodeConditions.push('kind = @kind')
    }

    if (asOf) {
      nodeConditions.push(this.graphReadEvidenceCondition('memory_graph_nodes'))
      nodeParams.memoryAsOf = asOf
    }

    const nodeRows = this.db.prepare(`
      SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_nodes
      ${nodeConditions.length > 0 ? `WHERE ${nodeConditions.join(' AND ')}` : ''}
      ORDER BY last_seen_at DESC, updated_at DESC
      LIMIT @limit
    `).all(nodeParams) as MemoryGraphNodeRow[]
    const nodesById = new Map(nodeRows.map((row) => [row.id, this.mapGraphNodeRow(row)]))

    const edgeParams: Record<string, unknown> = { limit }
    const edgeConditions: string[] = []
    const nodeIds = [...nodesById.keys()]
    if (nodeIds.length > 0) {
      const placeholders = nodeIds.map((id, index) => {
        const key = `node_${index}`
        edgeParams[key] = id
        return `@${key}`
      }).join(', ')
      edgeConditions.push(`(from_node_id IN (${placeholders}) OR to_node_id IN (${placeholders}))`)
    }
    if (trimmed) {
      edgeParams.query = `%${trimmed}%`
      edgeConditions.push(`(
        lower(relation) LIKE @query
        OR lower(tags) LIKE @query
        OR lower(evidence_memory_ids) LIKE @query
      )`)
    }

    const graphMatch = edgeConditions.length ? `(${edgeConditions.join(' OR ')})` : undefined
    const edgeSupport = asOf ? this.graphReadEdgeCondition('memory_graph_edges') : undefined
    if (asOf) edgeParams.memoryAsOf = asOf
    const edgeWhere = [graphMatch, edgeSupport].filter(Boolean).join(' AND ')

    const edgeRows = this.db.prepare(`
      SELECT id, from_node_id, to_node_id, relation, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_edges
      ${edgeWhere ? `WHERE ${edgeWhere}` : ''}
      ORDER BY last_seen_at DESC, updated_at DESC
      LIMIT @limit
    `).all(edgeParams) as MemoryGraphEdgeRow[]
    const edges = edgeRows.map((row) => this.mapGraphEdgeRow(row))

    const missingNodeIds = new Set<string>()
    for (const edge of edges) {
      if (!nodesById.has(edge.fromNodeId)) missingNodeIds.add(edge.fromNodeId)
      if (!nodesById.has(edge.toNodeId)) missingNodeIds.add(edge.toNodeId)
    }
    if (missingNodeIds.size > 0) {
      const params: Record<string, unknown> = {}
      const placeholders = [...missingNodeIds].map((id, index) => {
        const key = `id_${index}`
        params[key] = id
        return `@${key}`
      }).join(', ')
      const rows = this.db.prepare(`
        SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
        FROM memory_graph_nodes
        WHERE id IN (${placeholders})
      `).all(params) as MemoryGraphNodeRow[]
      for (const row of rows) {
        nodesById.set(row.id, this.mapGraphNodeRow(row))
      }
    }

    return {
      nodes: [...nodesById.values()],
      edges,
    }
  }

  async getGraphNeighbors(
    nodeId: string,
    options: { limit?: number; direction?: 'in' | 'out' | 'both'; forModel?: boolean } = {},
  ): Promise<MemoryGraphNeighbors> {
    if (!options.forModel) return this.readGraphNeighbors(nodeId, options)
    return this.db.transaction(() => {
      const asOf = new Date().toISOString()
      const graph = this.readGraphNeighbors(nodeId, options, asOf)
      return { ...graph, recallSources: this.graphReadSources(graph.node ? [graph.node, ...graph.nodes] : [], graph.edges, asOf) }
    })()
  }

  private readGraphNeighbors(
    nodeId: string, options: { limit?: number; direction?: 'in' | 'out' | 'both' }, asOf?: string,
  ): MemoryGraphNeighbors {
    const parameters = { nodeId, ...(asOf ? { memoryAsOf: asOf } : {}) }
    const nodeRow = this.db.prepare(`
      SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_nodes
      WHERE id = @nodeId
      ${asOf ? `AND ${this.graphReadEvidenceCondition('memory_graph_nodes')}` : ''}
    `).get(parameters) as MemoryGraphNodeRow | undefined
    if (!nodeRow) {
      return { node: null, edges: [], nodes: [] }
    }

    const limit = this.clampGraphLimit(options.limit, 20)
    const direction = options.direction ?? 'both'
    const condition = direction === 'in'
      ? 'to_node_id = @nodeId'
      : direction === 'out'
        ? 'from_node_id = @nodeId'
        : '(from_node_id = @nodeId OR to_node_id = @nodeId)'

    const edgeRows = this.db.prepare(`
      SELECT id, from_node_id, to_node_id, relation, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_edges
      WHERE ${condition}
      ${asOf ? `AND ${this.graphReadEdgeCondition('memory_graph_edges')}` : ''}
      ORDER BY confidence DESC, last_seen_at DESC
      LIMIT @limit
    `).all({ ...parameters, limit }) as MemoryGraphEdgeRow[]
    const edges = edgeRows.map((row) => this.mapGraphEdgeRow(row))

    const neighborIds = new Set<string>()
    for (const edge of edges) {
      if (edge.fromNodeId !== nodeId) neighborIds.add(edge.fromNodeId)
      if (edge.toNodeId !== nodeId) neighborIds.add(edge.toNodeId)
    }

    let nodes: MemoryGraphNode[] = []
    if (neighborIds.size > 0) {
      const params: Record<string, unknown> = {}
      const placeholders = [...neighborIds].map((id, index) => {
        const key = `id_${index}`
        params[key] = id
        return `@${key}`
      }).join(', ')
      const rows = this.db.prepare(`
        SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
        FROM memory_graph_nodes
        WHERE id IN (${placeholders})
      `).all(params) as MemoryGraphNodeRow[]
      nodes = rows.map((row) => this.mapGraphNodeRow(row))
    }

    return {
      node: this.mapGraphNodeRow(nodeRow),
      edges,
      nodes,
    }
  }

  async getGraphWikiPage(input: {
    query?: string
    nodeId?: string
    limit?: number
    evidenceLimit?: number
    forModel?: boolean
  }): Promise<MemoryGraphWikiPage> {
    const query = typeof input.query === 'string' ? input.query.trim() : ''
    const read = (asOf?: string) => {
      const nodeId = (typeof input.nodeId === 'string' ? input.nodeId.trim() : '')
        || (query ? this.readGraphSearch(query, { limit: 1 }, asOf).nodes[0]?.id : '')
      const page = this.readGraphWikiPage(query, nodeId, input, undefined, asOf)
      if (!asOf) return page
      const nodes = page.node ? [page.node, ...page.relationships.map(related => related.node)] : []
      const edges = page.relationships.map(related => related.edge)
      return { ...page, recallSources: this.graphReadSources(nodes, edges, asOf) }
    }
    return input.forModel ? this.db.transaction(() => read(new Date().toISOString()))() : read()
  }

  getGraphRecallPage(query: string, options: { limit: number; evidenceLimit: number; asOf?: string }): MemoryGraphWikiPage {
    return this.db.transaction(() => {
      const asOf = options.asOf ?? new Date().toISOString()
      const candidates = this.readGraphSearch(query, { limit: options.limit }, asOf).nodes.slice(0, options.limit)
      for (const node of candidates) {
        const page = this.readGraphWikiPage(query, node.id, options, { asOf }, asOf)
        if (page.node) return page
      }
      return { query, node: null, relationships: [], evidence: [] }
    })()
  }

  private readGraphWikiPage(
    query: string,
    nodeId: string | undefined,
    options: { limit?: number; evidenceLimit?: number },
    recall?: { asOf?: string },
    modelAsOf?: string,
  ): MemoryGraphWikiPage {
    if (!nodeId) {
      return { query: query || undefined, node: null, relationships: [], evidence: [] }
    }

    const graph = this.readGraphNeighbors(nodeId, { limit: this.clampGraphLimit(options.limit, 12), direction: 'both' }, modelAsOf)
    const node = graph.node
    if (!node) {
      return { query: query || undefined, node: null, relationships: [], evidence: [] }
    }

    const nodesById = new Map(graph.nodes.map((node) => [node.id, node]))
    let relationships = graph.edges
      .map((edge) => {
        const direction = edge.fromNodeId === graph.node?.id ? 'out' : 'in'
        const relatedNodeId = direction === 'out' ? edge.toNodeId : edge.fromNodeId
        const relatedNode = nodesById.get(relatedNodeId)
        if (!relatedNode) return null
        return {
          direction,
          edge,
          node: relatedNode,
        } satisfies MemoryGraphWikiPage['relationships'][number]
      })
      .filter((entry): entry is MemoryGraphWikiPage['relationships'][number] => entry !== null)

    const requiredEvidence = () => this.mergeGraphStringLists(node.evidenceMemoryIds,
      ...relationships.flatMap(entry => [entry.edge.evidenceMemoryIds, entry.node.evidenceMemoryIds]))
    let recallEvidence: MemoryGraphWikiPage['recallEvidence']
    if (recall) {
      const publicRevisions = this.publicGraphEvidenceRevisions(requiredEvidence(), recall.asOf)
      const isSupported = (entry: MemoryGraphNode | MemoryGraphEdge): boolean =>
        isMemoryVisibleInScope(entry.tags, []) && entry.evidenceMemoryIds.length > 0
        && entry.evidenceMemoryIds.every(id => publicRevisions.has(id))
      if (!isSupported(node)) return { query, node: null, relationships: [], evidence: [] }
      relationships = relationships.filter(entry => isSupported(entry.edge) && isSupported(entry.node))
      recallEvidence = requiredEvidence().map(id => [id, publicRevisions.get(id) ?? null])
    }
    const evidenceIds = this.mergeGraphStringLists(
      node.evidenceMemoryIds,
      ...relationships.map((entry) => entry.edge.evidenceMemoryIds),
    ).slice(0, this.clampGraphLimit(options.evidenceLimit, 12))

    const evidenceAsOf = recall?.asOf ?? modelAsOf
    return {
      query: query || undefined,
      node,
      relationships,
      evidence: this.getEvidenceMemories(evidenceIds),
      quality: this.buildGraphWikiPageQuality(node, relationships, evidenceAsOf ? Date.parse(evidenceAsOf) : undefined),
      ...(recallEvidence ? { recallEvidence } : {}),
    }
  }

  private graphReadEvidenceCondition(alias: string): string {
    const filter = this.buildSearchFilter('m').clause
    return `(json_array_length(${alias}.evidence_memory_ids) > 0 AND NOT EXISTS (
      SELECT 1 FROM json_each(${alias}.evidence_memory_ids) AS citation
      WHERE NOT EXISTS (
        SELECT 1 FROM memories m WHERE m.id = citation.value ${filter}
          AND NOT EXISTS (
            SELECT 1 FROM json_each(CASE WHEN json_valid(m.tags) THEN m.tags ELSE '[]' END) AS tag
            WHERE lower(tag.value) IN ('archived', 'superseded')
              OR lower(tag.value) LIKE 'archived-by:%' OR lower(tag.value) LIKE 'superseded-by:%'
          )
      )
    ))`
  }

  private graphReadEdgeCondition(alias: string): string {
    const endpointEvidence = this.graphReadEvidenceCondition('endpoint')
    return `(${this.graphReadEvidenceCondition(alias)}
      AND EXISTS (SELECT 1 FROM memory_graph_nodes endpoint WHERE endpoint.id = ${alias}.from_node_id AND ${endpointEvidence})
      AND EXISTS (SELECT 1 FROM memory_graph_nodes endpoint WHERE endpoint.id = ${alias}.to_node_id AND ${endpointEvidence}))`
  }

  private graphReadSources(nodes: MemoryGraphNode[], edges: MemoryGraphEdge[], asOf: string): MemoryRecallSnapshot[] {
    if (!nodes.length && !edges.length) return []
    const nodeIds = [...new Set(nodes.map(node => node.id))].sort()
    const edgeIds = [...new Set(edges.map(edge => edge.id))].sort()
    const selection = { nodeIds, edgeIds }
    const fingerprint = this.graphReadFingerprint(selection, asOf)
    if (!fingerprint) throw new Error('Memory graph observation lost its supporting evidence')
    return [{ id: fingerprint, text: '', fingerprint, graph: { selection } }]
  }

  private matchesGraphRead(snapshot: MemoryRecallSnapshot, selection: GraphReadSelection): boolean {
    if (!Array.isArray(selection.nodeIds) || selection.nodeIds.length > 300 || !selection.nodeIds.length
      || !Array.isArray(selection.edgeIds) || selection.edgeIds.length > 100) return false
    return this.graphReadFingerprint(selection, new Date().toISOString()) === snapshot.fingerprint
  }

  private graphReadFingerprint(selection: GraphReadSelection, asOf: string): string | undefined {
    const nodes = this.db.prepare(`SELECT * FROM memory_graph_nodes
      WHERE id IN (SELECT value FROM json_each(@ids)) AND ${this.graphReadEvidenceCondition('memory_graph_nodes')}
      ORDER BY id`).all({ ids: JSON.stringify(selection.nodeIds), memoryAsOf: asOf }) as MemoryGraphNodeRow[]
    const edges = this.db.prepare(`SELECT * FROM memory_graph_edges
      WHERE id IN (SELECT value FROM json_each(@ids)) AND ${this.graphReadEdgeCondition('memory_graph_edges')}
      ORDER BY id`).all({ ids: JSON.stringify(selection.edgeIds), memoryAsOf: asOf }) as MemoryGraphEdgeRow[]
    if (nodes.length !== selection.nodeIds.length || edges.length !== selection.edgeIds.length) return undefined
    const ids = [...new Set([...nodes, ...edges].flatMap(row => this.parseStringList(row.evidence_memory_ids)))]
    const revisions = this.db.prepare(`SELECT id, memory_revision FROM memories
      WHERE id IN (SELECT value FROM json_each(@ids)) ORDER BY id`).all({ ids: JSON.stringify(ids) })
    return createHash('sha256').update(JSON.stringify([nodes, edges, revisions])).digest('hex')
  }

  private publicGraphEvidenceRevisions(ids: string[], asOf?: string): Map<string, string | null> {
    const filter = this.buildSearchFilter('m', { scopeTags: [], asOf })
    const rows = this.db.prepare(`SELECT m.id, m.tags, m.memory_revision FROM memories m
      WHERE m.id IN (SELECT value FROM json_each(@ids)) ${filter.clause}`)
      .all({ ids: JSON.stringify(ids), ...filter.params }) as Array<{ id: string; tags: string | null; memory_revision: string | null }>
    return new Map(rows.filter(row => {
      const tags = this.parseTags(row.tags)
      return !isMemoryArchived(tags) && !isMemorySuperseded(tags)
    }).map(row => [row.id, row.memory_revision]))
  }

  async runGraphMaintenance(
    options: { pruneMissingEvidence?: boolean } = {},
  ): Promise<MemoryGraphMaintenanceResult> {
    if (options.pruneMissingEvidence === false) {
      const stats = await this.getGraphStats()
      return {
        checkedNodes: stats.nodes,
        checkedEdges: stats.edges,
        prunedNodes: 0,
        prunedEdges: 0,
      }
    }

    return this.db.transaction(() => this.pruneUnsupportedGraphEvidence()).immediate()
  }

  private pruneUnsupportedGraphEvidence(): MemoryGraphMaintenanceResult {
    const edgeRows = this.db.prepare(`
      SELECT id, from_node_id, to_node_id, relation, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_edges
    `).all() as MemoryGraphEdgeRow[]
    const nodeRows = this.db.prepare(`
      SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_nodes
    `).all() as MemoryGraphNodeRow[]

    let prunedEdges = 0
    for (const edge of edgeRows) {
      if (this.hasActiveEvidence(this.parseStringList(edge.evidence_memory_ids))) continue
      this.db.prepare('DELETE FROM memory_graph_edges WHERE id = ?').run(edge.id)
      prunedEdges += 1
    }

    let prunedNodes = 0
    for (const node of nodeRows) {
      const degree = this.db.prepare(`
        SELECT COUNT(*) AS count
        FROM memory_graph_edges
        WHERE from_node_id = ? OR to_node_id = ?
      `).get(node.id, node.id) as { count: number }
      if ((degree.count ?? 0) > 0) continue
      if (this.hasActiveEvidence(this.parseStringList(node.evidence_memory_ids))) continue
      this.db.prepare('DELETE FROM memory_graph_nodes WHERE id = ?').run(node.id)
      prunedNodes += 1
    }

    return {
      checkedNodes: nodeRows.length,
      checkedEdges: edgeRows.length,
      prunedNodes,
      prunedEdges,
    }
  }

  async getGraphStats(): Promise<MemoryGraphStats> {
    const nodeRow = this.db.prepare(`
      SELECT COUNT(*) AS count, MAX(updated_at) AS updatedAt
      FROM memory_graph_nodes
    `).get() as { count: number; updatedAt: string | null }
    const edgeRow = this.db.prepare(`
      SELECT COUNT(*) AS count, MAX(updated_at) AS updatedAt
      FROM memory_graph_edges
    `).get() as { count: number; updatedAt: string | null }
    const updatedTimes = [nodeRow.updatedAt, edgeRow.updatedAt]
      .filter((value): value is string => typeof value === 'string' && value.length > 0)
      .sort((left, right) => Date.parse(right) - Date.parse(left))

    return {
      nodes: nodeRow.count ?? 0,
      edges: edgeRow.count ?? 0,
      lastUpdatedAt: updatedTimes[0],
    }
  }

  async inspectGraphQuality(
    options: {
      limit?: number
      signalLimit?: number
      lowConfidenceThreshold?: number
      staleAfterDays?: number
    } = {},
  ): Promise<MemoryGraphQualityReport> {
    const limit = this.clampGraphLimit(options.limit, 200, 1000)
    const signalLimit = this.clampGraphLimit(options.signalLimit, 50, 500)
    const lowConfidenceThreshold = this.clampGraphQualityThreshold(
      options.lowConfidenceThreshold,
      GRAPH_LOW_CONFIDENCE_THRESHOLD,
    )
    const staleAfterDays = this.clampGraphDays(options.staleAfterDays, GRAPH_STALE_AFTER_DAYS)
    const stats = await this.getGraphStats()

    const nodeRows = this.db.prepare(`
      SELECT id, label, kind, aliases, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_nodes
      ORDER BY confidence ASC, last_seen_at ASC
      LIMIT @limit
    `).all({ limit }) as MemoryGraphNodeRow[]
    const edgeRows = this.db.prepare(`
      SELECT id, from_node_id, to_node_id, relation, tags, evidence_memory_ids, confidence, created_at, updated_at, last_seen_at
      FROM memory_graph_edges
      ORDER BY confidence ASC, last_seen_at ASC
      LIMIT @limit
    `).all({ limit }) as MemoryGraphEdgeRow[]

    const signals: MemoryGraphQualitySignal[] = []
    const report: MemoryGraphQualityReport = {
      generatedAt: new Date().toISOString(),
      stats,
      scannedNodes: nodeRows.length,
      scannedEdges: edgeRows.length,
      lowConfidenceNodes: 0,
      lowConfidenceEdges: 0,
      thinEvidenceNodes: 0,
      thinEvidenceEdges: 0,
      missingEvidenceNodes: 0,
      missingEvidenceEdges: 0,
      inactiveEvidenceNodes: 0,
      inactiveEvidenceEdges: 0,
      staleNodes: 0,
      staleEdges: 0,
      orphanNodes: 0,
      contradictions: 0,
      signals,
    }

    const pushSignal = (signal: MemoryGraphQualitySignal) => {
      if (signals.length < signalLimit) signals.push(signal)
    }

    for (const row of nodeRows) {
      const node = this.mapGraphNodeRow(row)
      const evidence = this.getEvidenceStats(node.evidenceMemoryIds)
      const stale = this.isGraphEntryStale(node.lastSeenAt, staleAfterDays)
      const degree = this.getGraphNodeDegree(node.id)

      if (node.confidence < lowConfidenceThreshold) {
        report.lowConfidenceNodes += 1
        pushSignal({
          code: 'low_confidence',
          severity: 'warning',
          subjectType: 'node',
          subjectId: node.id,
          message: `Graph node "${node.label}" has low confidence ${node.confidence.toFixed(2)}.`,
        })
      }
      if (evidence.activeIds.length === 0) {
        report.thinEvidenceNodes += 1
        pushSignal({
          code: 'thin_evidence',
          severity: 'critical',
          subjectType: 'node',
          subjectId: node.id,
          message: `Graph node "${node.label}" has no active evidence memories.`,
          evidenceMemoryIds: evidence.evidenceIds,
        })
      }
      if (evidence.missingIds.length > 0) {
        report.missingEvidenceNodes += 1
        pushSignal({
          code: 'missing_evidence',
          severity: 'warning',
          subjectType: 'node',
          subjectId: node.id,
          message: `Graph node "${node.label}" references ${evidence.missingIds.length} missing evidence memories.`,
          evidenceMemoryIds: evidence.missingIds,
        })
      }
      if (evidence.inactiveIds.length > 0) {
        report.inactiveEvidenceNodes += 1
        pushSignal({
          code: 'inactive_evidence',
          severity: 'info',
          subjectType: 'node',
          subjectId: node.id,
          message: `Graph node "${node.label}" still cites ${evidence.inactiveIds.length} archived or superseded evidence memories.`,
          evidenceMemoryIds: evidence.inactiveIds,
        })
      }
      if (stale) {
        report.staleNodes += 1
        pushSignal({
          code: 'stale',
          severity: 'info',
          subjectType: 'node',
          subjectId: node.id,
          message: `Graph node "${node.label}" has not been seen for at least ${staleAfterDays} days.`,
        })
      }
      if (degree === 0 && evidence.activeIds.length === 0) {
        report.orphanNodes += 1
        pushSignal({
          code: 'orphan',
          severity: 'warning',
          subjectType: 'node',
          subjectId: node.id,
          message: `Graph node "${node.label}" is orphaned and has no active evidence.`,
          evidenceMemoryIds: evidence.evidenceIds,
        })
      }
    }

    for (const row of edgeRows) {
      const edge = this.mapGraphEdgeRow(row)
      const evidence = this.getEvidenceStats(edge.evidenceMemoryIds)

      if (edge.confidence < lowConfidenceThreshold) {
        report.lowConfidenceEdges += 1
        pushSignal({
          code: 'low_confidence',
          severity: 'warning',
          subjectType: 'edge',
          subjectId: edge.id,
          message: `Graph edge ${edge.id} has low confidence ${edge.confidence.toFixed(2)}.`,
        })
      }
      if (evidence.activeIds.length === 0) {
        report.thinEvidenceEdges += 1
        pushSignal({
          code: 'thin_evidence',
          severity: 'critical',
          subjectType: 'edge',
          subjectId: edge.id,
          message: `Graph edge ${edge.id} has no active evidence memories.`,
          evidenceMemoryIds: evidence.evidenceIds,
        })
      }
      if (evidence.missingIds.length > 0) {
        report.missingEvidenceEdges += 1
        pushSignal({
          code: 'missing_evidence',
          severity: 'warning',
          subjectType: 'edge',
          subjectId: edge.id,
          message: `Graph edge ${edge.id} references ${evidence.missingIds.length} missing evidence memories.`,
          evidenceMemoryIds: evidence.missingIds,
        })
      }
      if (evidence.inactiveIds.length > 0) {
        report.inactiveEvidenceEdges += 1
        pushSignal({
          code: 'inactive_evidence',
          severity: 'info',
          subjectType: 'edge',
          subjectId: edge.id,
          message: `Graph edge ${edge.id} still cites ${evidence.inactiveIds.length} archived or superseded evidence memories.`,
          evidenceMemoryIds: evidence.inactiveIds,
        })
      }
      if (this.isGraphEntryStale(edge.lastSeenAt, staleAfterDays)) {
        report.staleEdges += 1
        pushSignal({
          code: 'stale',
          severity: 'info',
          subjectType: 'edge',
          subjectId: edge.id,
          message: `Graph edge ${edge.id} has not been seen for at least ${staleAfterDays} days.`,
        })
      }
      if (this.isContradictionEdge(edge)) {
        report.contradictions += 1
        pushSignal({
          code: 'contradiction',
          severity: 'warning',
          subjectType: 'edge',
          subjectId: edge.id,
          message: `Graph edge ${edge.id} records a contradiction relationship.`,
          evidenceMemoryIds: edge.evidenceMemoryIds,
        })
      }
    }

    return report
  }

  async repairGraphQuality(
    options: {
      dryRun?: boolean
      limit?: number
      signalLimit?: number
      lowConfidenceThreshold?: number
      staleAfterDays?: number
    } = {},
  ): Promise<MemoryGraphRepairResult> {
    const report = await this.inspectGraphQuality({
      limit: options.limit,
      signalLimit: options.signalLimit,
      lowConfidenceThreshold: options.lowConfidenceThreshold,
      staleAfterDays: options.staleAfterDays,
    })
    const proposals = this.buildGraphRepairProposals(report)
    const dryRun = options.dryRun !== false
    const hasSafeProposal = proposals.some((proposal) => proposal.safeToApply)
    const maintenance = !dryRun && hasSafeProposal
      ? await this.runGraphMaintenance({ pruneMissingEvidence: true })
      : {
          checkedNodes: 0,
          checkedEdges: 0,
          prunedNodes: 0,
          prunedEdges: 0,
        }

    return {
      dryRun,
      generatedAt: new Date().toISOString(),
      report,
      proposals,
      applied: {
        checkedNodes: maintenance.checkedNodes,
        checkedEdges: maintenance.checkedEdges,
        prunedNodes: maintenance.prunedNodes,
        prunedEdges: maintenance.prunedEdges,
        skippedUnsafe: proposals.filter((proposal) => !proposal.safeToApply).length,
      },
    }
  }

  async applyGraphRepairDecision(
    input: MemoryGraphRepairDecisionInput,
  ): Promise<MemoryGraphRepairDecisionResult> {
    const action = input.action ?? 'supersede_memories'
    if (action !== 'supersede_memories') {
      throw new Error(`Unsupported graph repair decision action: ${action}`)
    }
    const dryRun = input.dryRun !== false
    const winnerMemoryId = input.winnerMemoryId.trim()
    const supersededMemoryIds = this.mergeGraphStringLists(input.supersededMemoryIds)
    const updated: MemoryGraphRepairDecisionUpdate[] = []
    const skipped: MemoryGraphRepairDecisionSkip[] = []
    const emptyMaintenance: MemoryGraphMaintenanceResult = {
      checkedNodes: 0,
      checkedEdges: 0,
      prunedNodes: 0,
      prunedEdges: 0,
    }

    const resultBase = (): Omit<MemoryGraphRepairDecisionResult, 'maintenance'> => ({
      dryRun,
      generatedAt: new Date().toISOString(),
      action,
      proposalId: input.proposalId,
      winnerMemoryId,
      updated,
      skipped,
    })

    const audits: MemoryAuditEntry[] = []
    const operation = this.db.transaction(() => {
      const winner = winnerMemoryId ? this.readStoredEntry(winnerMemoryId) : null
      const candidates = supersededMemoryIds.map(id => ({ id, entry: this.readStoredEntry(id) }))
      const scope = input.scopeTags
      if (scope?.length && ((winner && !isMemoryVisibleInScope(winner.tags, scope))
        || candidates.some(({ id, entry }) => id !== winnerMemoryId && entry && !isMemoryWritableInScope(entry.tags, scope)))) {
        throw new MemorySelectionError('MEMORY_SCOPE_MISMATCH', 'Graph repair decision references a memory from a different user/channel scope.')
      }
      const retired: MemoryEntry[] = []
      if (!winner) {
        skipped.push({
          id: winnerMemoryId || '(missing winnerMemoryId)',
          reason: 'winner_not_found',
          message: 'Winner memory was not found; no repair decision was applied.',
        })
        return { ...resultBase(), maintenance: emptyMaintenance }
      }
      if (!this.currentGraphEvidenceIds([winner.id]).has(winner.id)) {
        skipped.push({
          id: winner.id,
          reason: 'winner_inactive',
          message: 'Winner memory is archived or already superseded; no repair decision was applied.',
        })
        return { ...resultBase(), maintenance: emptyMaintenance }
      }

      for (const { id: loserId, entry: loser } of candidates) {
        if (loserId === winnerMemoryId) {
          skipped.push({
            id: loserId,
            reason: 'winner_in_superseded_ids',
            message: 'Winner memory cannot also be superseded.',
          })
          continue
        }

        if (!loser) {
          skipped.push({
            id: loserId,
            reason: 'memory_not_found',
            message: 'Superseded memory was not found.',
          })
          continue
        }
        if (loser.tags.some((tag) => tag.toLowerCase() === `superseded-by:${winnerMemoryId.toLowerCase()}`)) {
          skipped.push({
            id: loserId,
            reason: 'already_superseded_by_winner',
            message: 'Memory is already superseded by the requested winner.',
          })
          continue
        }
        if (loser.tags.some((tag) => tag.toLowerCase().startsWith('superseded-by:'))) {
          skipped.push({
            id: loserId,
            reason: 'already_superseded',
            message: 'Memory is already superseded by another winner.',
          })
          continue
        }

        const nextTags = this.mergeGraphStringLists(loser.tags, [
          'superseded',
          `superseded-by:${winnerMemoryId}`,
        ])
        if (tagsEqual(nextTags, loser.tags)) {
          skipped.push({
            id: loserId,
            reason: 'no_change',
            message: 'Repair decision would not change this memory.',
          })
          continue
        }

        if (loser.documentId) throw new MemoryDocumentChunkMutationError(loser.documentId)
        retired.push(loser)
        updated.push({
          id: loser.id,
          beforeTags: loser.tags,
          afterTags: nextTags,
        })
      }

      if (dryRun || !updated.length) return { ...resultBase(), maintenance: emptyMaintenance }
      const writeTags = this.db.prepare("UPDATE memories SET tags = ?, updated_at = datetime('now') WHERE id = ?")
      for (const after of updated) writeTags.run(JSON.stringify(after.afterTags), after.id)
      retractDerivedMemories(this.db)
      this.queueSupersededMemoryProjections(retired)
      for (const before of retired) {
        audits.push(this.recordAuditSync({
          memoryId: before.id, action: 'updated', actor: input.actor ?? 'memory.graph.repair',
          reason: input.reason ?? 'Graph repair decision superseded by ' + winnerMemoryId,
          before, after: this.readStoredEntry(before.id)!,
        }, false))
      }
      return { ...resultBase(), maintenance: this.pruneUnsupportedGraphEvidence() }
    })
    const result = dryRun ? operation() : operation.immediate()
    for (const audit of audits) this.publishMemoryAudit(audit)
    if (!dryRun) await this.projectionSync?.flushForRead()
    return result
  }

  private queueSupersededMemoryProjections(memories: readonly MemoryEntry[]): void {
    const bodies = [...new Set(memories.map(memory => memory.content))]
    const rows = this.db.prepare(`SELECT id FROM memories WHERE document_id IS NULL
      AND content IN (SELECT value FROM json_each(?))`).all(JSON.stringify(bodies)) as Array<{ id: string }>
    const projectionKey = (entry: MemoryEntry) => JSON.stringify([canonicalFileMemoryScopeKey(entry.tags), entry.content])
    const supported = new Set<string>()
    for (const id of this.currentGraphEvidenceIds(rows.map(row => row.id))) {
      const entry = this.readStoredEntry(id)
      if (entry) supported.add(projectionKey(entry))
    }
    const queue = this.db.prepare('INSERT INTO memory_projection_changes(memory_id, old_content, old_tags, new_content) VALUES (?, ?, ?, NULL)')
    for (const memory of memories) {
      if (!supported.has(projectionKey(memory))) queue.run(memory.id, memory.content, JSON.stringify(memory.tags))
    }
  }

  close(): void {
    this.closed = true
    try {
      this.db.pragma('wal_checkpoint(TRUNCATE)')
    } catch {
    }
    this.db.close()
  }

  private async bootstrap(): Promise<void> {
    const state = this.readState()

    if (!this.isSemanticConfigured()) {
      this.writeState({
        status: 'disabled',
        lastError: null,
      })
      return
    }

    if (this.isConfiguredStateMismatch(state)) {
      this.writeState({
        status: 'reindex_required',
        lastError: `Embedding configuration changed from ${state.provider_id}/${state.model} to ${this.configuredProviderId}/${this.embeddingModel}. Reindex required.`,
      })
      return
    }

    if (!this.vectorBackend.available) {
      this.writeState({
        providerId: this.configuredProviderId ?? null,
        model: this.embeddingModel ?? null,
        status: 'degraded',
        lastError: `${this.vectorBackend.kind} backend unavailable`,
      })
      return
    }

    if (!this.embedder) {
      this.writeState({
        providerId: this.configuredProviderId ?? null,
        model: this.embeddingModel ?? null,
        status: 'degraded',
        lastError: 'Embedding provider unavailable or does not support embeddings',
      })
      return
    }

    const dimensions = state.dimensions ?? this.detectCachedEmbeddingDimensions()
    if (dimensions) {
      try {
        await this.queueVectorMutation(async () => {
          await this.ensureVectorBackendReady(dimensions)
          if (this.embeddingModel) await this.vectorBackend.restoreFromCache(this.embeddingModel, dimensions)
        })
      } catch (error) {
        this.writeState({
          providerId: this.configuredProviderId ?? null,
          model: this.embeddingModel ?? null,
          dimensions,
          status: 'degraded',
          lastError: this.toErrorMessage(error),
        })
        return
      }
    }

    this.persistDerivedStatus(null)
  }

  private readState(): SemanticIndexStateRow {
    const row = this.db.prepare(`
      SELECT provider_id, model, dimensions, status, last_error
      FROM semantic_index_state
      WHERE singleton = 1
    `).get() as SemanticIndexStateRow | undefined

    return row ?? {
      provider_id: null,
      model: null,
      dimensions: null,
      status: 'disabled',
      last_error: null,
    }
  }

  private writeState(update: {
    providerId?: string | null
    model?: string | null
    dimensions?: number | null
    status?: MemorySemanticStatus
    lastError?: string | null
  }): void {
    const current = this.readState()
    const next = {
      provider_id: update.providerId === undefined ? current.provider_id : update.providerId,
      model: update.model === undefined ? current.model : update.model,
      dimensions: update.dimensions === undefined ? current.dimensions : update.dimensions,
      status: update.status ?? current.status,
      last_error: update.lastError === undefined ? current.last_error : update.lastError,
    }

    this.db.prepare(`
      INSERT INTO semantic_index_state (
        singleton,
        provider_id,
        model,
        dimensions,
        status,
        last_error,
        updated_at
      )
      VALUES (1, ?, ?, ?, ?, ?, datetime('now'))
      ON CONFLICT(singleton) DO UPDATE SET
        provider_id = excluded.provider_id,
        model = excluded.model,
        dimensions = excluded.dimensions,
        status = excluded.status,
        last_error = excluded.last_error,
        updated_at = excluded.updated_at
    `).run(
      next.provider_id,
      next.model,
      next.dimensions,
      next.status,
      next.last_error,
    )
  }

  private persistDerivedStatus(lastError?: string | null): void {
    const status = this.getStatus()
    this.writeState({
      providerId: this.isSemanticConfigured() ? (this.configuredProviderId ?? null) : undefined,
      model: this.isSemanticConfigured() ? (this.embeddingModel ?? null) : undefined,
      dimensions: this.activeDimensions ?? undefined,
      status: status.status,
      lastError: lastError === undefined ? (status.lastError ?? null) : lastError,
    })
  }

  private isSemanticConfigured(): boolean {
    return Boolean(this.configuredProviderId && this.embeddingModel)
  }

  private isConfiguredStateMismatch(state: SemanticIndexStateRow): boolean {
    if (!this.isSemanticConfigured()) return false
    if (!state.provider_id || !state.model) return false
    return state.provider_id !== this.configuredProviderId || state.model !== this.embeddingModel
  }

  private canWriteSemanticVectors(): boolean {
    const state = this.readState()
    return Boolean(
      this.isSemanticConfigured()
      && this.vectorBackend.available
      && this.embedder
      && !this.isConfiguredStateMismatch(state),
    )
  }

  private async prepareForReindex(): Promise<void> {
    if (!this.isSemanticConfigured()) {
      throw new Error('Semantic search is disabled because no embedding provider/model is configured')
    }
    if (!this.vectorBackend.available) {
      throw new Error(`${this.vectorBackend.kind} backend unavailable`)
    }
    if (!this.embedder) {
      throw new Error('Embedding provider unavailable or does not support embeddings')
    }

    const probe = await this.embedTexts(['reindex readiness probe'])
    this.validateEmbeddings(probe)

    const reset = this.db.transaction(() => {
      this.activeDimensions = undefined

      this.db.prepare(`
        UPDATE memories
        SET embedding = NULL,
            embedding_revision = lower(hex(randomblob(16))),
            embedding_model = NULL,
            embedding_state = 'pending',
            embedding_error = NULL,
            embedding_updated_at = NULL
        WHERE content IS NOT NULL
          AND trim(content) != ''
      `).run()

      this.db.prepare(`
        UPDATE memories
        SET embedding = NULL,
            embedding_model = NULL,
            embedding_state = 'disabled',
            embedding_error = NULL,
            embedding_updated_at = NULL
        WHERE content IS NULL
          OR trim(content) = ''
      `).run()

      this.writeState({
        providerId: this.configuredProviderId ?? null,
        model: this.embeddingModel ?? null,
        dimensions: null,
        status: 'backfilling',
        lastError: null,
      })
    })

    await this.queueVectorMutation(async () => {
      await this.vectorBackend.clear()
      reset()
    })
  }

  private isSemanticQueryable(): boolean {
    const status = this.getStatus().status
    return Boolean(
      this.vectorBackend.available
      && this.activeDimensions
      && status !== 'disabled'
      && status !== 'reindex_required',
    )
  }

  private async ensureVectorBackendReady(dimensions: number): Promise<void> {
    if (!this.vectorBackend.available) return
    if (dimensions <= 0) {
      throw new Error('Embedding dimension must be greater than zero')
    }

    const state = this.readState()
    if (state.dimensions && state.dimensions !== dimensions) {
      this.writeState({
        status: 'reindex_required',
        lastError: `Embedding dimension changed from ${state.dimensions} to ${dimensions}. Reindex required.`,
      })
      throw new Error(`Embedding dimension mismatch: expected ${state.dimensions}, received ${dimensions}`)
    }

    await this.vectorBackend.ensureReady(dimensions)
    this.activeDimensions = dimensions

    this.writeState({
      providerId: this.configuredProviderId ?? null,
      model: this.embeddingModel ?? null,
      dimensions,
      status: 'backfilling',
      lastError: null,
    })
  }

  private detectCachedEmbeddingDimensions(): number | undefined {
    if (!this.embeddingModel) return undefined

    const row = this.db.prepare(`
      SELECT embedding
      FROM memories
      WHERE embedding IS NOT NULL
        AND embedding_model = ?
      LIMIT 1
    `).get(this.embeddingModel) as { embedding: Uint8Array } | undefined

    if (!row?.embedding) return undefined
    try {
      return blobToFloat32Array(row.embedding).length
    } catch {
      return undefined
    }
  }

  private getNeedsEmbeddingWhereClause(): string {
    const maxAttempts = resolveEmbedMaxAttempts()
    return `
      content IS NOT NULL
      AND trim(content) != ''
      AND (
        (
          COALESCE(embedding_state, 'pending') != 'failed'
          AND (
            embedding IS NULL
            OR embedding_model IS NULL
            OR embedding_model != @model
            OR embedding_updated_at IS NULL
            OR julianday(embedding_updated_at) < julianday(updated_at)
          )
        )
        OR (
          embedding_state = 'failed'
          AND COALESCE(embedding_attempts, 0) < ${maxAttempts}
          AND (
            embedding_next_retry_at IS NULL
            OR julianday(embedding_next_retry_at) <= julianday('now')
          )
        )
      )
    `
  }

  private getPendingRowCount(): number {
    if (!this.embeddingModel) return 0

    const row = this.db.prepare(`
      SELECT COUNT(*) AS count
      FROM memories
      WHERE ${this.getNeedsEmbeddingWhereClause()}
    `).get({ model: this.embeddingModel }) as { count: number }

    return row.count
  }

  private getFailedRowCount(): number {
    const row = this.db.prepare(`
      SELECT COUNT(*) AS count
      FROM memories
      WHERE embedding_state = 'failed'
    `).get() as { count: number }

    return row.count
  }

  private async backfillInternal(batchSize: number): Promise<number> {
    if (!this.embeddingModel) return 0

    let total = 0

    while (!this.closed && this.canWriteSemanticVectors()) {
      const rows = this.db.prepare(`
        SELECT rowid, id, content, embedding_revision AS revision
        FROM memories
        WHERE ${this.getNeedsEmbeddingWhereClause()}
        ORDER BY updated_at ASC, rowid ASC
        LIMIT @limit
      `).all({
        model: this.embeddingModel,
        limit: batchSize,
      }) as MemoryRow[]

      if (rows.length === 0) return total

      const processed = await this.embedAndWriteWithSplitRetry(rows)
      total += processed
      if (processed === 0 && rows.some(row => this.embeddingSnapshotIsCurrent(row))) {
        return total
      }
    }

    return total
  }

  private async embedAndWriteWithSplitRetry(rows: MemoryRow[]): Promise<number> {
    if (rows.length === 0) return 0

    let embeddings: number[][]
    let dimensions: number
    try {
      embeddings = await this.embedTexts(rows.map((row) => row.content))
      if (embeddings.length !== rows.length) {
        throw new Error(`Embedding provider returned ${embeddings.length} vectors for ${rows.length} inputs`)
      }
      dimensions = this.validateEmbeddings(embeddings)
    } catch (error) {
      const message = this.toErrorMessage(error)
      if (rows.length === 1) {
        if (this.markRowsFailed(rows, message)) this.persistDerivedStatus(message)
        return 0
      }
      const mid = Math.floor(rows.length / 2)
      const left = await this.embedAndWriteWithSplitRetry(rows.slice(0, mid))
      const right = await this.embedAndWriteWithSplitRetry(rows.slice(mid))
      return left + right
    }

    return this.publishEmbeddingBatch(rows, embeddings, dimensions)
  }

  private async embedTexts(texts: string[]): Promise<number[][]> {
    if (!this.embedder || !this.embeddingModel) {
      throw new Error('Semantic embeddings are not configured')
    }

    const vectors = await this.embedder.embed(texts, this.embeddingModel)
    if (!Array.isArray(vectors)) {
      throw new Error('Embedding provider returned a non-array response')
    }

    return vectors
  }

  private async embedDocumentRowsInBatches(
    rows: MemoryRow[],
    batchSize: number,
  ): Promise<string | null> {
    let expectedDimensions: number | undefined
    let lastError: string | null = null

    for (let start = 0; start < rows.length; start += batchSize) {
      const batch = rows.slice(start, start + batchSize).filter(row => this.embeddingSnapshotIsCurrent(row))
      if (!batch.length) continue
      try {
        const embeddings = await this.embedTexts(batch.map((row) => row.content))
        if (embeddings.length !== batch.length) {
          throw new Error(`Embedding provider returned ${embeddings.length} vectors for ${batch.length} chunks`)
        }
        const dimensions = this.validateEmbeddings(embeddings)
        if (expectedDimensions !== undefined && dimensions !== expectedDimensions) {
          throw new Error(`Embedding provider returned inconsistent vector dimensions: expected ${expectedDimensions}, received ${dimensions}`)
        }
        expectedDimensions = dimensions
        await this.publishEmbeddingBatch(batch, embeddings, dimensions)
      } catch (error) {
        const message = this.toErrorMessage(error)
        if (this.markRowsFailed(batch, message)) lastError = message
      }
    }

    return lastError
  }

  private validateEmbeddings(vectors: number[][]): number {
    if (vectors.length === 0) {
      throw new Error('Embedding provider returned no vectors')
    }

    const dimensions = this.validateEmbedding(vectors[0])
    for (const vector of vectors.slice(1)) {
      if (this.validateEmbedding(vector) !== dimensions) {
        throw new Error('Embedding provider returned inconsistent vector dimensions')
      }
    }

    return dimensions
  }

  private validateEmbedding(vector: number[] | undefined): number {
    if (!vector || vector.length === 0) {
      throw new Error('Embedding provider returned an empty vector')
    }
    if (!vector.every((value) => Number.isFinite(value))) {
      throw new Error('Embedding provider returned a non-finite vector value')
    }
    return vector.length
  }

  private queueVectorMutation<T>(operation: () => Promise<T>): Promise<T> {
    const pending = SqliteSemanticIndex.vectorMutations
    const previous = pending.get(this.vectorMutationKey)
    const next = (previous ?? Promise.resolve()).catch(() => {}).then(operation)
    pending.set(this.vectorMutationKey, next)
    return next.finally(() => {
      if (pending.get(this.vectorMutationKey) === next) pending.delete(this.vectorMutationKey)
    })
  }

  private embeddingSnapshotIsCurrent(row: MemoryRow): boolean {
    return Boolean(!this.closed && this.db.prepare(`SELECT 1 FROM memories
      WHERE rowid = @rowid AND id = @id AND embedding_revision = @revision`).get(row))
  }

  private publishEmbeddingBatch(rows: MemoryRow[], vectors: number[][], dimensions: number): Promise<number> {
    return this.queueVectorMutation(async () => {
      if (this.closed || !this.canWriteSemanticVectors() || !rows.some(row => this.embeddingSnapshotIsCurrent(row))) return 0
      await this.ensureVectorBackendReady(dimensions)
      let written = 0
      for (const [index, row] of rows.entries()) {
        if (await this.writeEmbedding(row, vectors[index]!)) written++
      }
      return written
    })
  }

  private async writeEmbedding(row: MemoryRow, embedding: number[]): Promise<boolean> {
    if (!this.embeddingModel || !this.activeDimensions || !this.embeddingSnapshotIsCurrent(row)) return false

    const typedEmbedding = new Float32Array(embedding)
    await this.vectorBackend.upsert(row.rowid, typedEmbedding, this.embeddingModel)
    if (this.closed) return false

    return this.db.prepare(`
      UPDATE memories
      SET embedding = @embedding,
          embedding_model = @model,
          embedding_state = 'ready',
          embedding_error = NULL,
          embedding_attempts = 0,
          embedding_next_retry_at = NULL,
          embedding_updated_at = datetime('now')
      WHERE rowid = @rowid AND id = @id AND embedding_revision = @revision
    `).run({ ...row, embedding: typedEmbedding, model: this.embeddingModel }).changes > 0
  }

  private async deleteVectorRows(rowids: number[]): Promise<void> {
    if (rowids.length === 0) return
    try {
      await this.queueVectorMutation(() => this.vectorBackend.delete(rowids))
    } catch (error) {
      this.writeState({
        providerId: this.configuredProviderId ?? null,
        model: this.embeddingModel ?? null,
        dimensions: this.activeDimensions ?? undefined,
        status: 'degraded',
        lastError: this.toErrorMessage(error),
      })
    }
  }

  private markRowsFailed(rows: MemoryRow[], error: string): number {
    if (this.closed || rows.length === 0 || !this.canWriteSemanticVectors()) return 0

    const retryMinutes = resolveEmbedRetryMinutes()
    const updateFailure = this.db.prepare(`
      UPDATE memories
      SET embedding_state = 'failed',
          embedding_error = @message,
          embedding_attempts = COALESCE(embedding_attempts, 0) + 1,
          embedding_next_retry_at = datetime('now', @retry)
      WHERE rowid = @rowid AND id = @id AND embedding_revision = @revision
        AND (embedding_state IS NOT 'ready' OR embedding_model IS NOT @model
          OR embedding_updated_at IS NULL OR julianday(embedding_updated_at) < julianday(updated_at))
    `)

    return this.db.transaction(() => rows.reduce((changed, row) => changed + updateFailure.run({
      ...row, model: this.embeddingModel ?? null, message: error, retry: `+${retryMinutes} minutes`,
    }).changes, 0))()
  }

  private escapeFts5(
    query: string,
    options: { prefix?: boolean; joiner?: ' ' | ' OR ' } = {},
  ): string {
    const suffix = options.prefix ? '*' : ''
    return query
      .split(/\s+/)
      .filter(Boolean)
      .map((word) => `"${word.replace(/"/g, '""')}"${suffix}`)
      .join(options.joiner ?? ' ')
  }

  private keywordSearch(
    query: string,
    limit: number,
    options?: IndexedMemorySearchOptions,
  ): MemoryEntry[] {
    const filter = this.buildSearchFilter('m', options)
    try {
      const match = (expression: string) => this.db.prepare(`
        SELECT m.id, m.content, m.source, m.tags
        FROM memories_fts f
        JOIN memories m ON m.rowid = f.rowid
        WHERE memories_fts MATCH @query
        ${filter.clause}
        ORDER BY rank
        LIMIT @limit
      `).all({
        query: expression,
        limit,
        ...filter.params,
      }) as Array<{
        id: string
        content: string
        source: MemoryEntry['source']
        tags: string | null
      }>

      const exact = this.escapeFts5(query)
      if (exact) {
        const anyTerm = options?.keywordMatch === 'any'
        const fullMatches = anyTerm ? [] : options?.widenWhenEmpty
          ? firstNonEmpty(() => match(exact), () => match(this.escapeFts5(query, { prefix: true }))) : match(exact)
        const partial = anyTerm || options?.widenWhenEmpty && fullMatches.length === 0
        const matched = partial ? match(this.escapeFts5(query, { prefix: true, joiner: ' OR ' })) : fullMatches
        const queryTerms = partial ? keywordTerms(query) : []
        return matched.map(row => {
          const tags = this.parseTags(row.tags)
          return {
            id: row.id, content: row.content, source: row.source, tags,
            score: partial ? this.keywordCoverage(queryTerms, [row.content, ...tags].join(' ')) : 1,
          }
        })
      }
    } catch {
    }

    const rows = this.db.prepare(`
      SELECT id, content, source, tags
      FROM memories m
      WHERE instr(lower(m.content), lower(@query)) > 0
      ${filter.clause}
      LIMIT @limit
    `).all({
      query,
      limit,
      ...filter.params,
    }) as Array<{
      id: string
      content: string
      source: MemoryEntry['source']
      tags: string | null
    }>

    return rows.map((row) => ({
      id: row.id,
      content: row.content,
      source: row.source,
      tags: this.parseTags(row.tags),
      score: 1,
    }))
  }

  private keywordCoverage(queryTerms: string[], content: string): number {
    if (!queryTerms.length) return 0
    const contentTerms = keywordTerms(content)
    const matched = queryTerms.filter(term => contentTerms.some(candidate => candidate.startsWith(term)))
    return matched.length / queryTerms.length
  }

  private async semanticSearch(
    query: string,
    limit: number,
    options?: IndexedMemorySearchOptions,
  ): Promise<MemoryEntry[]> {
    if (!this.isSemanticQueryable() || !this.activeDimensions || !this.embeddingModel) return []

    let queryEmbedding: number[]
    try {
      const embeddings = await this.embedTexts([query])
      queryEmbedding = embeddings[0]
      this.validateEmbedding(queryEmbedding)
      if (queryEmbedding.length !== this.activeDimensions) {
        throw new Error(`Query embedding dimension mismatch: expected ${this.activeDimensions}, received ${queryEmbedding.length}`)
      }
    } catch (error) {
      this.writeState({
        status: 'degraded',
        lastError: this.toErrorMessage(error),
      })
      return []
    }

    const filter = this.buildSearchFilter('m', options)
    const vector = new Float32Array(queryEmbedding)
    const model = this.embeddingModel
    try {
      const readVersion = this.db.prepare("SELECT data_version || ':' || total_changes() FROM pragma_data_version").pluck()
      const version = readVersion.get()
      const needsEligibleRanking = options?.scopeTags !== undefined || options?.tags?.length
        || options?.excludeTags?.length || options?.sources?.length || options?.documentId || options?.linkedDocumentOnly
        || options?.excludeArchived || options?.excludeSuperseded || options?.excludeInternalAppIndex || options?.excludeIds?.length
        || options?.createdAfter || options?.createdBefore || options?.asOf
        || this.db.prepare(`SELECT 1 FROM memories WHERE
          json_extract(metadata, '$.memory.validFrom') IS NOT NULL OR
          json_extract(metadata, '$.memory.validUntil') IS NOT NULL OR
          json_extract(metadata, '$.memory.status') != 'active' LIMIT 1`).get()
      let matches: VectorSearchMatch[]
      if (needsEligibleRanking) {
        const scan = this.rankCachedEmbeddings(vector, model, limit, filter)
        let page = scan.next()
        while (!page.done) {
          await new Promise<void>(resolve => setImmediate(resolve))
          page = scan.next()
        }
        matches = page.value
      } else {
        matches = await this.vectorBackend.search(vector, limit, model)
      }

      const results = this.hydrateSemanticMatches(matches, vector, model, filter, options?.minScore)
      if (version === readVersion.get()) return results

      return this.db.transaction(() => {
        const scan = this.rankCachedEmbeddings(vector, model, limit, filter)
        let page = scan.next()
        while (!page.done) page = scan.next()
        return this.hydrateSemanticMatches(page.value, vector, model, filter, options?.minScore)
      })()
    } catch (error) {
      this.writeState({
        status: 'degraded',
        lastError: this.toErrorMessage(error),
      })
      return []
    }
  }

  private *rankCachedEmbeddings(
    vector: Float32Array,
    model: string,
    limit: number,
    filter: ReturnType<typeof buildMemorySearchFilter>,
  ): Generator<void, VectorSearchMatch[]> {
    const pageSize = 256
    const statement = this.db.prepare(`
      SELECT m.rowid, m.embedding FROM memories m
      WHERE m.rowid > @cursor AND m.embedding IS NOT NULL AND m.embedding_model = @model
        AND m.embedding_state = 'ready' ${filter.clause}
      ORDER BY m.rowid LIMIT @pageSize
    `)
    const matches: VectorSearchMatch[] = []
    let cursor = 0
    for (;;) {
      const rows = statement.all({ ...filter.params, model, cursor, pageSize }) as Array<{ rowid: number; embedding: Uint8Array }>
      for (const row of rows) {
        const embedding = blobToFloat32Array(row.embedding)
        if (embedding.length !== vector.length) continue
        const distance = cosineDistance(vector, embedding)
        if (distance < 1) matches.push({ memoryRowid: row.rowid, distance })
      }
      matches.sort((a, b) => a.distance - b.distance)
      matches.splice(limit)
      if (rows.length < pageSize) return matches
      cursor = rows[rows.length - 1].rowid
      yield
    }
  }

  private hydrateSemanticMatches(
    matches: VectorSearchMatch[],
    vector: Float32Array,
    model: string,
    filter: ReturnType<typeof buildMemorySearchFilter>,
    minScore?: number,
  ): MemoryEntry[] {
    if (!matches.length) return []
    const rows = this.db.prepare(`
      SELECT m.id, m.content, m.source, m.tags, m.embedding, m.memory_revision
      FROM json_each(@rowids) ranked JOIN memories m ON m.rowid = ranked.value
      WHERE m.embedding_state = 'ready' AND m.embedding_model = @model
      ${filter.clause}
      ORDER BY ranked.key
    `).all({
      ...filter.params, model, rowids: JSON.stringify(matches.map(match => match.memoryRowid)),
    }) as Array<{
      id: string
      content: string
      source: MemoryEntry['source']
      tags: string | null
      embedding: Uint8Array | null
      memory_revision: string
    }>

    return rows.flatMap(row => {
      if (row.embedding?.byteLength !== vector.byteLength) return []
      const distance = cosineDistance(vector, blobToFloat32Array(row.embedding))
      if (!Number.isFinite(distance)) return []
      const score = Math.max(0, Math.min(1, 1 - distance))
      if (minScore !== undefined && score < minScore) return []
      return [{
        id: row.id, content: row.content, source: row.source, tags: this.parseTags(row.tags),
        score, revision: row.memory_revision,
      }]
    })
  }

  private mergeHybridResults(
    semantic: MemoryEntry[],
    keyword: MemoryEntry[],
    limit: number,
  ): MemoryEntry[] {
    const merged = new Map<string, { entry: MemoryEntry; rank: number }>()

    const applyRanking = (results: MemoryEntry[]) => {
      for (const [index, result] of results.entries()) {
        const rank = 1 / (RRF_K + index + 1)
        const existing = merged.get(result.id)
        if (existing) {
          existing.entry = { ...existing.entry, score: Math.max(existing.entry.score ?? 0, result.score ?? 0) }
          existing.rank += rank
        } else {
          merged.set(result.id, { entry: result, rank })
        }
      }
    }

    applyRanking(semantic)
    applyRanking(keyword)

    return Array.from(merged.values())
      .sort((left, right) => right.rank - left.rank)
      .slice(0, limit)
      .map(({ entry }) => entry)
  }

  private applyTagFilter(
    results: MemoryEntry[],
    options?: SemanticSearchOptions,
  ): MemoryEntry[] {
    const requireTags = options?.tags
    const excludeTags = options?.excludeTags
    const logic = options?.tagsLogic ?? 'and'
    if (!requireTags?.length && !excludeTags?.length) return results
    return results.filter((result) => {
      if (requireTags?.length) {
        const matched = logic === 'or'
          ? requireTags.some((tag) => result.tags.includes(tag))
          : requireTags.every((tag) => result.tags.includes(tag))
        if (!matched) return false
      }
      if (excludeTags?.length && excludeTags.some((tag) => result.tags.includes(tag))) {
        return false
      }
      return true
    })
  }

  private buildSearchFilter(
    alias: string,
    options?: IndexedMemorySearchOptions,
  ): { clause: string; params: Record<string, unknown> } {
    const memoryFilter = buildMemorySearchFilter(alias, options)
    const conditions: string[] = []
    const params: Record<string, unknown> = { ...memoryFilter.params }

    if (options?.sources?.length) {
      const placeholders = options.sources.map((source, index) => {
        const key = `source_${index}`
        params[key] = source
        return `@${key}`
      })
      conditions.push(`${alias}.source IN (${placeholders.join(', ')})`)
    }

    if (options?.documentId) {
      params.documentId = options.documentId
      conditions.push(`${alias}.document_id = @documentId`)
    }
    if (options?.linkedDocumentOnly) {
      conditions.push(`EXISTS (SELECT 1 FROM memory_documents doc
        WHERE doc.id = ${alias}.document_id AND length(doc.title) > 0)`)
    }

    if (options?.createdAfter) {
      params.createdAfter = options.createdAfter
      conditions.push(`${alias}.created_at >= @createdAfter`)
    }

    if (options?.createdBefore) {
      params.createdBefore = options.createdBefore
      conditions.push(`${alias}.created_at <= @createdBefore`)
    }

    return {
      clause: `${memoryFilter.clause} ${conditions.length > 0 ? ` AND ${conditions.join(' AND ')}` : ''}`,
      params,
    }
  }

  subscribeAudit(listener: (entry: MemoryAuditEntry) => void): () => void {
    this.auditSubscribers.add(listener)
    return () => {
      this.auditSubscribers.delete(listener)
    }
  }

  private auditSubscribers = new Set<(entry: MemoryAuditEntry) => void>()

  private recordAuditSync(input: MemoryAuditRecordInput, publish = true): MemoryAuditEntry {
    const id = randomUUID()
    const createdAt = new Date().toISOString()
    const before = input.before ? this.normalizeMemorySnapshot(input.before) : undefined
    const after = input.after ? this.normalizeMemorySnapshot(input.after) : undefined

    this.db.prepare(`
      INSERT INTO memory_audit (
        id,
        memory_id,
        action,
        actor,
        reason,
        before_json,
        after_json,
        created_at
      )
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run(
      id,
      input.memoryId,
      input.action,
      input.actor,
      input.reason ?? null,
      before ? JSON.stringify(before) : null,
      after ? JSON.stringify(after) : null,
      createdAt,
    )

    const entry: MemoryAuditEntry = {
      id,
      memoryId: input.memoryId,
      action: input.action,
      actor: input.actor,
      reason: input.reason,
      before,
      after,
      createdAt,
    }
    if (publish) this.publishMemoryAudit(entry)
    return entry
  }

  private publishMemoryAudit(entry: MemoryAuditEntry): void {
    if (this.auditSubscribers.size > 0) {
      for (const listener of Array.from(this.auditSubscribers)) {
        try {
          listener(entry)
        } catch {
        }
      }
    }
  }

  private mapAuditRow(row: MemoryAuditRow): MemoryAuditEntry {
    return {
      id: row.id,
      memoryId: row.memory_id,
      action: row.action,
      actor: row.actor,
      reason: row.reason ?? undefined,
      before: this.parseMemorySnapshot(row.before_json),
      after: this.parseMemorySnapshot(row.after_json),
      createdAt: row.created_at,
    }
  }

  private mapMemorySnapshotRow(row: MemorySnapshotRow): MemoryAuditSnapshot {
    return this.normalizeMemorySnapshot({
      id: row.id,
      content: row.content,
      source: row.source,
      tags: this.parseTags(row.tags),
    })
  }

  private normalizeMemorySnapshot(entry: MemoryAuditSnapshot): MemoryAuditSnapshot {
    const evidence = memoryEvidenceSchema.safeParse(entry.evidence)
    return {
      ...(evidence.success ? { evidence: evidence.data } : {}),
      id: entry.id,
      content: entry.content,
      source: entry.source,
      tags: entry.tags ?? [],
    }
  }

  private parseMemorySnapshot(raw: string | null | undefined): MemoryAuditSnapshot | undefined {
    if (!raw) return undefined
    try {
      const parsed = JSON.parse(raw) as Partial<MemoryAuditSnapshot>
      if (
        typeof parsed.id === 'string'
        && typeof parsed.content === 'string'
        && typeof parsed.source === 'string'
        && Array.isArray(parsed.tags)
      ) {
        return {
          ...(memoryEvidenceSchema.safeParse(parsed.evidence).success ? { evidence: parsed.evidence } : {}),
          id: parsed.id,
          content: parsed.content,
          source: parsed.source as MemoryEntry['source'],
          tags: parsed.tags.filter((tag): tag is string => typeof tag === 'string'),
        }
      }
    } catch {
      return undefined
    }
    return undefined
  }

  private mapDocumentRow(row: DocumentRow, includeRevision = false): MemoryDocument {
    return {
      id: row.id,
      ...(includeRevision && row.recall_revision ? { revision: row.recall_revision } : {}),
      title: row.title,
      path: row.path ?? undefined,
      mimeType: row.mime_type ?? undefined,
      sourceFileId: row.source_file_id ?? undefined,
      tags: this.parseTags(row.tags),
      chunkCount: row.chunk_count,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    }
  }

  private mapDocumentChunkRow(
    row: DocumentChunkRow,
    score?: number,
    query = '',
  ): MemoryDocumentChunk {
    return enrichDocumentChunk({
      id: row.id,
      content: row.content,
      source: 'document',
      tags: this.parseTags(row.tags),
      score,
      documentId: row.document_id,
      documentTitle: row.document_title,
      documentPath: row.path ?? undefined,
      mimeType: row.mime_type ?? undefined,
      sourceFileId: row.source_file_id ?? undefined,
      chunkIndex: row.chunk_index,
      chunkCount: row.chunk_count,
      startOffset: row.chunk_start,
      endOffset: row.chunk_end,
      chunkTitle: row.chunk_title ?? undefined,
    }, query)
  }

  private mapGraphNodeRow(row: MemoryGraphNodeRow): MemoryGraphNode {
    const kind = this.normalizeGraphNodeKind(row.kind)
    return {
      id: row.id,
      label: row.label,
      kind,
      aliases: this.parseStringList(row.aliases),
      tags: this.parseStringList(row.tags),
      evidenceMemoryIds: this.parseStringList(row.evidence_memory_ids),
      confidence: this.clampGraphConfidence(row.confidence),
      createdAt: row.created_at,
      updatedAt: row.updated_at,
      lastSeenAt: row.last_seen_at,
    }
  }

  private mapGraphEdgeRow(row: MemoryGraphEdgeRow): MemoryGraphEdge {
    return {
      id: row.id,
      fromNodeId: row.from_node_id,
      toNodeId: row.to_node_id,
      relation: row.relation,
      tags: this.parseStringList(row.tags),
      evidenceMemoryIds: this.parseStringList(row.evidence_memory_ids),
      confidence: this.clampGraphConfidence(row.confidence),
      createdAt: row.created_at,
      updatedAt: row.updated_at,
      lastSeenAt: row.last_seen_at,
    }
  }

  private getEvidenceMemories(ids: string[]): MemoryGraphEvidenceEntry[] {
    if (ids.length === 0) return []
    const params: Record<string, unknown> = {}
    const placeholders = ids.map((id, index) => {
      const key = `id_${index}`
      params[key] = id
      return `@${key}`
    }).join(', ')
    const rows = this.db.prepare(`
      SELECT id, content, source, tags
      FROM memories
      WHERE id IN (${placeholders})
    `).all(params) as Array<{
      id: string
      content: string
      source: MemoryEntry['source']
      tags: string | null
    }>
    const byId = new Map(rows.map((row) => [row.id, row]))
    return this.withEvidence(ids.flatMap((id) => {
      const row = byId.get(id)
      if (!row) return []
      return [{
        id: row.id,
        content: row.content,
        source: row.source,
        tags: this.parseTags(row.tags),
      }]
    }))
  }

  private getEvidenceStats(ids: string[], at?: number): MemoryGraphEvidenceStats {
    const evidenceIds = this.mergeGraphStringLists(ids)
    if (evidenceIds.length === 0) {
      return { evidenceIds: [], activeIds: [], inactiveIds: [], missingIds: [] }
    }
    const existing = this.db.prepare('SELECT id FROM memories WHERE id IN (SELECT value FROM json_each(?))')
      .all(JSON.stringify(evidenceIds)) as Array<{ id: string }>
    const existingIds = new Set(existing.map(row => row.id))
    const currentIds = this.currentGraphEvidenceIds(evidenceIds, at)
    const activeIds: string[] = []
    const inactiveIds: string[] = []
    const missingIds: string[] = []

    for (const id of evidenceIds) {
      if (!existingIds.has(id)) missingIds.push(id)
      else if (currentIds.has(id)) activeIds.push(id)
      else inactiveIds.push(id)
    }

    return { evidenceIds, activeIds, inactiveIds, missingIds }
  }

  private hasActiveEvidence(ids: string[]): boolean {
    if (ids.length === 0) return false
    return this.getEvidenceStats(ids).activeIds.length > 0
  }

  private currentGraphEvidenceIds(ids: string[], at = Date.now()): Set<string> {
    const filter = buildMemorySearchFilter('m', {
      asOf: new Date(at).toISOString(), excludeArchived: true, excludeSuperseded: true,
    })
    const rows = this.db.prepare(`SELECT m.id FROM memories m
      WHERE m.id IN (SELECT value FROM json_each(@ids)) ${filter.clause}`)
      .all({ ids: JSON.stringify(ids), ...filter.params }) as Array<{ id: string }>
    return new Set(rows.map(row => row.id))
  }

  private buildGraphWikiPageQuality(
    node: MemoryGraphNode,
    relationships: MemoryGraphWikiPage['relationships'],
    at?: number,
  ): MemoryGraphWikiPage['quality'] {
    const evidenceStats = this.getEvidenceStats(this.mergeGraphStringLists(
      node.evidenceMemoryIds,
      ...relationships.map((relationship) => relationship.edge.evidenceMemoryIds),
    ), at)
    const confidences = [node.confidence, ...relationships.map((relationship) => relationship.edge.confidence)]
    const confidence = confidences.reduce((sum, value) => sum + value, 0) / Math.max(1, confidences.length)
    const contradictionCount = relationships.filter((relationship) =>
      this.isContradictionEdge(relationship.edge),
    ).length
    const staleRelationshipCount = relationships.filter((relationship) =>
      this.isGraphEntryStale(relationship.edge.lastSeenAt, GRAPH_STALE_AFTER_DAYS),
    ).length
    const signals: MemoryGraphQualitySignal[] = []

    if (node.confidence < GRAPH_LOW_CONFIDENCE_THRESHOLD) {
      signals.push({
        code: 'low_confidence',
        severity: 'warning',
        subjectType: 'node',
        subjectId: node.id,
        message: `Graph page root "${node.label}" has low confidence ${node.confidence.toFixed(2)}.`,
      })
    }
    if (evidenceStats.activeIds.length === 0) {
      signals.push({
        code: 'thin_evidence',
        severity: 'critical',
        subjectType: 'page',
        subjectId: node.id,
        message: `Graph page "${node.label}" has no active evidence memories.`,
        evidenceMemoryIds: evidenceStats.evidenceIds,
      })
    }
    if (evidenceStats.missingIds.length > 0) {
      signals.push({
        code: 'missing_evidence',
        severity: 'warning',
        subjectType: 'page',
        subjectId: node.id,
        message: `Graph page "${node.label}" references ${evidenceStats.missingIds.length} missing evidence memories.`,
        evidenceMemoryIds: evidenceStats.missingIds,
      })
    }
    if (evidenceStats.inactiveIds.length > 0) {
      signals.push({
        code: 'inactive_evidence',
        severity: 'info',
        subjectType: 'page',
        subjectId: node.id,
        message: `Graph page "${node.label}" cites ${evidenceStats.inactiveIds.length} archived or superseded evidence memories.`,
        evidenceMemoryIds: evidenceStats.inactiveIds,
      })
    }
    if (contradictionCount > 0) {
      signals.push({
        code: 'contradiction',
        severity: 'warning',
        subjectType: 'page',
        subjectId: node.id,
        message: `Graph page "${node.label}" includes ${contradictionCount} contradiction relationship(s).`,
      })
    }
    if (this.isGraphEntryStale(node.lastSeenAt, GRAPH_STALE_AFTER_DAYS)) {
      signals.push({
        code: 'stale',
        severity: 'info',
        subjectType: 'node',
        subjectId: node.id,
        message: `Graph page root "${node.label}" has not been seen for at least ${GRAPH_STALE_AFTER_DAYS} days.`,
      })
    }

    const evidenceScore = evidenceStats.activeIds.length === 0
      ? 0
      : Math.min(1, evidenceStats.activeIds.length / 3)
    const stalePenalty = staleRelationshipCount > 0 ? Math.min(0.2, staleRelationshipCount * 0.04) : 0
    const contradictionPenalty = Math.min(0.25, contradictionCount * 0.08)
    const missingPenalty = Math.min(0.2, evidenceStats.missingIds.length * 0.05)
    const inactivePenalty = Math.min(0.1, evidenceStats.inactiveIds.length * 0.03)
    const score = this.clampGraphConfidence(
      confidence * 0.55
        + evidenceScore * 0.35
        + 0.1
        - stalePenalty
        - contradictionPenalty
        - missingPenalty
        - inactivePenalty,
    )

    return {
      score,
      confidence,
      evidenceCount: evidenceStats.evidenceIds.length,
      activeEvidenceCount: evidenceStats.activeIds.length,
      inactiveEvidenceCount: evidenceStats.inactiveIds.length,
      missingEvidenceCount: evidenceStats.missingIds.length,
      relationshipCount: relationships.length,
      contradictionCount,
      staleRelationshipCount,
      signals,
    }
  }

  private buildGraphRepairProposals(report: MemoryGraphQualityReport): MemoryGraphRepairProposal[] {
    type SignalGroup = {
      subjectType: MemoryGraphRepairProposal['subjectType']
      subjectId?: string
      signals: MemoryGraphQualitySignal[]
    }

    const groups = new Map<string, SignalGroup>()
    for (const signal of report.signals) {
      const key = `${signal.subjectType}:${signal.subjectId ?? signal.message}`
      const existing = groups.get(key)
      if (existing) {
        existing.signals.push(signal)
      } else {
        groups.set(key, {
          subjectType: signal.subjectType,
          subjectId: signal.subjectId,
          signals: [signal],
        })
      }
    }

    return [...groups.values()]
      .map((group, index) => this.buildGraphRepairProposal(group, index))
      .sort((left, right) =>
        graphSeverityRank(right.severity) - graphSeverityRank(left.severity)
        || Number(right.safeToApply) - Number(left.safeToApply)
        || left.id.localeCompare(right.id),
      )
  }

  private buildGraphRepairProposal(
    group: {
      subjectType: MemoryGraphRepairProposal['subjectType']
      subjectId?: string
      signals: MemoryGraphQualitySignal[]
    },
    index: number,
  ): MemoryGraphRepairProposal {
    const codes = this.mergeGraphStringLists(
      group.signals.map((signal) => signal.code),
    ) as MemoryGraphRepairProposal['signalCodes']
    const evidenceMemoryIds = this.mergeGraphStringLists(
      ...group.signals.map((signal) => signal.evidenceMemoryIds ?? []),
    )
    const severity = group.signals
      .map((signal) => signal.severity)
      .sort((left, right) => graphSeverityRank(right) - graphSeverityRank(left))[0] ?? 'info'
    const has = (code: MemoryGraphQualitySignal['code']) => codes.includes(code)
    const safePrune = (group.subjectType === 'edge' && has('thin_evidence'))
      || (group.subjectType === 'node' && has('orphan'))
    const action: MemoryGraphRepairAction = safePrune
      ? 'prune_unbacked_graph_entry'
      : has('contradiction')
        ? 'review_contradiction'
        : has('missing_evidence') || has('inactive_evidence') || has('thin_evidence')
          ? 'relink_or_add_evidence'
          : 'refresh_graph_entry'
    const safeToApply = action === 'prune_unbacked_graph_entry'
    const subject = group.subjectId
      ? `${group.subjectType} ${group.subjectId}`
      : group.subjectType

    return {
      id: `graph-repair:${group.subjectType}:${group.subjectId ?? index}:${codes.join('+')}`,
      action,
      subjectType: group.subjectType,
      subjectId: group.subjectId,
      severity,
      safeToApply,
      reason: graphRepairReason(action, subject, codes),
      signalCodes: codes,
      evidenceMemoryIds,
    }
  }

  private getGraphNodeDegree(nodeId: string): number {
    const row = this.db.prepare(`
      SELECT COUNT(*) AS count
      FROM memory_graph_edges
      WHERE from_node_id = ? OR to_node_id = ?
    `).get(nodeId, nodeId) as { count: number } | undefined
    return row?.count ?? 0
  }

  private isContradictionEdge(edge: MemoryGraphEdge): boolean {
    const relation = edge.relation.toLowerCase()
    return relation === 'contradicts'
      || relation === 'conflicts_with'
      || edge.tags.some((tag) => {
        const lower = tag.toLowerCase()
        return lower === 'contradiction' || lower === 'conflict'
      })
  }

  private isGraphEntryStale(value: string, staleAfterDays: number): boolean {
    const timestamp = Date.parse(value)
    if (!Number.isFinite(timestamp)) return false
    const ageMs = Date.now() - timestamp
    return ageMs > staleAfterDays * 24 * 60 * 60 * 1000
  }

  private memoryGraphNodeId(kind: string, label: string): string {
    return `kg-node:${createHash('sha256')
      .update(`${kind}:${label.toLowerCase()}`)
      .digest('hex')
      .slice(0, 24)}`
  }

  private memoryGraphEdgeId(fromNodeId: string, relation: string, toNodeId: string): string {
    return `kg-edge:${createHash('sha256')
      .update(`${fromNodeId}:${relation}:${toNodeId}`)
      .digest('hex')
      .slice(0, 24)}`
  }

  private normalizeGraphLabel(value: unknown): string {
    if (typeof value !== 'string') return ''
    return value.replace(/\s+/g, ' ').trim().slice(0, 180)
  }

  private normalizeGraphRelation(value: unknown): string {
    if (typeof value !== 'string') return 'related_to'
    const normalized = value
      .trim()
      .toLowerCase()
      .replace(/[\s-]+/g, '_')
      .replace(/[^\p{L}\p{N}_:.]+/gu, '_')
      .replace(/_+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 80)
    return normalized || 'related_to'
  }

  private normalizeGraphNodeKind(value: unknown): MemoryGraphNode['kind'] {
    if (typeof value !== 'string') return 'other'
    const normalized = value.trim().toLowerCase()
    return (MEMORY_GRAPH_NODE_KINDS as readonly string[]).includes(normalized)
      ? normalized as MemoryGraphNode['kind']
      : 'other'
  }

  private normalizeGraphStringList(values: unknown, maxItems: number, maxLength: number): string[] {
    if (!Array.isArray(values)) return []
    const out: string[] = []
    const seen = new Set<string>()
    for (const value of values) {
      if (typeof value !== 'string') continue
      const normalized = value.replace(/\s+/g, ' ').trim().slice(0, maxLength)
      const key = normalized.toLowerCase()
      if (!key || seen.has(key)) continue
      seen.add(key)
      out.push(normalized)
      if (out.length >= maxItems) break
    }
    return out
  }

  private mergeGraphStringLists(...lists: string[][]): string[] {
    const out: string[] = []
    const seen = new Set<string>()
    for (const list of lists) {
      for (const value of list) {
        const normalized = value.replace(/\s+/g, ' ').trim()
        const key = normalized.toLowerCase()
        if (!key || seen.has(key)) continue
        seen.add(key)
        out.push(normalized)
      }
    }
    return out
  }

  private parseStringList(raw: string | null | undefined): string[] {
    try {
      const parsed = JSON.parse(raw || '[]')
      return Array.isArray(parsed)
        ? parsed.filter((value): value is string => typeof value === 'string')
        : []
    } catch {
      return []
    }
  }

  private clampGraphConfidence(value: unknown): number {
    const numeric = typeof value === 'number' ? value : Number(value)
    if (!Number.isFinite(numeric)) return 0.5
    return Math.max(0, Math.min(1, numeric))
  }

  private clampGraphLimit(value: unknown, fallback: number, max = 100): number {
    const numeric = typeof value === 'number' ? value : Number(value)
    if (!Number.isFinite(numeric) || numeric <= 0) return fallback
    return Math.max(1, Math.min(Math.floor(numeric), max))
  }

  private clampGraphQualityThreshold(value: unknown, fallback: number): number {
    const numeric = typeof value === 'number' ? value : Number(value)
    if (!Number.isFinite(numeric)) return fallback
    return Math.max(0, Math.min(1, numeric))
  }

  private clampGraphDays(value: unknown, fallback: number): number {
    const numeric = typeof value === 'number' ? value : Number(value)
    if (!Number.isFinite(numeric) || numeric <= 0) return fallback
    return Math.max(1, Math.min(Math.floor(numeric), 3650))
  }

  private parseTags(raw: string | null | undefined): string[] {
    try {
      const parsed = JSON.parse(raw || '[]')
      return Array.isArray(parsed)
        ? parsed.filter((tag): tag is string => typeof tag === 'string')
        : []
    } catch {
      return []
    }
  }

  private toErrorMessage(error: unknown): string {
    return error instanceof Error ? error.message : String(error)
  }
}

function orderMemoryBackupEntries(entries: MemoryBackupEntry[]) {
  const byId = new Map(entries.map((entry, index) => [entry.id, index]))
  const dependents = new Map<number, number[]>()
  const pending = entries.map((entry, index) => {
    const sourceIndices = new Set((memoryBackupBindingsSchema.safeParse(entry.sourceBindings).data ?? [])
      .map(reference => byId.get(reference.id)).filter(source => source !== undefined))
    for (const source of sourceIndices) {
      if (!dependents.has(source)) dependents.set(source, [])
      dependents.get(source)!.push(index)
    }
    return sourceIndices.size
  })
  const ready = pending.flatMap((count, index) => count ? [] : [index])
  for (const index of ready) {
    for (const dependent of dependents.get(index) ?? []) {
      const remaining = pending[dependent]! - 1
      pending[dependent] = remaining
      if (!remaining) ready.push(dependent)
    }
  }
  return {
    ordered: ready.map(index => entries[index]!),
    stranded: entries.filter((_entry, index) => pending[index]! > 0),
  }
}

function graphSeverityRank(severity: MemoryGraphQualitySignal['severity']): number {
  if (severity === 'critical') return 3
  if (severity === 'warning') return 2
  return 1
}

function graphRepairReason(
  action: MemoryGraphRepairAction,
  subject: string,
  signalCodes: readonly string[],
): string {
  const signalText = signalCodes.join(', ')
  switch (action) {
    case 'prune_unbacked_graph_entry':
      return `Prune ${subject} because graph quality signals show no active backing evidence (${signalText}).`
    case 'review_contradiction':
      return `Review ${subject} with its cited memories before deciding which fact supersedes the other (${signalText}).`
    case 'relink_or_add_evidence':
      return `Relink ${subject} to active evidence or add a fresh memory before trusting this graph fact (${signalText}).`
    case 'refresh_graph_entry':
      return `Refresh ${subject} from recent evidence before relying on it (${signalText}).`
  }
}

function manualMergeFingerprint(input: ManualMemoryMergeDraft): string {
  return createHash('sha256').update(JSON.stringify([
    input.sessionId,
    [...new Set(input.scopeTags.map(tag => tag.toLowerCase()))].sort(),
    input.winnerId,
    input.content,
    input.tags,
    input.expected.map(({ id, revision }) => [id, revision]),
  ])).digest('hex')
}

function tagsEqual(left: string[], right: string[]): boolean {
  if (left.length !== right.length) return false
  return left.every((tag, index) => tag === right[index])
}
