import type {
  IAccessTrackingMemoryStore,
  IDocumentMemoryStore,
  IDreamingMemoryStore,
  ISessionStore,
  IListRecentWithTimestampsStore,
  IPinningMemoryStore,
  ISubscribableMemoryStore,
  MemoryDocument,
  MemoryDocumentChunk,
  MemoryEntry,
  MemoryRecallSnapshot,
  SemanticSearchOptions,
} from '@sepilotd/core'

export type MemoryVectorBackendKind =
  | 'sqlite-vec'
  | 'sqlite-scan'
  | 'qdrant'
  | 'opensearch'
  | 'elasticsearch'
  | 'meilisearch'
  | 'custom-api'

export type MemorySemanticStatus =
  | 'disabled'
  | 'ready'
  | 'backfilling'
  | 'degraded'
  | 'reindex_required'

export interface SemanticIndexRuntimeStatus {
  status: MemorySemanticStatus
  configuredProviderId?: string
  configuredModel?: string
  indexedProviderId?: string
  indexedModel?: string
  dimensions?: number
  pendingCount: number
  failedCount: number
  vecAvailable: boolean
  vectorBackend: MemoryVectorBackendKind
  backendAvailable: boolean
  lastError?: string
}

export type MemoryAuditAction =
  | 'created'
  | 'updated'
  | 'deleted'
  | 'pruned'
  | 'maintenance'

export type MemoryAuditSnapshot = Omit<MemoryEntry, 'score'>

export interface MemoryAuditEntry {
  id: string
  memoryId: string
  action: MemoryAuditAction
  actor: string
  reason?: string
  before?: MemoryAuditSnapshot
  after?: MemoryAuditSnapshot
  createdAt: string
}

export interface MemoryAuditListOptions {
  memoryId?: string
  limit?: number
}

export interface MemoryLifecycleOptions {
  staleAfterDays?: number
  lowImportance?: number
}

export interface MemoryLifecycleStatus {
  totalMemories: number
  conversationMemories: number
  documentMemories: number
  skillMemories: number
  userMemories: number
  staleConversationMemories: number
  lowImportanceConversationMemories: number
  pruneCandidateMemories: number
  pendingEmbeddings: number
  failedEmbeddings: number
  lastAuditAt?: string
}

export interface MemoryAuditRecordInput {
  memoryId: string
  action: MemoryAuditAction
  actor: string
  reason?: string
  before?: MemoryAuditSnapshot
  after?: MemoryAuditSnapshot
}

export interface MemoryDeletionOptions {
  actor: string
  reason?: string
  scopeTags: string[] | undefined
}

export interface MemorySourceRevision {
  id: string
  revision: string
}

export interface MemoryAddOptions {
  sessionId?: string
  sourceRevisions?: readonly MemorySourceRevision[]
}

export type MemoryBackupEntry = Pick<MemoryEntry, 'id' | 'content' | 'source' | 'tags' | 'evidence'> & {
  sourceBindings?: Array<{ id: string; fingerprint: string | null }>
}

export interface MemoryBackupImportOptions {
  conflict: 'skip' | 'replace'
  dryRun: boolean
  scopeTags: string[]
  allowUnscopedReplace?: boolean
}

export interface MemoryBackupImportResult {
  addIds: string[]
  replaceIds: string[]
  skipIds: string[]
  warnings: string[]
}

export interface ManualMemoryMergeDraft {
  expected: readonly MemoryEntry[]
  winnerId: string
  content: string
  tags: string[]
  sessionId: string
  scopeTags: readonly string[]
}

export interface ManualMemoryMergeInput extends ManualMemoryMergeDraft {
  previewId: string
  reason: string
}

export interface MemoryEditInput {
  expected: MemoryEntry
  replacement: Pick<MemoryEntry, 'content' | 'source' | 'tags' | 'evidence'>
  userConfirmedEvidence?: true
  actor: string
  reason?: string
}

export interface MemoryScopeTransferInput {
  from: string
  to: string
  ids?: readonly string[]
  limit?: number
  dryRun: boolean
  reason: string
}

export interface MemoryMaintenanceOptions extends MemoryLifecycleOptions {
  dryRun?: boolean
  actor?: string
  reason?: string
}

export interface MemoryMaintenanceResult {
  dryRun: boolean
  importanceUpdated: number
  pruned: number
  wouldPrune: number
  status: MemoryLifecycleStatus
}

export const MEMORY_GRAPH_NODE_KINDS = [
  'person',
  'project',
  'preference',
  'tool',
  'topic',
  'decision',
  'constraint',
  'fact',
  'place',
  'organization',
  'other',
] as const

export type MemoryGraphNodeKind = typeof MEMORY_GRAPH_NODE_KINDS[number]

export interface MemoryGraphNode {
  id: string
  label: string
  kind: MemoryGraphNodeKind
  aliases: string[]
  tags: string[]
  evidenceMemoryIds: string[]
  confidence: number
  createdAt: string
  updatedAt: string
  lastSeenAt: string
}

export interface MemoryGraphEdge {
  id: string
  fromNodeId: string
  toNodeId: string
  relation: string
  tags: string[]
  evidenceMemoryIds: string[]
  confidence: number
  createdAt: string
  updatedAt: string
  lastSeenAt: string
}

export interface MemoryGraphNodeInput {
  label: string
  kind?: MemoryGraphNodeKind | string
  aliases?: string[]
  tags?: string[]
  evidenceMemoryIds?: string[]
  confidence?: number
}

export interface MemoryGraphEdgeInput {
  fromLabel: string
  fromKind?: MemoryGraphNodeKind | string
  toLabel: string
  toKind?: MemoryGraphNodeKind | string
  relation: string
  tags?: string[]
  evidenceMemoryIds?: string[]
  confidence?: number
}

export interface MemoryGraphUpsertInput {
  nodes?: MemoryGraphNodeInput[]
  edges?: MemoryGraphEdgeInput[]
}

export interface MemoryGraphSearchResult {
  nodes: MemoryGraphNode[]
  edges: MemoryGraphEdge[]
  recallSources?: MemoryRecallSnapshot[]
}

export interface MemoryGraphNeighbors extends MemoryGraphSearchResult {
  node: MemoryGraphNode | null
}

export interface MemoryGraphStats {
  nodes: number
  edges: number
  lastUpdatedAt?: string
}

export interface MemoryGraphEvidenceEntry {
  evidence?: MemoryEntry['evidence']
  id: string
  content: string
  source: MemoryEntry['source']
  tags: string[]
}

export interface MemoryGraphWikiPageRelationship {
  direction: 'in' | 'out'
  edge: MemoryGraphEdge
  node: MemoryGraphNode
}

export type MemoryGraphQualitySeverity = 'info' | 'warning' | 'critical'

export type MemoryGraphQualitySignalCode =
  | 'low_confidence'
  | 'thin_evidence'
  | 'missing_evidence'
  | 'inactive_evidence'
  | 'contradiction'
  | 'stale'
  | 'orphan'

export interface MemoryGraphQualitySignal {
  code: MemoryGraphQualitySignalCode
  severity: MemoryGraphQualitySeverity
  subjectType: 'page' | 'node' | 'edge'
  subjectId?: string
  message: string
  evidenceMemoryIds?: string[]
}

export interface MemoryGraphWikiPageQuality {
  score: number
  confidence: number
  evidenceCount: number
  activeEvidenceCount: number
  inactiveEvidenceCount: number
  missingEvidenceCount: number
  relationshipCount: number
  contradictionCount: number
  staleRelationshipCount: number
  signals: MemoryGraphQualitySignal[]
}

export interface MemoryGraphWikiPage {
  query?: string
  node: MemoryGraphNode | null
  relationships: MemoryGraphWikiPageRelationship[]
  evidence: MemoryGraphEvidenceEntry[]
  quality?: MemoryGraphWikiPageQuality
  recallEvidence?: Array<readonly [id: string, revision: string | null]>
  recallSources?: MemoryRecallSnapshot[]
}

export interface MemoryGraphMaintenanceResult {
  checkedNodes: number
  checkedEdges: number
  prunedNodes: number
  prunedEdges: number
}

export interface MemoryGraphQualityReport {
  generatedAt: string
  stats: MemoryGraphStats
  scannedNodes: number
  scannedEdges: number
  lowConfidenceNodes: number
  lowConfidenceEdges: number
  thinEvidenceNodes: number
  thinEvidenceEdges: number
  missingEvidenceNodes: number
  missingEvidenceEdges: number
  inactiveEvidenceNodes: number
  inactiveEvidenceEdges: number
  staleNodes: number
  staleEdges: number
  orphanNodes: number
  contradictions: number
  signals: MemoryGraphQualitySignal[]
}

export type MemoryGraphRepairAction =
  | 'prune_unbacked_graph_entry'
  | 'relink_or_add_evidence'
  | 'refresh_graph_entry'
  | 'review_contradiction'

export interface MemoryGraphRepairProposal {
  id: string
  action: MemoryGraphRepairAction
  subjectType: 'node' | 'edge' | 'page'
  subjectId?: string
  severity: MemoryGraphQualitySeverity
  safeToApply: boolean
  reason: string
  signalCodes: MemoryGraphQualitySignalCode[]
  evidenceMemoryIds: string[]
}

export interface MemoryGraphRepairAppliedSummary {
  checkedNodes: number
  checkedEdges: number
  prunedNodes: number
  prunedEdges: number
  skippedUnsafe: number
}

export interface MemoryGraphRepairResult {
  dryRun: boolean
  generatedAt: string
  report: MemoryGraphQualityReport
  proposals: MemoryGraphRepairProposal[]
  applied: MemoryGraphRepairAppliedSummary
}

export type MemoryGraphRepairDecisionAction = 'supersede_memories'

export interface MemoryGraphRepairDecisionInput {
  action?: MemoryGraphRepairDecisionAction
  winnerMemoryId: string
  supersededMemoryIds: string[]
  proposalId?: string
  dryRun?: boolean
  reason?: string
  actor?: string
  scopeTags?: string[]
}

export interface MemoryGraphRepairDecisionUpdate {
  id: string
  beforeTags: string[]
  afterTags: string[]
}

export interface MemoryGraphRepairDecisionSkip {
  id: string
  reason:
    | 'winner_not_found'
    | 'winner_inactive'
    | 'memory_not_found'
    | 'winner_in_superseded_ids'
    | 'already_superseded'
    | 'already_superseded_by_winner'
    | 'no_change'
  message: string
}

export interface MemoryGraphRepairDecisionResult {
  dryRun: boolean
  generatedAt: string
  action: MemoryGraphRepairDecisionAction
  proposalId?: string
  winnerMemoryId: string
  updated: MemoryGraphRepairDecisionUpdate[]
  skipped: MemoryGraphRepairDecisionSkip[]
  maintenance: MemoryGraphMaintenanceResult
}

export interface MemoryGraphStore {
  upsertGraph(input: MemoryGraphUpsertInput, expected?: readonly MemoryEntry[]): Promise<{ nodesUpserted: number; edgesUpserted: number }>
  searchGraph(query: string, options?: { limit?: number; kind?: string; forModel?: boolean }): Promise<MemoryGraphSearchResult>
  getGraphNeighbors(
    nodeId: string,
    options?: { limit?: number; direction?: 'in' | 'out' | 'both'; forModel?: boolean },
  ): Promise<MemoryGraphNeighbors>
  getGraphWikiPage(input: {
    query?: string
    nodeId?: string
    limit?: number
    evidenceLimit?: number
    forModel?: boolean
  }): Promise<MemoryGraphWikiPage>
  getGraphRecallPage?(query: string, options: { limit: number; evidenceLimit: number; asOf?: string }): MemoryGraphWikiPage
  runGraphMaintenance(options?: { pruneMissingEvidence?: boolean }): Promise<MemoryGraphMaintenanceResult>
  inspectGraphQuality(options?: {
    limit?: number
    signalLimit?: number
    lowConfidenceThreshold?: number
    staleAfterDays?: number
  }): Promise<MemoryGraphQualityReport>
  repairGraphQuality(options?: {
    dryRun?: boolean
    limit?: number
    signalLimit?: number
    lowConfidenceThreshold?: number
    staleAfterDays?: number
  }): Promise<MemoryGraphRepairResult>
  applyGraphRepairDecision(input: MemoryGraphRepairDecisionInput): Promise<MemoryGraphRepairDecisionResult>
  getGraphStats(): Promise<MemoryGraphStats>
}

export interface SemanticMemoryStore
  extends IDreamingMemoryStore,
    IDocumentMemoryStore,
    MemoryGraphStore,
    ISubscribableMemoryStore,
    IListRecentWithTimestampsStore,
    IAccessTrackingMemoryStore,
    IPinningMemoryStore {
  add(entry: Omit<MemoryEntry, 'score'>, options?: MemoryAddOptions): Promise<void>
  exportMemoryBackup?(limit: number, options: { scopeTags?: string[]; createdAfter?: string; createdBefore?: string }): MemoryBackupEntry[]
  importMemoryBackup?(entries: MemoryBackupEntry[], options: MemoryBackupImportOptions): Promise<MemoryBackupImportResult>
  listForScope?(scopeTags: string[], options?: { limit?: number; offset?: number; includeInactive?: boolean }): Promise<{ memories: Array<Omit<MemoryEntry, 'score'>>; nextOffset: number | null }>
  searchByTags(tags: string[], options: Pick<SemanticSearchOptions, 'scopeTags' | 'limit'>): Promise<MemoryEntry[]>
  retainCurrentSearchMatches?<T extends MemoryEntry>(entries: T[], options?: SemanticSearchOptions): T[]
  previewForgetOwnedMemory?(scopeTags: string[]): Promise<{ memories: number; documents: number }>
  forgetOwnedMemory?(scopeTags: string[], fileReset?: import('./reset.js').OwnedFileReset): Promise<{ memories: number; documents: number; resetAt: string }>
  delete(id: string): Promise<void>
  delete(id: string, options: MemoryDeletionOptions): Promise<boolean>
  forgetSelectedMemories(ids: string[], scopeTags: string[], options?: { dryRun?: boolean }): Promise<{ selectedIds: string[]; missingIds: string[] }>
  configureFileMemory?(registry: import('./scoped-file-memory.js').ScopedFileMemoryRegistryImpl): Promise<void>
  reconcileInheritedMemoryEvidence?(sessions: ISessionStore): Promise<{ memories: number; journalTurns: number }>

  getDocumentPreview(id: string, limit: number, scopeTags: string[]): {
    document: MemoryDocument
    chunks: MemoryDocumentChunk[]
  } | null
  getStatus(): SemanticIndexRuntimeStatus
  getLifecycleStatus(options?: MemoryLifecycleOptions): Promise<MemoryLifecycleStatus>
  runMaintenance(options?: MemoryMaintenanceOptions): Promise<MemoryMaintenanceResult>
  recordAudit(input: MemoryAuditRecordInput): Promise<MemoryAuditEntry>
  commitMemoryEdit(input: MemoryEditInput): Promise<MemoryEntry | null>
  areCurrentMemorySnapshots(expected: readonly MemoryEntry[]): boolean
  publishIfMemorySnapshotsCurrent(expected: readonly MemoryEntry[], publish: () => void): boolean
  stageManualMemoryMerge(input: ManualMemoryMergeDraft): { previewId: string; expiresAt: string } | null
  commitManualMemoryMerge(input: ManualMemoryMergeInput): Promise<string[] | null>
  listAudit(options?: MemoryAuditListOptions): Promise<MemoryAuditEntry[]>
  deleteBySession(sessionId: string, legacyJournalSources?: readonly import('@sepilotd/core').JournalMemorySource[]): Promise<number>
  deleteScopeMemories(scopeTag: string, options: { dryRun: true } | { dryRun: false; reason: string }): Promise<number>
  transferMemoryScope(input: MemoryScopeTransferInput): Promise<{ matched: number; selected: number; sampleIds: string[] }>
  deleteOlderThan(cutoffIso: string): Promise<number>
  backfill(batchSize?: number): Promise<number>
  reindex(batchSize?: number): Promise<number>
  startBackgroundBackfill(batchSize?: number): void
  startBackgroundReindex(batchSize?: number): boolean
  close(): void
}
