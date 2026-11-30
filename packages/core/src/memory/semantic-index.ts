export interface SemanticSearchOptions {
  scopeTags?: string[]
  asOf?: string
  includeInactive?: boolean
  type?: 'semantic' | 'keyword' | 'hybrid'
  limit?: number
  minScore?: number
  widenWhenEmpty?: boolean
  keywordMatch?: 'any'
  tags?: string[]
  tagsLogic?: 'and' | 'or'
  excludeTags?: string[]
  excludeArchived?: boolean
  excludeSuperseded?: boolean
  excludeInternalAppIndex?: boolean
  excludeIds?: string[]
  sources?: MemoryEntry['source'][]
  documentId?: string
  createdAfter?: string
  createdBefore?: string
  sortBy?: 'score' | 'createdAt' | 'updatedAt'
}

export interface MemoryEvidence {
  subject?: 'user' | 'persona' | 'relationship'
  reality?: 'real' | 'fictional'
  kind: 'semantic' | 'episodic' | 'procedural'
  origin: 'user' | 'observed' | 'inferred'
  observedAt: string
  validFrom?: string
  validUntil?: string
  status: 'active' | 'candidate' | 'retracted'
  sourceIds: string[]
}

export interface MemoryEntry {
  id: string
  content: string
  source: 'conversation' | 'document' | 'skill' | 'user'
  tags: string[]
  score?: number
  evidence?: MemoryEvidence
  createdAt?: string
  updatedAt?: string
  revision?: string
}

export interface MemoryDocument {
  id: string
  revision?: string
  title: string
  path?: string
  mimeType?: string
  sourceFileId?: string
  tags: string[]
  chunkCount: number
  createdAt: string
  updatedAt: string
}

export interface MemoryDocumentChunk extends MemoryEntry {
  documentId: string
  documentTitle: string
  documentPath?: string
  mimeType?: string
  sourceFileId?: string
  chunkIndex: number
  chunkCount: number
  startOffset: number
  endOffset: number
  chunkTitle?: string
  snippet?: string
  citationLabel?: string
}

export interface MemoryContextItem {
  id: string
  kind: 'memory' | 'document'
  source: MemoryEntry['source']
  title: string
  snippet: string
  citationLabel: string
  score?: number
  documentId?: string
  documentTitle?: string
  documentPath?: string
  documentFingerprint?: string
}

export interface MemoryRecallSnapshot {
  id: string
  text: string
  fingerprint: string
  document?: true
  documentMetadata?: true
  pinned?: true
  graph?: { asOf?: string; selection?: { nodeIds: string[]; edgeIds: string[] } }
}

export interface DocumentIngestInput {
  id?: string
  title: string
  content: string
  path?: string
  mimeType?: string
  sourceFileId?: string
  tags?: string[]
}

export interface DocumentSearchOptions extends SemanticSearchOptions {
  documentId?: string
}

export interface DocumentReadOptions {
  includeRevision?: boolean
}

export interface DocumentListOptions extends DocumentReadOptions {
  query?: string
  limit?: number
}

export interface ISemanticIndex {
  getMemoryResetAt?(scopeTags: string[]): Promise<string | null>
  getRetractedSourceIds?(scopeTags: string[]): Promise<string[]>
  add(entry: Omit<MemoryEntry, 'score'>, options?: { sessionId?: string }): Promise<void>
  commitProcedureObservation?(observation: ProcedureObservation): Promise<boolean>
  get(id: string): Promise<MemoryEntry | null>
  search(query: string, options?: SemanticSearchOptions): Promise<MemoryEntry[]>
  retainCurrentRecall?(snapshots: readonly MemoryRecallSnapshot[], options: SemanticSearchOptions): MemoryRecallSnapshot[]
  delete(id: string): Promise<void>
}

export interface ProcedureObservation {
  id: string
  content: string
  tags: string[]
  sessionId: string
  resultIds: string[]
  startedAt: string
  observedAt: string
  outcome: 'success' | 'counterexample'
}

export interface MemoryAuditEvent {
  id: string
  memoryId: string
  action: 'created' | 'updated' | 'deleted' | 'pruned' | 'maintenance'
  actor: string
  reason?: string
  before?: Omit<MemoryEntry, 'score'>
  after?: Omit<MemoryEntry, 'score'>
  createdAt: string
}

export interface ISubscribableMemoryStore {
  subscribeAudit(listener: (entry: MemoryAuditEvent) => void): () => void
}

export interface MemoryRecentListOptions {
  createdAfter?: string
  createdBefore?: string
  sortBy?: 'createdAt' | 'updatedAt'
  filter?: Pick<SemanticSearchOptions, 'scopeTags' | 'excludeArchived' | 'excludeSuperseded' | 'excludeInternalAppIndex'>
  accepts?: (entry: Pick<MemoryEntry, 'id' | 'content' | 'source' | 'tags'>) => boolean
}

export interface IListRecentWithTimestampsStore {
  listRecentWithTimestamps(
    limit: number,
    options?: MemoryRecentListOptions,
  ): Promise<Array<Omit<MemoryEntry, 'score'> & { createdAt: string; updatedAt: string }>>
}

export interface DocumentUpdateInput {
  content?: string
  title?: string
  path?: string
  mimeType?: string
  tags?: string[]
}

export interface DocumentWriteOptions {
  scopeTags?: string[]
  expectedRevision?: string
}

export interface IDocumentMemoryStore {
  ingestDocument(input: DocumentIngestInput, options?: DocumentWriteOptions): Promise<MemoryDocument>
  listDocuments(options?: DocumentListOptions): Promise<MemoryDocument[]>
  getDocument(id: string, options?: DocumentReadOptions): Promise<MemoryDocument | null>
  searchDocuments(query: string, options?: DocumentSearchOptions): Promise<MemoryDocumentChunk[]>
  deleteDocument(id: string, options?: DocumentWriteOptions): Promise<boolean>
  updateDocument(id: string, input: DocumentUpdateInput, options?: DocumentWriteOptions): Promise<MemoryDocument | null>
  listDocumentChunks(documentId: string, limit?: number): Promise<MemoryDocumentChunk[]>
}

export interface MergeMemoriesInput {
  keepId: string
  content: string
  tags?: string[]
  removeIds: string[]
  expected?: readonly MemoryEntry[]
}

export interface MergeMemoriesResult {
  merged: boolean
  removed: string[]
  skippedPinned: string[]
}

export interface IDreamingMemoryStore extends ISemanticIndex {
  isSessionSourceRetired?(sessionId: string): boolean
  recordJournalSource?(owner: string, date: string, source: JournalMemorySource): Promise<void>
  listJournalSources?(owner: string, date: string, limit: number): Promise<JournalMemorySource[]>
  commitJournalPromotion?(entry: MemoryEntry, section: JournalMemorySection, options?: { sessionId?: string }): Promise<boolean>
  commitDocumentRecallPromotion?(input: {
    sessionId: string
    eventId: string
    observedAt: string
    scopeTags: string[]
    readScopeTags: string[]
    previouslyPromoted?: boolean
    item: MemoryContextItem
  }): Promise<boolean>
  listRecent(limit: number, options?: MemoryRecentListOptions): Promise<Array<Omit<MemoryEntry, 'score'>>>
  areCurrentMemorySnapshots?(expected: readonly MemoryEntry[]): boolean
  recalculateImportanceScores(): Promise<number>
  applyMaintenance(input: {
    expected: readonly MemoryEntry[]
    tagUpdates: readonly { id: string; tags: string[]; skipPinned?: boolean }[]
    summary?: MemoryEntry
  }): Promise<string[]>
  mergeMemories(input: MergeMemoriesInput): Promise<MergeMemoriesResult>
  pruneStaleConversationMemories(options?: {
    maxAgeDays?: number
    maxImportance?: number
  }): Promise<number>
}

export interface JournalMemorySource {
  sessionId: string
  userEventId: string
  assistantEventId: string
  completedAt: string
}

export type JournalMemorySection = 'Stable Facts' | 'Preferences' | 'Working Agreements'

export interface MemoryAccessStats {
  accessCount: number
  lastAccessedAt: string | null
}

export interface MemoryAccessHotEntry extends Omit<MemoryEntry, 'score'> {
  accessCount: number
  lastAccessedAt: string | null
}

export interface IAccessTrackingMemoryStore {
  recordAccess(ids: string[]): Promise<void>
  getAccessStats(id: string): Promise<MemoryAccessStats | null>
  listHotMemories(limit: number, options?: Pick<SemanticSearchOptions, 'scopeTags'>): Promise<MemoryAccessHotEntry[]>
}

export interface MemoryPinnedEntry extends Omit<MemoryEntry, 'score'> {
  pinnedAt: string | null
}

export interface MemoryPinnedListOptions {
  scopeTags?: string[]
  includeEvidence?: boolean
  accepts?: MemoryRecentListOptions['accepts']
}

export interface IPinningMemoryStore {
  pin(id: string): Promise<void>
  unpin(id: string): Promise<void>
  isPinned(id: string): Promise<boolean | null>
  listPinned(limit: number, options?: MemoryPinnedListOptions): Promise<MemoryPinnedEntry[]>
}
