import { mkdir, readdir, readFile, rename, rm, unlink, writeFile } from 'node:fs/promises'
import { basename, dirname, join, relative } from 'node:path'
import { createHash, randomUUID } from 'node:crypto'
import { closeSync, constants, fstatSync, lstatSync, mkdirSync, openSync, readdirSync, readFileSync, realpathSync, renameSync } from 'node:fs'
import type { EditCheckpointFile, EditCheckpointSummary } from '@sepilotd/core'
import { createLogger } from '../../logger.js'
import { buildUnifiedDiff } from '../../tools/edit-diff.js'
import { relativePathEscapesRoot } from '../../tools/path-utils.js'
import { commitWorkspaceFileEdit } from '../workspace-mutation/tracker.js'

const log = createLogger('edit-snapshots')

const DEFAULT_MAX_COMMITTED_PER_SESSION = 20

interface FileSnapshot {
  path: string
  hadFileBefore: boolean
  contentBefore: Buffer | null
  guard?: 'pending' | 'confirmed' | 'discontinuous'
  postHash?: string | null
  postParent?: string
}

interface DirectoryParent {
  path: string
  identity: string
}

interface DirectoryMove {
  from: string
  to: string
  fromParent: DirectoryParent
  toParent: DirectoryParent
  identity: string
}

interface CheckpointLocation {
  checkpointId: string
  ordinal?: number
}

interface CheckpointRecord extends CheckpointLocation {
  label: string
  status: 'open' | 'committed' | 'reverted'
  files: Map<string, FileSnapshot>
  moves: DirectoryMove[]
  createdAt: string
  seq: number
  closedAt?: string
  revertedAt?: string
  revertReason?: string
}

interface PersistedManifest extends CheckpointLocation {
  label: string
  status: 'committed'
  createdAt: string
  seq: number
  closedAt?: string
  moves?: DirectoryMove[]
  files: Array<{
    path: string
    hadFileBefore: boolean
    blob: string | null
    preHash?: string | null
    postHash?: string | null
    postParent?: string
  }>
}

interface CheckpointHistory {
  manifests: PersistedManifest[]
  lastGap: number
}

function checkpointLocation(entry: string): CheckpointLocation | undefined {
  const match = /^(?:(\d+)-)?([a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})$/.exec(entry)
  if (!match) return undefined
  const ordinal = Number(match[1])
  return { checkpointId: match[2]!, ordinal: Number.isSafeInteger(ordinal) && ordinal > 0 ? ordinal : undefined }
}

export class RewindConflictError extends Error {
  constructor(readonly paths: string[]) {
    super(`Rewind refused: files changed outside this checkpoint or lack a verified postimage: ${paths.join(', ')}`)
  }
}

function readCurrentContent(path: string): Buffer | null {
  let fd: number | undefined
  try {
    fd = openSync(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0))
    const opened = fstatSync(fd)
    const named = lstatSync(path)
    if (!opened.isFile() || !named.isFile() || opened.dev !== named.dev || opened.ino !== named.ino) {
      throw new Error(`Not the same regular file: ${path}`)
    }
    return readFileSync(fd)
  } catch (error) {
    if (fd === undefined && (error as NodeJS.ErrnoException).code === 'ENOENT') return null
    throw error
  } finally {
    if (fd !== undefined) closeSync(fd)
  }
}

function contentHash(content: Buffer | null): string | null {
  return content === null ? null : createHash('sha256').update(content).digest('hex')
}

function currentHash(path: string): string | null {
  return contentHash(readCurrentContent(path))
}

export interface EditSnapshotStoreOptions {
  persistDir?: string
  maxCommittedPerSession?: number
}

export interface RewindFilesResult {
  checkpoint: EditCheckpointSummary
  restoredFiles: string[]
  incompleteHistory: boolean
}

export interface RewindPreview {
  checkpoint: EditCheckpointSummary
  checkpointIds: string[]
  files: Array<{ path: string; operation: 'restore' | 'remove'; diff?: string; conflict: boolean }>
  moves?: Array<{ from: string; to: string; conflict: boolean }>
  incompleteHistory: boolean
}

export interface EditCheckpointDeltaFile {
  path: string
  status: 'created' | 'modified' | 'deleted' | 'unchanged' | 'conflict'
  bytesBefore: number
  bytesAfter: number
  unifiedDiff?: string
}

function isTextBuffer(content: Buffer | null): boolean {
  return content === null || !content.includes(0)
}

export class EditSnapshotStore {
  private readonly bySession = new Map<string, Map<string, CheckpointRecord>>()
  private readonly persistDir?: string
  private readonly maxCommittedPerSession: number
  private seqCounter = 0
  private pendingPersist: Promise<void> = Promise.resolve()
  private readonly persistFailures = new Map<string, number>()
  private readonly rewinding = new Set<string>()

  constructor(options: EditSnapshotStoreOptions = {}) {
    this.persistDir = options.persistDir
    this.maxCommittedPerSession =
      options.maxCommittedPerSession ?? DEFAULT_MAX_COMMITTED_PER_SESSION
  }

  openCheckpoint(sessionId: string, label: string): string {
    const checkpointId = randomUUID()
    const record: CheckpointRecord = {
      checkpointId,
      label,
      status: 'open',
      files: new Map(),
      moves: [],
      createdAt: new Date().toISOString(),
      seq: this.seqCounter++,
    }
    let bucket = this.bySession.get(sessionId)
    if (!bucket) {
      bucket = new Map()
      this.bySession.set(sessionId, bucket)
    }
    bucket.set(checkpointId, record)
    return checkpointId
  }

  moveDirectory(sessionId: string, checkpointId: string, from: string, to: string): void {
    const record = this.requireOpen(sessionId, checkpointId)
    const identity = directoryIdentity(from)
    if (!identity) throw new RewindConflictError([from])
    const move = { from, to, fromParent: directoryParent(from), toParent: directoryParent(to), identity }
    const files = new Map<string, FileSnapshot>()
    for (const snapshot of record.files.values()) {
      const rebased = fileAfterMove(snapshot, move)
      if (files.has(rebased.path)) throw new RewindConflictError([rebased.path])
      files.set(rebased.path, rebased)
    }
    this.reserveCheckpoint(sessionId, record)
    renameDirectory(move)
    record.files = files
    record.moves.push(move)
  }

  async recordPreEdit(
    sessionId: string,
    checkpointId: string,
    path: string,
  ): Promise<void> {
    const record = this.requireOpen(sessionId, checkpointId)
    if (!record.files.has(path)) {
      const before = await readFile(path).catch((error: NodeJS.ErrnoException) => {
        if (error.code === 'ENOENT') return null
        throw error
      })
      this.reserveCheckpoint(sessionId, record)
      if (!record.files.has(path)) record.files.set(path, { path, hadFileBefore: before !== null, contentBefore: before })
    }
    const existing = record.files.get(path)
    if (existing?.guard) {
      existing.guard = 'discontinuous'
      existing.postHash = undefined
    }
  }

  recordObservedPreEdit(sessionId: string, checkpointId: string, path: string, before: Buffer | null): void {
    const record = this.requireOpen(sessionId, checkpointId)
    this.reserveCheckpoint(sessionId, record)
    const existing = record.files.get(path)
    if (!existing) {
      record.files.set(path, { path, hadFileBefore: before !== null, contentBefore: before, guard: 'pending' })
      return
    }
    const expected = existing.guard ? existing.postHash : contentHash(existing.contentBefore)
    existing.guard = expected === contentHash(before) ? 'pending' : 'discontinuous'
    existing.postHash = undefined
  }

  recordCommittedEdit(
    sessionId: string, checkpointId: string, path: string, after: Buffer | null, parent: string,
  ): void {
    const file = this.requireOpen(sessionId, checkpointId).files.get(path)
    if (file?.guard !== 'pending') return
    if (file.postParent !== undefined && file.postParent !== parent) {
      file.guard = 'discontinuous'
      return
    }
    file.postHash = contentHash(after)
    file.postParent = parent
    file.guard = 'confirmed'
  }

  get(sessionId: string, checkpointId: string): EditCheckpointSummary | undefined {
    const record = this.bySession.get(sessionId)?.get(checkpointId)
    return record ? toSummary(record) : undefined
  }

  async inspectCheckpointDelta(
    sessionId: string,
    checkpointId: string,
  ): Promise<EditCheckpointDeltaFile[]> {
    const record = this.requireOpen(sessionId, checkpointId)
    const deltas: EditCheckpointDeltaFile[] = []
    const moves = [...record.moves].reverse()
    const conflicts = checkDirectoryMoves(moves)
    for (const path of moveEndpoints(moves)) {
      const projected = pathBeforeUndo(path, moves)
      let status: EditCheckpointDeltaFile['status'] = 'conflict'
      if (!conflicts.length) {
        const before = projected && directoryIdentity(projected)
        const after = directoryIdentity(path)
        if (before === after) continue
        status = before ? after ? 'modified' : 'deleted' : 'created'
      }
      deltas.push({
        path, status,
        bytesBefore: 0, bytesAfter: 0,
      })
    }
    for (const snapshot of record.files.values()) {
      let current: Buffer | null = null
      try {
        current = snapshot.guard ? readVerifiedFile(snapshot.path, snapshot) : await readFile(snapshot.path)
      } catch (error) {
        if (error instanceof RewindConflictError) {
          deltas.push({ path: snapshot.path, status: 'conflict', bytesBefore: snapshot.contentBefore?.byteLength ?? 0, bytesAfter: 0 })
          continue
        }
        if ((error as { code?: string }).code !== 'ENOENT') throw error
      }
      const unchanged = snapshot.hadFileBefore
        ? current !== null && snapshot.contentBefore?.equals(current) === true
        : current === null
      const status: EditCheckpointDeltaFile['status'] = unchanged
        ? 'unchanged'
        : !snapshot.hadFileBefore
          ? 'created'
          : current === null
            ? 'deleted'
            : 'modified'
      const unifiedDiff = !unchanged
        && isTextBuffer(snapshot.contentBefore)
        && isTextBuffer(current)
        ? buildUnifiedDiff(
            snapshot.path,
            snapshot.contentBefore?.toString('utf-8') ?? '',
            current?.toString('utf-8') ?? '',
          )
        : undefined
      deltas.push({
        path: snapshot.path,
        status,
        bytesBefore: snapshot.contentBefore?.byteLength ?? 0,
        bytesAfter: current?.byteLength ?? 0,
        ...(unifiedDiff ? { unifiedDiff } : {}),
      })
    }
    return deltas.sort((left, right) => left.path.localeCompare(right.path))
  }

  commitCheckpoint(sessionId: string, checkpointId: string): EditCheckpointSummary {
    const record = this.requireOpen(sessionId, checkpointId)
    for (const file of record.files.values()) {
      if (file.guard) continue
      try {
        file.postHash = currentHash(file.path)
        file.postParent = realpathSync(dirname(file.path))
      } catch { file.postHash = undefined }
    }
    record.status = 'committed'
    record.closedAt = new Date().toISOString()
    const summary = toSummary(record)
    const ordinal = record.ordinal
    if (ordinal !== undefined) {
      this.pendingPersist = this.pendingPersist
        .then(async () => {
          if (record.files.size === 0 && record.moves.length === 0) {
            await this.retireCheckpoint(sessionId, record)
            return
          }
          await this.persistCommitted(sessionId, record)
          await this.pruneSession(sessionId)
        })
        .catch((err) => {
          this.persistFailures.set(sessionId, Math.max(this.persistFailures.get(sessionId) ?? -1, ordinal))
          log.error('failed to persist edit checkpoint', {
            sessionId,
            checkpointId,
            error: err instanceof Error ? err.message : String(err),
          })
        })
        .finally(() => {
          this.bySession.get(sessionId)?.delete(checkpointId)
        })
    } else {
      this.bySession.get(sessionId)?.delete(checkpointId)
    }
    return summary
  }

  async revertCheckpoint(
    sessionId: string,
    checkpointId: string,
    reason: string,
  ): Promise<EditCheckpointSummary> {
    const record = this.requireOpen(sessionId, checkpointId)
    const moves = [...record.moves].reverse()
    assertDirectoryMoves(moves)
    const guarded = [...record.files].filter(([, file]) => file.guard !== undefined)
    const verified = readVerifiedFiles(guarded)
    for (const file of record.files.values()) {
      if (file.guard) await restoreVerifiedFile(file.path, verified.get(file.path) ?? null, file.contentBefore, file.postParent!)
      else await restoreLegacySnapshot(file)
    }
    restoreDirectoryMoves(moves)
    if (record.ordinal !== undefined) await this.retireCheckpoint(sessionId, record)
    record.status = 'reverted'
    record.revertedAt = new Date().toISOString()
    record.revertReason = reason
    record.closedAt = record.revertedAt
    const summary = toSummary(record)
    this.bySession.get(sessionId)?.delete(checkpointId)
    return summary
  }

  async flush(): Promise<void> {
    await this.pendingPersist
  }

  hasPersistFailures(sessionId: string): boolean {
    return (this.persistFailures.get(sessionId) ?? 0) > 0
  }

  async listCheckpoints(sessionId: string): Promise<EditCheckpointSummary[]> {
    const { manifests } = await this.loadHistory(sessionId)
    return manifests.map(manifestToSummary)
  }

  async previewRewind(sessionId: string, checkpointId: string): Promise<RewindPreview> {
    const { manifests, lastGap } = await this.loadHistory(sessionId)
    const index = manifests.findIndex(manifest => manifest.checkpointId === checkpointId)
    if (index < 0) throw new Error(`Edit checkpoint ${checkpointId} not found for session ${sessionId}`)
    const { earliest, latest, disconnected, moves } = await this.collectRewindFiles(sessionId, manifests.slice(index))
    const files: RewindPreview['files'] = []
    let diffBudget = 128_000
    for (const [path, { manifest, file }] of earliest) {
      const expected = latest.get(path)!
      let conflict = true
      let diff: string | undefined
      try {
        if (disconnected.has(path)) throw new RewindConflictError([path])
        const before = readVerifiedFile(path, expected)
        const after = await this.readPreimage(sessionId, manifest, file)
        conflict = false
        if (diffBudget > 0) {
          if (isTextBuffer(before) && isTextBuffer(after)) {
            diff = buildUnifiedDiff(path, before?.toString('utf8') ?? '', after?.toString('utf8') ?? '')
            if (diff && diff.length > diffBudget) diff = `${diff.slice(0, diffBudget)}\n[preview truncated]`
            diffBudget -= diff?.length ?? 0
          }
        }
      } catch { conflict = true }
      files.push({ path, operation: file.hadFileBefore ? 'restore' : 'remove', conflict, ...(diff ? { diff } : {}) })
    }
    const conflicts = new Set(checkDirectoryMoves(moves))
    return {
      checkpoint: manifestToSummary(manifests[index]), checkpointIds: manifests.slice(index).map(manifest => manifest.checkpointId),
      files, incompleteHistory: lastGap >= (manifests[index]!.ordinal ?? 0),
      ...(moves.length ? { moves: moves.map(move => ({ from: move.to, to: move.from, conflict: conflicts.has(move.from) || conflicts.has(move.to) })) } : {}),
    }
  }

  async rewindFiles(
    sessionId: string, checkpointId: string, expectedCheckpointIds?: string[], beforeRestore?: () => Promise<void>,
  ): Promise<RewindFilesResult> {
    if (this.rewinding.has(sessionId)) throw new RewindConflictError(['rewind already in progress'])
    this.rewinding.add(sessionId)
    try { return await this.rewindFilesOnce(sessionId, checkpointId, expectedCheckpointIds, beforeRestore) }
    finally { this.rewinding.delete(sessionId) }
  }

  private async rewindFilesOnce(
    sessionId: string, checkpointId: string, expectedCheckpointIds?: string[], beforeRestore?: () => Promise<void>,
  ): Promise<RewindFilesResult> {
    const { manifests, lastGap } = await this.loadHistory(sessionId)
    const targetIndex = manifests.findIndex((m) => m.checkpointId === checkpointId)
    if (targetIndex === -1) {
      throw new Error(`Edit checkpoint ${checkpointId} not found for session ${sessionId}`)
    }
    const selected = manifests.slice(targetIndex)
    if (expectedCheckpointIds && JSON.stringify(expectedCheckpointIds) !== JSON.stringify(selected.map(manifest => manifest.checkpointId))) {
      throw new RewindConflictError(['checkpoint scope changed since preview'])
    }
    if (lastGap >= (selected[0]!.ordinal ?? 0) || [...(this.bySession.get(sessionId)?.values() ?? [])].some(record => record.status === 'open')) {
      throw new RewindConflictError(['checkpoint history incomplete or edit still active'])
    }
    const { earliest, latest, disconnected, moves } = await this.collectRewindFiles(sessionId, selected)
    if (disconnected.size) throw new RewindConflictError([...disconnected])

    const restoreContents = new Map<string, Buffer | null>()
    for (const [path, { manifest, file }] of earliest) {
      restoreContents.set(path, await this.readPreimage(sessionId, manifest, file))
    }
    assertDirectoryMoves(moves)
    let verified = readVerifiedFiles(latest)
    if (beforeRestore) {
      await beforeRestore()
      assertDirectoryMoves(moves)
      verified = readVerifiedFiles(latest)
    }
    for (const path of earliest.keys()) {
      await restoreVerifiedFile(path, verified.get(path) ?? null, restoreContents.get(path) ?? null, latest.get(path)!.postParent!)
    }
    restoreDirectoryMoves(moves)

    for (const manifest of selected) {
      await this.retireCheckpoint(sessionId, manifest)
    }

    return {
      checkpoint: manifestToSummary(manifests[targetIndex]!),
      restoredFiles: [...new Set([...earliest.keys(), ...moveEndpoints(moves)])].sort(),
      incompleteHistory: false,
    }
  }

  dispose(sessionId: string): void {
    this.bySession.delete(sessionId)
  }

  private requireOpen(sessionId: string, checkpointId: string): CheckpointRecord {
    const record = this.bySession.get(sessionId)?.get(checkpointId)
    if (!record) {
      throw new Error(
        `Edit checkpoint ${checkpointId} not found for session ${sessionId}`,
      )
    }
    if (record.status !== 'open') {
      throw new Error(
        `Edit checkpoint ${checkpointId} is ${record.status}`,
      )
    }
    return record
  }

  private sessionDir(sessionId: string): string {
    if (!this.persistDir) throw new Error('EditSnapshotStore has no persistDir')
    return join(this.persistDir, encodeURIComponent(sessionId), 'checkpoints')
  }

  private checkpointDir(sessionId: string, location: CheckpointLocation): string {
    const key = encodeURIComponent(location.checkpointId)
    return join(this.sessionDir(sessionId), location.ordinal === undefined ? key : `${location.ordinal}-${key}`)
  }

  private reserveCheckpoint(sessionId: string, record: CheckpointRecord): void {
    if (!this.persistDir || record.ordinal !== undefined) return
    const session = this.sessionDir(sessionId)
    mkdirSync(session, { recursive: true })
    let latest = 0
    for (const entry of readdirSync(session)) latest = Math.max(latest, checkpointLocation(entry)?.ordinal ?? 0)
    const ordinal = latest + 1
    if (!Number.isSafeInteger(ordinal)) throw new Error('Edit checkpoint order exhausted')
    mkdirSync(this.checkpointDir(sessionId, { checkpointId: record.checkpointId, ordinal }))
    record.ordinal = ordinal
  }

  private async retireCheckpoint(sessionId: string, location: CheckpointLocation): Promise<void> {
    const dir = this.checkpointDir(sessionId, location)
    const retired = join(dirname(dir), `.retired-${basename(dir)}`)
    await rename(dir, retired)
    try {
      await rm(retired, { recursive: true, force: true })
    } catch (error) {
      log.warn('failed to remove retired edit checkpoint', { sessionId, checkpointId: location.checkpointId, error: String(error) })
    }
  }

  private async persistCommitted(sessionId: string, record: CheckpointRecord): Promise<void> {
    const dir = this.checkpointDir(sessionId, record)
    await mkdir(join(dir, 'blobs'))
    const files: PersistedManifest['files'] = []
    let blobIndex = 0
    for (const snap of record.files.values()) {
      let blob: string | null = null
      if (snap.hadFileBefore && snap.contentBefore) {
        blob = join('blobs', String(blobIndex++))
        await writeFile(join(dir, blob), snap.contentBefore)
      }
      files.push({ path: snap.path, hadFileBefore: snap.hadFileBefore, blob,
        preHash: contentHash(snap.contentBefore), postHash: snap.postHash, postParent: snap.postParent })
    }
    const manifest: PersistedManifest = {
      checkpointId: record.checkpointId,
      label: record.label,
      status: 'committed',
      createdAt: record.createdAt,
      seq: record.seq,
      closedAt: record.closedAt,
      files,
      ...(record.moves.length ? { moves: record.moves } : {}),
    }
    const pendingManifest = join(dir, '.manifest.tmp')
    await writeFile(pendingManifest, JSON.stringify(manifest, null, 2), { encoding: 'utf8', flag: 'wx' })
    await rename(pendingManifest, join(dir, 'manifest.json'))
  }

  private async readPreimage(
    sessionId: string, manifest: PersistedManifest, file: PersistedManifest['files'][number],
  ): Promise<Buffer | null> {
    try {
      if (file.hadFileBefore !== Boolean(file.blob)) throw new RewindConflictError([file.path])
      const bytes = file.blob ? await readFile(join(this.checkpointDir(sessionId, manifest), file.blob)) : null
      if (file.preHash === undefined || contentHash(bytes) === file.preHash) return bytes
    } catch {
    }
    throw new RewindConflictError([file.path])
  }

  private async collectRewindFiles(sessionId: string, manifests: readonly PersistedManifest[]) {
    type File = PersistedManifest['files'][number]
    const earliest = new Map<string, { manifest: PersistedManifest; file: File }>()
    const latest = new Map<string, File>()
    const disconnected = new Set<string>()
    const moves: DirectoryMove[] = []
    for (const manifest of manifests) {
      for (const move of manifest.moves ?? []) {
        const entries = [...earliest].map(([path, first]) => ({
          first, file: fileAfterMove(latest.get(path)!, move), disconnected: disconnected.has(path),
        }))
        earliest.clear()
        latest.clear()
        disconnected.clear()
        for (const entry of entries) {
          const { path } = entry.file
          if (entry.disconnected || latest.has(path)) disconnected.add(path)
          earliest.set(path, entry.first)
          latest.set(path, entry.file)
        }
        moves.push(move)
      }
      for (const file of manifest.files) {
        const previous = latest.get(file.path)
        if (!previous) earliest.set(file.path, { manifest, file })
        else if (!disconnected.has(file.path)) {
          try {
            const preHash = file.preHash === undefined ? contentHash(await this.readPreimage(sessionId, manifest, file)) : file.preHash
            if (previous.postHash !== preHash || previous.postParent !== file.postParent) disconnected.add(file.path)
          } catch {
            disconnected.add(file.path)
          }
        }
        latest.set(file.path, file)
      }
    }
    return { earliest, latest, disconnected, moves: moves.reverse() }
  }

  private async pruneSession(sessionId: string): Promise<void> {
    const { manifests } = await this.loadPersistedHistory(sessionId)
    const excess = manifests.length - this.maxCommittedPerSession
    if (excess <= 0) return
    for (const manifest of manifests.slice(0, excess)) {
      await this.retireCheckpoint(sessionId, manifest)
    }
  }

  private async loadHistory(sessionId: string): Promise<CheckpointHistory> {
    if (!this.persistDir) return { manifests: [], lastGap: -1 }
    await this.flush()
    const history = await this.loadPersistedHistory(sessionId)
    history.lastGap = Math.max(history.lastGap, this.persistFailures.get(sessionId) ?? -1)
    return history
  }

  private async loadPersistedHistory(sessionId: string): Promise<CheckpointHistory> {
    let entries: string[]
    try {
      entries = await readdir(this.sessionDir(sessionId))
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { manifests: [], lastGap: -1 }
      throw error
    }
    const manifests: PersistedManifest[] = []
    let lastGap = -1
    for (const entry of entries) {
      const location = checkpointLocation(entry)
      if (!location) continue
      try {
        const raw = await readFile(
          join(this.sessionDir(sessionId), entry, 'manifest.json'),
          'utf-8',
        )
        const manifest = JSON.parse(raw) as PersistedManifest
        if (manifest.checkpointId !== location.checkpointId || manifest.status !== 'committed'
          || !Array.isArray(manifest.files) || !(manifest.files.length || manifest.moves?.length)
          || typeof manifest.createdAt !== 'string' || !Number.isSafeInteger(manifest.seq)) throw new Error('Invalid edit checkpoint manifest')
        manifests.push({ ...manifest, ordinal: location.ordinal })
      } catch {
        lastGap = Math.max(lastGap, location.ordinal ?? 0)
      }
    }
    manifests.sort((a, b) => (a.ordinal ?? 0) - (b.ordinal ?? 0)
      || a.createdAt.localeCompare(b.createdAt) || a.seq - b.seq)
    return { manifests, lastGap }
  }
}

function directoryIdentity(path: string): string | undefined {
  const stat = lstatSync(path, { bigint: true, throwIfNoEntry: false })
  return stat?.isDirectory() ? [stat.dev, stat.ino, stat.birthtimeNs].join(':') : undefined
}

function directoryParent(path: string): DirectoryParent {
  const parent = realpathSync(dirname(path))
  const identity = directoryIdentity(parent)
  if (!identity) throw new RewindConflictError([path])
  return { path: parent, identity }
}

function renameDirectory(move: DirectoryMove): void {
  const fromParent = directoryParent(move.from)
  const toParent = directoryParent(move.to)
  if (fromParent.path !== move.fromParent.path || fromParent.identity !== move.fromParent.identity
    || toParent.path !== move.toParent.path || toParent.identity !== move.toParent.identity
    || directoryIdentity(move.from) !== move.identity) throw new RewindConflictError([move.from, move.to])
  if (lstatSync(move.to, { throwIfNoEntry: false })) {
    throw Object.assign(new RewindConflictError([move.to]), { code: 'EEXIST' })
  }
  renameSync(move.from, move.to)
}

function under(path: string, root: string): string | undefined {
  const suffix = relative(root, path)
  return relativePathEscapesRoot(suffix) ? undefined : suffix
}

function canonicalEndpoint(path: string, parent: DirectoryParent): string {
  return join(parent.path, basename(path))
}

function fileAfterMove<T extends { path: string; postParent?: string }>(file: T, move: DirectoryMove): T {
  const suffix = under(file.path, move.from)
  if (suffix === undefined) return file
  const parentSuffix = file.postParent === undefined ? undefined
    : under(file.postParent, canonicalEndpoint(move.from, move.fromParent))
  const postParent = parentSuffix === undefined ? file.postParent
    : join(canonicalEndpoint(move.to, move.toParent), parentSuffix)
  return { ...file, path: join(move.to, suffix), postParent }
}

function pathBeforeUndo(
  path: string, inverseOrder: readonly DirectoryMove[], count = inverseOrder.length, canonical = false,
): string | undefined {
  for (let index = count - 1; index >= 0; index--) {
    const move = inverseOrder[index]!
    const from = canonical ? canonicalEndpoint(move.from, move.fromParent) : move.from
    const to = canonical ? canonicalEndpoint(move.to, move.toParent) : move.to
    const suffix = under(path, from)
    if (suffix !== undefined) path = join(to, suffix)
    else if (under(path, to) !== undefined) return undefined
  }
  return path
}

function checkDirectoryMoves(inverseOrder: readonly DirectoryMove[]): string[] {
  return inverseOrder.flatMap((move, index) => {
    const project = (path: string) => pathBeforeUndo(path, inverseOrder, index)
    const matchesParent = (path: string, expected: DirectoryParent) => {
      const current = project(dirname(path))
      if (!current) return false
      const canonical = realpathSync(current)
      const expectedPath = pathBeforeUndo(expected.path, inverseOrder, index, true)
      return canonical === expectedPath && directoryIdentity(canonical) === expected.identity
    }
    try {
      const occupant = project(move.from)
      const original = project(move.to)
      if (original && (!occupant || !lstatSync(occupant, { throwIfNoEntry: false }))
        && matchesParent(move.from, move.fromParent) && matchesParent(move.to, move.toParent)
        && directoryIdentity(original) === move.identity) return []
    } catch {
    }
    return [move.from, move.to]
  })
}

function assertDirectoryMoves(moves: readonly DirectoryMove[]): void {
  const conflicts = checkDirectoryMoves(moves)
  if (conflicts.length) throw new RewindConflictError([...new Set(conflicts)])
}

function restoreDirectoryMoves(moves: readonly DirectoryMove[]): void {
  assertDirectoryMoves(moves)
  const applied: DirectoryMove[] = []
  try {
    for (const move of moves) {
      renameDirectory({ ...move, from: move.to, to: move.from, fromParent: move.toParent, toParent: move.fromParent })
      applied.push(move)
    }
  } catch (error) {
    for (const move of applied.reverse()) {
      try { renameDirectory(move) }
      catch (failure) { log.error('failed to recover partially rewound directory move', { move: move.to, error: String(failure) }) }
    }
    throw error
  }
}

function moveEndpoints(moves: readonly DirectoryMove[]): string[] {
  return [...new Set(moves.flatMap(move => [move.from, move.to]))]
}

function moveSummary(moves: readonly DirectoryMove[]): EditCheckpointFile[] {
  return moves.flatMap(move => [
    { path: move.from, hadFileBefore: true, bytesBefore: 0 },
    { path: move.to, hadFileBefore: false, bytesBefore: 0 },
  ])
}

type Postimage = Pick<FileSnapshot, 'postHash' | 'postParent'>

function readVerifiedFile(path: string, expected: Postimage): Buffer | null {
  try {
    if (expected.postHash !== undefined && expected.postParent === realpathSync(dirname(path))) {
      const current = readCurrentContent(path)
      if (contentHash(current) === expected.postHash) return current
    }
  } catch {
  }
  throw new RewindConflictError([path])
}

function readVerifiedFiles(expectations: Iterable<readonly [string, Postimage]>): Map<string, Buffer | null> {
  const verified = new Map<string, Buffer | null>()
  const conflicts: string[] = []
  for (const [path, expected] of expectations) {
    try { verified.set(path, readVerifiedFile(path, expected)) }
    catch { conflicts.push(path) }
  }
  if (conflicts.length) throw new RewindConflictError(conflicts)
  return verified
}

async function restoreVerifiedFile(path: string, current: Buffer | null, restored: Buffer | null, parent: string): Promise<void> {
  try { await commitWorkspaceFileEdit(path, current, restored, { expectedParent: parent }) }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'WORKSPACE_STALE_PERMANENT') throw new RewindConflictError([path])
    throw error
  }
}

async function restoreLegacySnapshot(snapshot: FileSnapshot): Promise<void> {
  if (snapshot.hadFileBefore && snapshot.contentBefore) {
    await writeFile(snapshot.path, snapshot.contentBefore)
    return
  }
  try { await unlink(snapshot.path) }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
  }
}

function toSummary(record: CheckpointRecord): EditCheckpointSummary {
  const files: EditCheckpointFile[] = Array.from(record.files.values()).map(
    (snap) => ({
      path: snap.path,
      hadFileBefore: snap.hadFileBefore,
      bytesBefore: snap.contentBefore?.byteLength ?? 0,
    }),
  )
  return {
    checkpointId: record.checkpointId,
    label: record.label,
    status: record.status,
    files: [...files, ...moveSummary(record.moves)],
    createdAt: record.createdAt,
    closedAt: record.closedAt,
    revertedAt: record.revertedAt,
    revertReason: record.revertReason,
  }
}

function manifestToSummary(manifest: PersistedManifest): EditCheckpointSummary {
  return {
    checkpointId: manifest.checkpointId,
    label: manifest.label,
    status: manifest.status,
    files: [
      ...manifest.files.map(file => ({ path: file.path, hadFileBefore: file.hadFileBefore, bytesBefore: 0 })),
      ...moveSummary(manifest.moves ?? []),
    ],
    createdAt: manifest.createdAt,
    closedAt: manifest.closedAt,
  }
}
