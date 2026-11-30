import { createHash } from 'node:crypto'
import { constants, createReadStream, lstatSync, realpathSync, statSync } from 'node:fs'
import { lstat, mkdir, open, readFile, realpath, rm, rmdir, stat, unlink } from 'node:fs/promises'
import { dirname, isAbsolute } from 'node:path'
import { throwIfAborted } from '../../abort.js'

export interface WorkspaceFileFingerprint {
  mtimeMs: number
  size: number
  contentHash: string
}

export interface WorkspaceFileBaseline {
  path: string
  fingerprint: WorkspaceFileFingerprint | null
}

export const WORKSPACE_FILE_BUFFER_LIMIT = 10 * 1024 * 1024

export interface WorkspaceReadObservation {
  output: string
  evidenceId: string
  contentHash: string
  recordedAt: string
}

export interface WorkspaceReadObservationLookup {
  status: 'hit' | 'miss' | 'invalidated'
  reason: 'not-cached' | 'unchanged' | 'content-changed' | 'unavailable'
  observation?: WorkspaceReadObservation
}

interface CachedReadObservation extends WorkspaceReadObservation {
  path: string
  viewKey: string
  lastUsed: number
}

const MAX_CACHED_READ_OBSERVATIONS_PER_SESSION = 64
const MAX_CACHED_READ_OBSERVATION_CHARS = 512_000
const MAX_CACHED_READ_CHARS_PER_SESSION = 2_000_000

export interface WorkspaceStaleSignal {
  path: string
  baselineMtimeMs: number | null
  currentMtimeMs?: number
  baselineSize: number
  currentSize: number
  baselineContentHash: string | null
  currentContentHash: string | null
}

export class WorkspaceMutationTracker {
  private readonly bySession = new Map<string, Map<string, WorkspaceFileFingerprint | null>>()
  private readonly observationsBySession = new Map<string, Map<string, CachedReadObservation>>()
  private readonly scratchBySession = new Map<string, Map<string, WorkspaceFileFingerprint>>()

  snapshotBaselines(sessionId: string): WorkspaceFileBaseline[] | undefined {
    const tracked = this.bySession.get(sessionId)
    if (!tracked?.size) return
    return Array.from(tracked, ([path, fingerprint]) => ({ path, fingerprint: fingerprint && { ...fingerprint } }))
  }

  restoreBaselines(sessionId: string, snapshot: WorkspaceFileBaseline[] | undefined): void {
    if (!Array.isArray(snapshot)) return
    for (const entry of snapshot) {
      if (!entry || typeof entry.path !== 'string' || !isAbsolute(entry.path)) continue
      const { path, fingerprint } = entry
      if (fingerprint !== null && (!fingerprint || !Number.isFinite(fingerprint.mtimeMs)
        || !Number.isSafeInteger(fingerprint.size) || fingerprint.size < 0
        || typeof fingerprint.contentHash !== 'string' || !/^[0-9a-f]{64}$/.test(fingerprint.contentHash))) continue
      const tracked = this.sessionFingerprints(sessionId)
      if (!tracked.has(path)) tracked.set(path, fingerprint && { ...fingerprint })
    }
  }

  async recordRead(sessionId: string, path: string, snapshot?: WorkspaceFileFingerprint): Promise<void> {
    const fingerprint = snapshot ?? await this.fingerprint(path)
    if (!fingerprint) return
    this.sessionFingerprints(sessionId).set(path, fingerprint)
  }

  async detectStale(
    sessionId: string,
    path: string,
    before?: Buffer | null,
  ): Promise<WorkspaceStaleSignal | null> {
    const baseline = this.bySession.get(sessionId)?.get(path)
    if (baseline === undefined) return null
    const current = before === undefined ? await this.fingerprint(path)
      : before === null ? null : { size: before.length, contentHash: createHash('sha256').update(before).digest('hex'), mtimeMs: undefined }
    if (!current && before === undefined) return null
    if (current?.contentHash === baseline?.contentHash) return null
    return {
      path,
      baselineMtimeMs: baseline?.mtimeMs ?? null,
      currentMtimeMs: current?.mtimeMs,
      baselineSize: baseline?.size ?? 0,
      currentSize: current?.size ?? 0,
      baselineContentHash: baseline?.contentHash ?? null,
      currentContentHash: current?.contentHash ?? null,
    }
  }

  async recordWrite(sessionId: string, path: string, committed?: WorkspaceFileFingerprint | null): Promise<void> {
    this.invalidateReadObservations(sessionId, path)
    const fingerprint = committed === undefined ? await this.fingerprint(path) : committed
    if (fingerprint !== null || committed === null) {
      this.sessionFingerprints(sessionId).set(path, fingerprint)
    }
    const scratch = this.scratchBySession.get(sessionId)
    if (scratch?.has(path)) {
      if (fingerprint) scratch.set(path, fingerprint)
      else if (committed === null) scratch.delete(path)
    }
  }

  async recordScratch(sessionId: string, path: string, snapshot?: WorkspaceFileFingerprint): Promise<void> {
    const fingerprint = snapshot ?? await this.fingerprint(path)
    if (!fingerprint) return
    let bucket = this.scratchBySession.get(sessionId)
    if (!bucket) {
      bucket = new Map()
      this.scratchBySession.set(sessionId, bucket)
    }
    bucket.set(path, fingerprint)
  }

  async cleanupScratch(sessionId: string): Promise<string[]> {
    const owned = this.scratchBySession.get(sessionId)
    const paths = [...(owned?.keys() ?? [])]
      .sort((left, right) => right.length - left.length)
    const removed: string[] = []
    for (const path of paths) {
      try {
        const current = await this.fingerprint(path)
        const original = owned?.get(path)
        if (!current || !original || current.contentHash !== original.contentHash
          || current.mtimeMs !== original.mtimeMs || !(await lstat(path)).isFile()) continue
        await rm(path, { force: true, recursive: false })
        removed.push(path)
      } catch {
      }
      await this.removeEmptyScratchParents(path)
    }
    this.scratchBySession.delete(sessionId)
    return removed
  }

  async lookupReadObservation(
    sessionId: string,
    path: string,
    viewKey: string,
  ): Promise<WorkspaceReadObservationLookup> {
    const key = this.observationKey(path, viewKey)
    const cached = this.observationsBySession.get(sessionId)?.get(key)
    if (!cached) return { status: 'miss', reason: 'not-cached' }

    const current = await this.fingerprint(path)
    if (!current) {
      this.invalidateReadObservations(sessionId, path)
      return { status: 'invalidated', reason: 'unavailable' }
    }
    if (current.contentHash !== cached.contentHash) {
      this.invalidateReadObservations(sessionId, path)
      return { status: 'invalidated', reason: 'content-changed' }
    }

    cached.lastUsed = Date.now()
    this.sessionFingerprints(sessionId).set(path, current)
    return {
      status: 'hit',
      reason: 'unchanged',
      observation: {
        output: cached.output,
        evidenceId: cached.evidenceId,
        contentHash: cached.contentHash,
        recordedAt: cached.recordedAt,
      },
    }
  }

  async currentReadObservationHash(sessionId: string, path: string): Promise<string | null> {
    const observations = [...(this.observationsBySession.get(sessionId)?.values() ?? [])]
      .filter((entry) => entry.path === path)
    if (observations.length === 0) return null
    if (await realpath(path).catch(() => null) !== path) return null
    const current = await this.fingerprint(path)
    if (!current || !observations.some((entry) => entry.contentHash === current.contentHash)) {
      this.invalidateReadObservations(sessionId, path)
      return null
    }
    return current.contentHash
  }

  async recordReadObservation(
    sessionId: string,
    path: string,
    viewKey: string,
    output: string,
    fingerprint: WorkspaceFileFingerprint,
  ): Promise<WorkspaceReadObservation | null> {
    this.sessionFingerprints(sessionId).set(path, fingerprint)
    if (output.length > MAX_CACHED_READ_OBSERVATION_CHARS) return null

    const recordedAt = new Date().toISOString()
    const evidenceId = `read-${createHash('sha256')
      .update(`${path}\0${viewKey}\0${fingerprint.contentHash}`)
      .digest('hex')
      .slice(0, 16)}`
    const observation: CachedReadObservation = {
      path,
      viewKey,
      output,
      evidenceId,
      contentHash: fingerprint.contentHash,
      recordedAt,
      lastUsed: Date.now(),
    }
    const bucket = this.sessionObservations(sessionId)
    bucket.set(this.observationKey(path, viewKey), observation)
    this.pruneObservationBucket(bucket)
    return observation
  }

  clearObservations(sessionId: string): void {
    this.bySession.delete(sessionId)
    this.observationsBySession.delete(sessionId)
  }

  dispose(sessionId: string): void {
    this.clearObservations(sessionId)
    this.scratchBySession.delete(sessionId)
  }

  private async removeEmptyScratchParents(path: string): Promise<void> {
    let current = dirname(path)
    while (current && current !== dirname(current)) {
      const normalized = current.replaceAll('\\', '/')
      const isScratchRoot = normalized.endsWith('/.sepilot-scratch')
      if (!isScratchRoot && !normalized.includes('/.sepilot-scratch/')) break
      try {
        await rmdir(current)
      } catch {
        break
      }
      if (isScratchRoot) break
      current = dirname(current)
    }
  }

  private sessionFingerprints(sessionId: string): Map<string, WorkspaceFileFingerprint | null> {
    let bucket = this.bySession.get(sessionId)
    if (!bucket) {
      bucket = new Map()
      this.bySession.set(sessionId, bucket)
    }
    return bucket
  }

  private sessionObservations(sessionId: string): Map<string, CachedReadObservation> {
    let bucket = this.observationsBySession.get(sessionId)
    if (!bucket) {
      bucket = new Map()
      this.observationsBySession.set(sessionId, bucket)
    }
    return bucket
  }

  private observationKey(path: string, viewKey: string): string {
    return `${path}\0${viewKey}`
  }

  private invalidateReadObservations(sessionId: string, path: string): void {
    const bucket = this.observationsBySession.get(sessionId)
    if (!bucket) return
    for (const [key, entry] of bucket) {
      if (entry.path === path) bucket.delete(key)
    }
    if (bucket.size === 0) this.observationsBySession.delete(sessionId)
  }

  private pruneObservationBucket(bucket: Map<string, CachedReadObservation>): void {
    let totalChars = [...bucket.values()].reduce((sum, entry) => sum + entry.output.length, 0)
    while (
      bucket.size > MAX_CACHED_READ_OBSERVATIONS_PER_SESSION
      || totalChars > MAX_CACHED_READ_CHARS_PER_SESSION
    ) {
      const oldest = [...bucket.entries()]
        .sort((left, right) => left[1].lastUsed - right[1].lastUsed)[0]
      if (!oldest) break
      bucket.delete(oldest[0])
      totalChars -= oldest[1].output.length
    }
  }

  private async fingerprint(path: string): Promise<WorkspaceFileFingerprint | null> {
    try {
      const info = await stat(path)
      if (!info.isFile()) return null
      const hash = createHash('sha256')
      let size = 0
      if (info.size <= WORKSPACE_FILE_BUFFER_LIMIT) {
        const content = await readFile(path)
        size = content.length
        hash.update(content)
      } else {
        for await (const chunk of createReadStream(path, { end: info.size - 1 }) as AsyncIterable<Buffer>) {
          size += chunk.length
          hash.update(chunk)
        }
      }
      return { mtimeMs: info.mtimeMs, size, contentHash: hash.digest('hex') }
    } catch {
      return null
    }
  }
}

export function describeStaleSignal(signal: WorkspaceStaleSignal): string {
  if (signal.baselineContentHash === null) return `${signal.path}: created externally`
  if (signal.currentContentHash === null) return `${signal.path}: removed externally`
  const sizeDelta = signal.currentSize - signal.baselineSize
  const sizeNote = sizeDelta === 0
    ? 'size unchanged'
    : `size ${sizeDelta > 0 ? '+' : ''}${sizeDelta} bytes`
  return `${signal.path}: changed externally (${sizeNote})`
}


export function workspaceStaleError(path: string): Error & { code: string } {
  return Object.assign(
    new Error(`WORKSPACE_STALE_PERMANENT: ${path} changed on disk since the last observed version. Re-read the file and re-apply your edit against the current content.`),
    { code: 'WORKSPACE_STALE_PERMANENT' },
  )
}

function isMissingFile(error: unknown): boolean {
  return (error as NodeJS.ErrnoException).code === 'ENOENT'
}

export async function readWorkspaceFile(path: string): Promise<Buffer | null> {
  try { return await readFile(path) }
  catch (error) {
    if (isMissingFile(error)) return null
    throw error
  }
}

export async function assertWorkspaceFileUnchanged(path: string, before: Buffer | null): Promise<void> {
  const current = await readWorkspaceFile(path)
  if (before === null ? current !== null : !current?.equals(before)) throw workspaceStaleError(path)
}

export interface WorkspaceFileIdentity { dev: number; ino: number }

export function sameWorkspaceFileIdentity(actual: WorkspaceFileIdentity | undefined, expected: WorkspaceFileIdentity): boolean {
  return actual?.dev === expected.dev && actual.ino === expected.ino
}

const fileCommits = new Map<string, Promise<WorkspaceFileFingerprint | null>>()

export async function commitWorkspaceFileEdit(
  path: string, before: Buffer | null, after: Buffer | string | null,
  options: {
    signal?: AbortSignal
    mode?: 'append' | 'create-only'
    expectedParent?: string
    expectedFile?: { entry: WorkspaceFileIdentity; content: WorkspaceFileIdentity }
    onWrite?: () => void
    onCommitted?: (after: Buffer | null, parent: string) => void
  } = {},
): Promise<WorkspaceFileFingerprint | null> {
  const checkAbort = () => throwIfAborted(options.signal, `Edit of ${path} aborted`)
  const parentPath = dirname(path)
  const bytes = typeof after === 'string' ? Buffer.from(after) : after
  const append = options.mode === 'append'
  const committedFingerprint = (written: Buffer, mtimeMs: number): WorkspaceFileFingerprint => {
    const prefix = append ? before : null
    const hash = createHash('sha256')
    if (prefix) hash.update(prefix)
    return { mtimeMs, size: (prefix?.length ?? 0) + written.length, contentHash: hash.update(written).digest('hex') }
  }
  const checkParent = (expected: string) => {
    try { if (realpathSync(parentPath) === expected) return }
    catch (error) { if (!isMissingFile(error)) throw error }
    throw workspaceStaleError(path)
  }
  const finish = (parent: string | undefined) => {
    if (parent !== undefined) {
      checkParent(parent)
      if (options.onCommitted) {
        const committed = append && before && bytes ? Buffer.concat([before, bytes]) : bytes
        options.onCommitted(committed, parent)
      }
    }
  }
  const verifyPath = (identity: WorkspaceFileIdentity) => {
    const statPath = options.expectedParent === undefined ? statSync : lstatSync
    const current = statPath(path, { throwIfNoEntry: false })
    if (!current || !sameWorkspaceFileIdentity(current, identity)) throw workspaceStaleError(path)
    if (options.expectedFile && !sameWorkspaceFileIdentity(lstatSync(path, { throwIfNoEntry: false }), options.expectedFile.entry)) {
      throw workspaceStaleError(path)
    }
    return current
  }
  checkAbort()
  if (before === null) {
    if (options.expectedParent === undefined) await mkdir(parentPath, { recursive: true })
    else checkParent(options.expectedParent)
    if (bytes === null) {
      await assertWorkspaceFileUnchanged(path, null)
      return null
    }
    checkAbort()
    const parent = options.onCommitted ? realpathSync(parentPath) : options.expectedParent
    const created = await open(path, 'wx').catch(error => {
      if ((error.code === 'EEXIST' && options.mode !== 'create-only') || isMissingFile(error)) throw workspaceStaleError(path)
      throw error
    })
    try {
      options.onWrite?.()
      await created.writeFile(bytes)
      const observed = verifyPath(await created.stat())
      finish(parent)
      return committedFingerprint(bytes, observed.mtimeMs)
    } finally { await created.close() }
  }

  const flags = bytes === null ? constants.O_RDONLY : constants.O_RDWR | (append ? constants.O_APPEND : 0)
  const handle = await open(path, flags).catch(error => {
    if (isMissingFile(error)) throw workspaceStaleError(path)
    throw error
  })
  try {
    const identity = await handle.stat()
    if (options.expectedFile && !sameWorkspaceFileIdentity(identity, options.expectedFile.content)) throw workspaceStaleError(path)
    const key = JSON.stringify([identity.dev, identity.ino])
    const commit = (fileCommits.get(key) ?? Promise.resolve()).catch(() => {}).then(async () => {
      checkAbort()
      if (!(await handle.readFile()).equals(before)) throw workspaceStaleError(path)
      verifyPath(identity)
      if (options.expectedParent !== undefined) checkParent(options.expectedParent)
      const parent = options.onCommitted ? realpathSync(parentPath) : options.expectedParent
      checkAbort()
      options.onWrite?.()
      if (bytes === null) {
        await unlink(path)
        finish(parent)
        return null
      }
      for (let offset = 0; offset < bytes.length;) {
        const { bytesWritten } = await handle.write(bytes, offset, bytes.length - offset, append ? null : offset)
        if (bytesWritten === 0) throw new Error(`Could not finish editing ${path}`)
        offset += bytesWritten
      }
      if (!append && bytes.length < before.length) await handle.truncate(bytes.length)
      const observed = verifyPath(identity)
      finish(parent)
      return committedFingerprint(bytes, observed.mtimeMs)
    })
    fileCommits.set(key, commit)
    try { return await commit } finally { if (fileCommits.get(key) === commit) fileCommits.delete(key) }
  } finally { await handle.close() }
}
