import { readFile, readdir, rename, rm, stat } from 'node:fs/promises'
import { mkdir } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { createLogger } from '../logger.js'
import { FileMemory, type FileMemoryOptions, type FileMemoryRevision } from './file-memory.js'
import { parseScopeFromTags, type MemoryScope } from './scope.js'

const GLOBAL_KEY = 'global'
const BUCKET_KEY_PATTERN = /^[a-z0-9][a-z0-9._-]{0,199}$/
const log = createLogger('scoped-file-memory')

function isValidBucketKey(key: string): boolean {
  if (!key || key === GLOBAL_KEY) return false
  if (key.includes('..') || key.includes('/') || key.includes('\\')) return false
  return BUCKET_KEY_PATTERN.test(key)
}

export interface ScopedFileMemoryRegistry {
  get(scopeTags: string[] | undefined): FileMemory
  global(): FileMemory
  list(): Array<{ key: string; fileMemory: FileMemory; scopeTags?: string[] }>
  discover?(): Promise<void>
  deleteScope(scopeKey: string): Promise<boolean>
  renameScope(fromKey: string, toKey: string): Promise<boolean>
}

export function canonicalFileMemoryScopeKey(
  scopeTags: string[] | undefined,
): string {
  const scope = parseScopeFromTags(scopeTags)
  return canonicalKey(scope)
}

function canonicalKey(scope: MemoryScope): string {
  if (scope.userId) return `user-${sanitizeIdSegment(scope.userId)}`
  if (scope.channelType && scope.chatId) {
    return `channel-${sanitizeIdSegment(scope.channelType)}-${sanitizeIdSegment(scope.chatId)}`
  }
  if (scope.groupIds && scope.groupIds.length > 0) {
    const first = [...scope.groupIds].map((id) => id.trim()).filter(Boolean).sort()[0]
    if (first) return `group-${sanitizeIdSegment(first)}`
  }
  return GLOBAL_KEY
}

function sanitizeIdSegment(value: string): string {
  return value.trim().toLowerCase().replace(/[^a-z0-9._-]+/g, '_').replace(/^_+|_+$/g, '')
    || 'unknown'
}

interface FileMemoryProjectionHooks {
  change: (bucket: string, before: string, after: string, revisions?: readonly FileMemoryRevision[]) => Promise<void>
  flush: () => Promise<void>
  capture: (bucket: string, before: string, after: string) => FileMemoryRevision[]
  projectLongTermRead: (bucket: string, content: string) => string
  journalProjectionPending: (bucket: string) => boolean
  beforePromptRead: () => Promise<void>
}

export class ScopedFileMemoryRegistryImpl implements ScopedFileMemoryRegistry {
  private projectionHooks?: FileMemoryProjectionHooks
  private pendingReset?: (bucket: string) => { id: string; pending: boolean } | undefined

  setFileResetGuard(pending: (bucket: string) => { id: string; pending: boolean } | undefined): void { this.pendingReset = pending }

  setProjectionHooks(hooks: FileMemoryProjectionHooks): void { this.projectionHooks = hooks }

  private readonly ownerScopes = new Map<string, string[]>()
  private readonly cache = new Map<string, FileMemory>()

  constructor(
    private readonly rootDir: string,
    private readonly options: FileMemoryOptions = {},
  ) {}

  get(scopeTags: string[] | undefined): FileMemory {
    const key = canonicalFileMemoryScopeKey(scopeTags)
    const file = this.getByKey(key)
    const tags = (scopeTags ?? []).filter((tag) => tag.startsWith('scope:') && !tag.startsWith('scope:session:'))
    this.ownerScopes.set(key, tags)
    file.setOwnerScopeTags(tags)
    return file
  }

  global(): FileMemory {
    return this.getByKey(GLOBAL_KEY)
  }

  list(): Array<{ key: string; fileMemory: FileMemory; scopeTags?: string[] }> {
    return Array.from(this.cache.entries()).map(([key, fileMemory]) => ({ key, fileMemory, scopeTags: key === GLOBAL_KEY ? [] : this.ownerScopes.get(key) }))
  }

  private async scopeDirectoryKeys(): Promise<string[]> {
    const entries = await readdir(join(this.rootDir, 'scopes'), { withFileTypes: true })
      .catch((error: NodeJS.ErrnoException) => {
        if (error.code === 'ENOENT') return []
        throw error
      })
    return entries.filter(entry => entry.isDirectory() && isValidBucketKey(entry.name))
      .map(entry => entry.name).sort((a, b) => a.localeCompare(b))
  }

  async recoverPendingScopedEdits(): Promise<void> {
    const keys = await this.scopeDirectoryKeys().catch(error => {
      log.warn('Could not discover pending scoped memory edits', { error: String(error) })
      return []
    })
    for (const key of keys) {
      const file = this.cache.get(key) ?? this.createFile(key)
      try { await file.recoverPendingLongTermEdit() }
      catch (error) { log.warn('Could not recover an interrupted scoped memory edit', { key, error: String(error) }) }
    }
  }

  async discover(): Promise<void> {
    for (const key of await this.scopeDirectoryKeys()) {
      const file = this.getByKey(key)
      try {
        const tags: unknown = JSON.parse(await readFile(join(this.rootDir, 'scopes', key, '.scope.json'), 'utf8'))
        if (Array.isArray(tags) && tags.every((tag) => typeof tag === 'string') && canonicalFileMemoryScopeKey(tags) === key) {
          this.ownerScopes.set(key, tags)
          file.setOwnerScopeTags(tags)
        }
      } catch (error) {
        if (!(error instanceof SyntaxError) && (error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
      }
    }
  }

  async renameScope(fromKey: string, toKey: string): Promise<boolean> {
    const from = fromKey.trim()
    const to = toKey.trim()
    if (!isValidBucketKey(from) || !isValidBucketKey(to)) return false
    if (from === to || this.pendingReset?.(from)?.pending || this.pendingReset?.(to)?.pending) return false
    const scopesRoot = resolve(join(this.rootDir, 'scopes'))
    const fromDir = resolve(join(scopesRoot, from))
    const toDir = resolve(join(scopesRoot, to))
    if (!fromDir.startsWith(`${scopesRoot}/`) || !toDir.startsWith(`${scopesRoot}/`)) {
      return false
    }
    try {
      await stat(fromDir)
    } catch {
      this.cache.delete(from)
      return false
    }
    try {
      await stat(toDir)
      return false
    } catch {
    }
    try {
      await mkdir(join(this.rootDir, 'scopes'), { recursive: true })
      await rename(fromDir, toDir)
    } catch {
      return false
    }
    this.cache.delete(from)
    this.cache.delete(to)
    return true
  }

  async deleteScope(scopeKey: string): Promise<boolean> {
    const key = scopeKey.trim()
    if (!isValidBucketKey(key) || this.pendingReset?.(key)?.pending) return false
    const scopesRoot = resolve(join(this.rootDir, 'scopes'))
    const dir = resolve(join(scopesRoot, key))
    if (!dir.startsWith(`${scopesRoot}/`)) return false
    try {
      await stat(dir)
    } catch {
      this.cache.delete(key)
      return false
    }
    try {
      await rm(dir, { recursive: true, force: true })
    } catch {
      return false
    }
    this.cache.delete(key)
    return true
  }

  private getByKey(key: string): FileMemory {
    const cached = this.cache.get(key)
    if (cached) return cached
    const fresh = this.createFile(key)
    this.cache.set(key, fresh)
    return fresh
  }

  private createFile(key: string): FileMemory {
    const dir = key === GLOBAL_KEY ? this.rootDir : join(this.rootDir, 'scopes', key)
    return new FileMemory(dir, {
      ...this.options,
      resetState: () => this.pendingReset?.(key),
      captureLongTermChange: (before, after) => this.projectionHooks?.capture(key, before, after),
      onLongTermChange: (before, after, revisions) => this.projectionHooks?.change(key, before, after, revisions) ?? Promise.resolve(),
      afterLongTermChange: () => this.projectionHooks?.flush() ?? Promise.resolve(),
      beforePromptRead: () => this.projectionHooks?.beforePromptRead() ?? Promise.resolve(),
      projectLongTermRead: content => this.projectionHooks?.projectLongTermRead(key, content) ?? content,
      journalProjectionPending: () => this.projectionHooks?.journalProjectionPending(key) ?? false,
    })
  }
}
