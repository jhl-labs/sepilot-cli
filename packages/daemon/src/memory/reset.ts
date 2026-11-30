import { lstatSync, readFileSync, readdirSync, unlinkSync } from 'node:fs'
import { join } from 'node:path'
import type { SessionEvent } from '@sepilotd/core'

export function memoryResetOwner(tags: string[] = []): string {
  const normalized = tags.map((tag) => tag.toLowerCase())
  for (const prefix of ['scope:user:', 'scope:channel:', 'scope:group:', 'scope:project:', 'scope:session:']) {
    const owners = normalized.filter((tag) => tag.startsWith(prefix)).sort()
    if (owners.length) return owners[0]!
  }
  return normalized.filter((tag) => tag.startsWith('scope:')).sort()[0] ?? 'global'
}

export function eventsAfterMemoryReset(events: SessionEvent[], resetAt?: string | null): SessionEvent[] {
  if (!resetAt) return events
  const cutoff = Date.parse(resetAt)
  let eligible = false
  return events.filter((event) => {
    if (event.type === 'user_message') eligible = Date.parse(event.timestamp) > cutoff
    return eligible
  })
}

export interface OwnedFileReset {
  bucket: string
  files: Array<{ path: string; identity: string }>
}

const resetFiles = ['MEMORY.md', 'MEMORY.pending.json', 'journal-maintenance.json']
const resetDirectories = ['daily', 'journal-archive', 'consolidation']

function fileState(path: string) {
  return lstatSync(path, { bigint: true, throwIfNoEntry: false })
}

function observedFileIdentity(entry: NonNullable<ReturnType<typeof fileState>>): string {
  return [entry.dev, entry.ino, entry.ctimeNs, entry.mtimeNs, entry.size].join(':')
}

export function snapshotOwnedResetFiles(root: string): OwnedFileReset['files'] {
  const info = fileState(root)
  if (!info) return []
  if (!info.isDirectory()) throw new Error('File memory bucket is not a directory')
  const names = [...resetFiles]
  for (const folder of resetDirectories) {
    const dir = join(root, folder)
    const entry = fileState(dir)
    if (!entry) continue
    if (!entry.isDirectory()) throw new Error('File memory reset directory is ambiguous')
    names.push(...readdirSync(dir).sort().map(name => folder + '/' + name))
  }
  return names.flatMap(path => {
    const entry = fileState(join(root, path))
    if (!entry) return []
    if (!entry.isFile() && !entry.isSymbolicLink()) throw new Error('File memory reset artifact is not a file')
    return [{ path, identity: observedFileIdentity(entry) }]
  })
}

export function assertFileResetOwner(root: string, owner: string): void {
  const state = fileState(root)
  if (!state) return
  if (!state.isDirectory()) throw new Error('File memory bucket ownership is ambiguous; reset was not performed')
  const manifestPath = join(root, '.scope.json')
  const manifestInfo = fileState(manifestPath)
  if (!manifestInfo) return
  if (!manifestInfo.isFile()) throw new Error('File memory ownership is ambiguous; reset was not performed')
  const manifest: unknown = JSON.parse(readFileSync(manifestPath, 'utf8'))
  if (!Array.isArray(manifest) || !manifest.every(tag => typeof tag === 'string') || memoryResetOwner(manifest) !== owner) {
    throw new Error('File memory ownership is ambiguous; reset was not performed')
  }
}

export function clearOwnedResetFiles(root: string, expected: OwnedFileReset['files']): void {
  const recorded = new Map(expected.map(entry => [entry.path, entry.identity]))
  const current = snapshotOwnedResetFiles(root)
  if (current.some(entry => entry.identity !== recorded.get(entry.path))) {
    throw new Error('File memory changed after the reset began; inspect the owner files before requesting another reset')
  }
  for (const entry of current) {
    const path = join(root, entry.path)
    const live = fileState(path)
    if (!live) continue
    if (observedFileIdentity(live) !== entry.identity) throw new Error('File memory changed during reset')
    unlinkSync(path)
  }
}
