import { journalInventory } from './journal-lifecycle.js'
import { dirname } from 'node:path'
import type { SemanticMemoryStore } from './types.js'
import type { ScopedFileMemoryRegistry } from './scoped-file-memory.js'
import { canonicalFileMemoryScopeKey } from './scoped-file-memory.js'
import { assertFileResetOwner, memoryResetOwner } from './reset.js'

export async function forgetAllOwnedMemory(index: Pick<SemanticMemoryStore, 'forgetOwnedMemory' | 'previewForgetOwnedMemory'>, registry: ScopedFileMemoryRegistry, scopeTags: string[], options: { dryRun?: boolean } = {}) {
  if (!index.forgetOwnedMemory) throw new Error('Semantic memory reset is unavailable')
  const bucket = canonicalFileMemoryScopeKey(scopeTags)
  const owner = memoryResetOwner(scopeTags)
  const ownsFileBucket = bucket !== 'global' || owner === 'global'
  await registry.discover?.()
  const file = ownsFileBucket ? registry.list().find(entry => entry.key === bucket)?.fileMemory ?? registry.get(scopeTags) : undefined
  if (file) assertFileResetOwner(dirname(file.getMemoryPath()), owner)
  const retained = ['conversation history and current context', 'audit and retraction history', 'scheduled reminders', 'project state', 'other owners and shared memory', ...(!file ? ['shared global file memory'] : [])]
  if (options.dryRun) {
    if (!index.previewForgetOwnedMemory) throw new Error('Memory reset preview is unavailable; no deletion was performed')
    return { ...await index.previewForgetOwnedMemory(scopeTags), dryRun: true,
      fileMemoryWouldClear: Boolean(file), sections: file ? (await file.readMemorySections()).map((section) => section.title) : [],
      journalDates: file ? (await journalInventory(dirname(file.getMemoryPath()))).length : 0,
      retained, snapshotOnly: true }
  }
  const result = await index.forgetOwnedMemory(scopeTags, file ? { bucket, files: await file.snapshotReset(owner) } : undefined)
  return { ...result, fileMemoryCleared: Boolean(file), retained }
}
