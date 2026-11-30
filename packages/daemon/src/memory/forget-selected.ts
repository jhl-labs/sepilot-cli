import type { SemanticMemoryStore } from './types.js'

export class MemorySelectionError extends Error {
  constructor(readonly code: 'INVALID_INPUT_PERMANENT' | 'MEMORY_SCOPE_MISMATCH', message: string) {
    super(message)
    this.name = 'MemorySelectionError'
  }
}

export function validateMemorySelection(ids: unknown): asserts ids is string[] {
  if (!Array.isArray(ids) || ids.length === 0 || ids.length > 100
    || ids.some((id) => typeof id !== 'string' || !id.trim() || id !== id.trim() || id.length > 256)) {
    throw new MemorySelectionError('INVALID_INPUT_PERMANENT', 'ids must contain 1–100 nonempty memory IDs returned by memory.search or memory.list.')
  }
}

export async function forgetSelectedMemory(
  index: Pick<SemanticMemoryStore, 'forgetSelectedMemories'>,
  ids: string[],
  scopeTags: string[],
  options: { dryRun?: boolean } = {},
) {
  const { selectedIds, missingIds } = await index.forgetSelectedMemories(ids, scopeTags, options)
  const retained = ['unselected memories', 'conversation history and current context', 'audit and retraction history', 'documents and daily journals', 'scheduled reminders']
  if (options.dryRun) {
    return { dryRun: true, selectedIds, missingIds, snapshotOnly: true, retained }
  }
  return { deletedIds: selectedIds, missingIds, retained,
    vectorCleanup: 'Uses the index backend cleanup policy; external vector cleanup may be best-effort. Authoritative entries are removed.' }
}
