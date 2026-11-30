import type { SqliteDatabase } from '../db/sqlite.js'
import { memoryResetOwner } from './reset.js'
import { memoryMaintenanceScope } from './scope.js'

export class MemoryEvidenceRetractedError extends Error {
  constructor(message = 'Automatic memory would restore retracted evidence; explicit user correction is required') {
    super(message)
    this.name = 'MemoryEvidenceRetractedError'
  }
}

export function retireUnverifiedMemory(db: SqliteDatabase, id: string): boolean {
  const identity = db.prepare(`
    SELECT id,
      CASE WHEN json_valid(tags) THEN tags ELSE '[]' END AS tags,
      COALESCE(json_extract(CASE WHEN json_valid(metadata) THEN metadata ELSE '{}' END, '$.memory.sourceIds'), '[]') AS sources
    FROM memories WHERE id = ?
  `).get(id) as { id: string; tags: string; sources: string } | undefined
  if (!identity) return false
  const match = 'memory_id = @id AND tags = @tags AND source_ids = @sources AND content = (SELECT content FROM memories WHERE id = @id)'
  const alreadyRevoked = db.prepare(`SELECT 1 FROM memory_retractions WHERE ${match} AND blocks_relearning = 1`).get(identity)
  const changed = db.prepare(`UPDATE memories SET metadata = json_set(metadata, '$.memory.status', 'retracted'),
    updated_at = datetime('now') WHERE id = ? AND json_extract(metadata, '$.memory.status') != 'retracted'`).run(id).changes
  if (changed && !alreadyRevoked) db.prepare(`UPDATE memory_retractions SET blocks_relearning = 0 WHERE ${match}`).run(identity)
  return changed > 0
}

export function retractDerivedMemories(db: SqliteDatabase): void {
  db.transaction(() => {
    const retire = db.prepare(`UPDATE memories SET metadata = json_set(metadata, '$.memory.status', 'retracted'),
      updated_at = datetime('now') WHERE id = ?`)
    const versioned = db.prepare(`SELECT binding.memory_id AS id, dependent.tags, source.tags AS source_tags,
        binding.invalidated OR source.id IS NULL AS invalidated
      FROM memory_source_revisions binding
      JOIN memories dependent ON dependent.id = binding.memory_id
      LEFT JOIN memories source ON source.id = binding.source_id
      WHERE json_extract(dependent.metadata, '$.memory.status') != 'retracted'`)
    const unversioned = db.prepare(`SELECT DISTINCT m.id, m.tags, r.tags AS source_tags, r.blocks_relearning
      FROM memories m, json_each(json_extract(m.metadata, '$.memory.sourceIds')) source
      JOIN memory_retractions r ON r.memory_id = source.value
      WHERE json_extract(m.metadata, '$.memory.origin') != 'user'
        AND json_extract(m.metadata, '$.memory.status') != 'retracted'
        AND NOT EXISTS (SELECT 1 FROM memory_source_revisions binding
          WHERE binding.memory_id = m.id AND binding.source_id = source.value)`)
    for (;;) {
      const dependent = new Map<string, boolean>()
      for (const row of versioned.all() as Array<{ id: string; tags: string; source_tags: string | null; invalidated: number }>) {
        if (row.invalidated || memoryMaintenanceScope(JSON.parse(row.tags ?? '[]')) !== memoryMaintenanceScope(JSON.parse(row.source_tags ?? '[]'))) {
          dependent.set(row.id, true)
        }
      }
      for (const row of unversioned.all() as Array<{ id: string; tags: string; source_tags: string; blocks_relearning: number }>) {
        if (memoryResetOwner(JSON.parse(row.tags ?? '[]')) !== memoryResetOwner(JSON.parse(row.source_tags))) continue
        dependent.set(row.id, Boolean(row.blocks_relearning) || dependent.get(row.id) === true)
      }
      if (!dependent.size) return
      for (const [id, blocksRelearning] of dependent) {
        if (blocksRelearning) retire.run(id)
        else retireUnverifiedMemory(db, id)
      }
    }
  })()
}
