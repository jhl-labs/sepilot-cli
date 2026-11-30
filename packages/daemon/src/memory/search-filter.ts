import type { SemanticSearchOptions } from '@sepilotd/core'
import { internalAppIndexPredicate } from './internal-app-index.js'
import { canReadLegacyGlobalMemory } from './scope.js'

export function needsWiderSearchWindow(options: SemanticSearchOptions): boolean {
  return (options.minScore ?? 0) > 0 || options.sortBy === 'createdAt' || options.sortBy === 'updatedAt'
}

function memoryMetadata(alias: string): string {
  return `CASE WHEN json_valid(${alias}.metadata) THEN ${alias}.metadata ELSE '{}' END`
}

function memoryEvidenceActiveCondition(alias: string): string {
  const metadata = memoryMetadata(alias)
  const from = `json_extract(${metadata}, '$.memory.validFrom')`
  const until = `json_extract(${metadata}, '$.memory.validUntil')`
  return `COALESCE(json_extract(${metadata}, '$.memory.status'), 'active') = 'active'
    AND (${from} IS NULL OR julianday(${from}) <= julianday(@memoryAsOf))
    AND (${until} IS NULL OR julianday(${until}) > julianday(@memoryAsOf))`
}

export function boundMemorySourceCondition(alias: string, kind: 'inactive' | 'time-bound'): string {
  const metadata = memoryMetadata('bound_source')
  const condition = kind === 'inactive'
    ? `COALESCE((${memoryEvidenceActiveCondition('bound_source')}), 0) = 0`
    : `json_extract(${metadata}, '$.memory.validFrom') IS NOT NULL
      OR json_extract(${metadata}, '$.memory.validUntil') IS NOT NULL`
  return `EXISTS (
    WITH RECURSIVE lineage(id, invalidated) AS (
      SELECT source_id, invalidated FROM memory_source_revisions WHERE memory_id = ${alias}.id
      UNION
      SELECT binding.source_id, binding.invalidated FROM memory_source_revisions binding
      JOIN lineage ON binding.memory_id = lineage.id
    )
    SELECT 1 FROM lineage LEFT JOIN memories bound_source ON bound_source.id = lineage.id
    WHERE lineage.invalidated = 1 OR bound_source.id IS NULL OR (${condition})
  )`
}

export function buildMemorySearchFilter(alias: string, options?: SemanticSearchOptions): {
  clause: string; params: Record<string, unknown>
} {
  const conditions: string[] = []
  const params: Record<string, unknown> = {}
  const tags = `json_each(CASE WHEN json_valid(${alias}.tags) THEN ${alias}.tags ELSE '[]' END)`
  const exists = (predicate: string) => `EXISTS (SELECT 1 FROM ${tags} t WHERE ${predicate})`
  const has = (prefix: string) => exists(`lower(t.value) LIKE '${prefix}%'`)
  if (options?.scopeTags !== undefined) {
    params.memoryScope = JSON.stringify(options.scopeTags.map((tag) => tag.toLowerCase()))
    const match = (prefix: string) => exists(`lower(t.value) LIKE '${prefix}%' AND lower(t.value) IN (SELECT value FROM json_each(@memoryScope))`)
    const namespaces = options.scopeTags.filter((tag) => tag.toLowerCase().startsWith('scope:persona:'))
    if (namespaces.length === 0) conditions.push(`NOT ${has('scope:persona:')}`)
    else if (namespaces.length === 1) {
      conditions.push(`(SELECT count(*) FROM ${tags} t WHERE lower(t.value) LIKE 'scope:persona:%') = 1`)
      conditions.push(match('scope:persona:'))
    } else conditions.push('0')
    const legacy = options.scopeTags.length === 0 || canReadLegacyGlobalMemory(options.scopeTags)
    conditions.push(`(${exists("lower(t.value) = 'scope:public'")}
      OR (${legacy ? '1' : '0'} AND NOT ${has('scope:')})
      OR ${match('scope:user:')} OR ${match('scope:group:')}
      OR (NOT ${has('scope:user:')} AND (
        ${match('scope:channel:')} OR (NOT ${has('scope:channel:')} AND ${match('scope:')})
      )))`)
  }
  for (const [key, values, negate] of [
    ['requiredTags', options?.tags, false], ['excludedTags', options?.excludeTags, true],
  ] as const) {
    if (!values?.length) continue
    params[key] = JSON.stringify(values)
    if (negate) conditions.push(`NOT ${exists(`t.value IN (SELECT value FROM json_each(@${key}))`)}`)
    else if (options?.tagsLogic === 'or') conditions.push(exists(`t.value IN (SELECT value FROM json_each(@${key}))`))
    else conditions.push(`NOT EXISTS (SELECT 1 FROM json_each(@${key}) r WHERE NOT ${exists('t.value = r.value')})`)
  }
  const retired = [
    options?.excludeArchived && "lower(t.value) = 'archived' OR lower(t.value) LIKE 'archived-by:%'",
    options?.excludeSuperseded && "lower(t.value) = 'superseded' OR lower(t.value) LIKE 'superseded-by:%'",
  ].filter(Boolean)
  if (retired.length) conditions.push('NOT ' + exists(retired.join(' OR ')))
  if (options?.excludeInternalAppIndex) {
    conditions.push('NOT ' + internalAppIndexPredicate(alias, exists))
  }
  if (options?.excludeIds?.length) {
    params.excludedMemoryIds = JSON.stringify(options.excludeIds)
    conditions.push(`${alias}.id NOT IN (SELECT value FROM json_each(@excludedMemoryIds) WHERE type = 'text')`)
  }
  if (!options?.includeInactive) {
    params.memoryAsOf = options?.asOf ?? new Date().toISOString()
    conditions.push(memoryEvidenceActiveCondition(alias))
    conditions.push(`NOT ${boundMemorySourceCondition(alias, 'inactive')}`)
  }
  return { clause: conditions.map((condition) => `AND ${condition}`).join('\n'), params }
}
