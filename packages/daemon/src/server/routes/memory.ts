import type { AuditEvent, MemoryEntry, SemanticSearchOptions } from '@sepilotd/core'
import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify'
import '../fastify-types.js'
import {
  attachScopeTags,
  deriveExtensionMemoryScopeTags,
  deriveScopeTags,
  hasScopeTag,
  isMemoryArchived,
  isMemorySuperseded,
  isMemoryVisibleInScope,
  isMemoryWritableInScope,
  parseScopeFromTags,
  projectMemoryAuditEntry,
  withLegacyGlobalMemoryRead,
} from '../../memory/scope.js'
import { createLogger } from '../../logger.js'
import { parseReminderTime } from '../../memory/reminders.js'
import { MemoryDocumentChunkMutationError, MemoryDocumentRevisionConflictError, MemoryDocumentWriteScopeError } from '../../memory/document-citations.js'
import { MemoryEvidenceRetractedError } from '../../memory/retractions.js'
import { MemorySelectionError } from '../../memory/forget-selected.js'
import { parseRelativePastTimestamp } from '../../memory/time-relative.js'
import {
  explicitlyRequestsAppIndex,
  filterAppIndexEntries,
  isAppIndexMemoryEntry,
} from '../../memory/internal-app-index.js'
import { needsWiderSearchWindow } from '../../memory/search-filter.js'
import type {
  MemoryBackupEntry,
  MemoryGraphQualityReport,
  MemoryGraphRepairDecisionResult,
  MemoryGraphRepairResult,
} from '../../memory/types.js'
import { resolveScopedFileMemoryReadView } from '../../memory/scoped-file-memory-read-view.js'
import type { RuntimeServices } from '../runtime.js'
import { parseRequestInput, zodRequestValidation } from './utils.js'
import {
  memoryCreateRequestSchema,
  memoryDeleteRequestSchema,
  memoryAuditQuerySchema,
  memoryDocumentDeleteQuerySchema,
  memoryDocumentIdParamsSchema,
  memoryDocumentIngestRequestSchema,
  memoryDocumentListQuerySchema,
  memoryDocumentSearchQuerySchema,
  memoryDeleteQuerySchema,
  memoryEntryIdParamsSchema,
  memoryHotQuerySchema,
  memoryGraphAuditQuerySchema,
  memoryGraphPageQuerySchema,
  memoryGraphRepairDecisionRequestSchema,
  memoryGraphRepairRequestSchema,
  memorySecurityAuditQuerySchema,
  memoryScopeTransferRequestSchema,
  memoryFileSectionParamsSchema,
  memoryFileSectionUpdateSchema,
  memoryLifecycleQuerySchema,
  memoryMaintenanceRequestSchema,
  memoryPinnedQuerySchema,
  memoryRecentQuerySchema,
  memoryRequestScopeQuerySchema,
  memorySearchQuerySchema,
  memoryUpdateRequestSchema,
  type MemoryAuditQuery,
  type MemoryCreateBody,
  type MemoryDeleteBody,
  type MemoryDeleteQuery,
  type MemoryDocumentDeleteQuery,
  type MemoryDocumentIdParams,
  type MemoryDocumentIngestBody,
  type MemoryDocumentListQuery,
  type MemoryDocumentSearchQuery,
  type MemoryGraphAuditQuery,
  type MemoryGraphPageQuery,
  type MemoryGraphRepairBody,
  type MemoryGraphRepairDecisionBody,
  type MemoryHotQuery,
  type MemoryEntryIdParams,
  type MemorySecurityAuditQuery,
  type MemoryScopeTransferBody,
  type MemoryFileSectionParams,
  type MemoryFileSectionUpdateBody,
  type MemoryLifecycleQuery,
  type MemoryMaintenanceBody,
  type MemoryPinnedQuery,
  type MemoryRecentQuery,
  type MemoryRequestScopeQuery,
  type MemorySearchQuery,
  type MemoryUpdateBody,
} from './memory-schema.js'

export { memoryOpenApiComponents, memoryOpenApiOverrides } from './memory-openapi.js'

const log = createLogger('memory:routes')
const memoryRequestScopes = new WeakMap<FastifyRequest, string[]>()

function replyDocumentWriteFailure(reply: FastifyReply, error: unknown): FastifyReply {
  if (error instanceof MemoryDocumentWriteScopeError) {
    return reply.status(403).send({ error: { code: 'SCOPE_MISMATCH', message: error.message } })
  }
  if (error instanceof MemoryDocumentRevisionConflictError) {
    return reply.status(409).send({ error: { code: 'MEMORY_DOCUMENT_EDIT_CONFLICT', message: error.message } })
  }
  throw error
}

type MemoryScopeAuditRuntime = Pick<Partial<RuntimeServices>, 'auditLogger' | 'config'> | undefined

const MEMORY_SCOPE_BYPASS_DENIED_EVENT = 'memory.scope_bypass.denied'
const MEMORY_SCOPE_TAG_PREFIXES = [
  'scope:user:',
  'scope:channel:',
  'scope:session:',
  'scope:group:',
]

const EXTENSION_DENIED_MEMORY_ADMIN_PATHS = [
  '/api/v1/memory/scopes',
  '/api/v1/memory/health',
  '/api/v1/memory/maintenance',
  '/api/v1/memory/lifecycle',
  '/api/v1/memory/reindex',
  '/api/v1/memory/dreaming',
  '/api/v1/memory/export',
  '/api/v1/memory/import',
  '/api/v1/memory/graph/page',
  '/api/v1/memory/graph/audit',
  '/api/v1/memory/graph/repair',
] as const

type MemorySearchQueryBase = Pick<
  MemorySearchQuery,
  | 'limit'
  | 'type'
  | 'sources'
  | 'tags'
  | 'tagsLogic'
  | 'excludeTags'
  | 'minScore'
  | 'createdAfter'
  | 'createdBefore'
  | 'sortBy'
>

interface ResolvedMemorySearch<TOptions extends SemanticSearchOptions> {
  requestedLimit: number
  searchOptions: TOptions
}

function readRequestScope(request: FastifyRequest): string[] {
  const scopeTags = memoryRequestScopes.get(request)
  if (!scopeTags) throw new Error('Memory request scope was not resolved')
  return scopeTags
}

function deriveRequestScope(request: FastifyRequest, query: MemoryRequestScopeQuery): string[] {
  const headerValue = (key: string): string | undefined => {
    const value = request.headers[key]
    if (typeof value === 'string') return value.trim() || undefined
    if (Array.isArray(value)) return value[0]?.trim() || undefined
    return undefined
  }
  const userId = headerValue('x-memory-scope-user-id') ?? query.scopeUserId?.trim()
  const channelType = headerValue('x-memory-scope-channel-type') ?? query.scopeChannelType?.trim()
  const chatId = headerValue('x-memory-scope-channel-id') ?? query.scopeChannelId?.trim()
  const sessionId = headerValue('x-memory-scope-session-id') ?? query.scopeSessionId?.trim()
  const rawGroups = headerValue('x-memory-scope-groups') ?? query.scopeGroups
  const groupIds = rawGroups
    ? rawGroups.split(',').map((entry) => entry.trim()).filter(Boolean)
    : undefined

  const scopeTags = deriveScopeTags({ userId, channelType, chatId, sessionId, groupIds })
  return withLegacyGlobalMemoryRead(scopeTags)
}

function isIncludeAllScopesRequested(value: unknown): boolean {
  return value === true || value === 'true' || value === '1'
}

function isMemoryScopeTag(tag: string): boolean {
  const lower = tag.toLowerCase()
  return MEMORY_SCOPE_TAG_PREFIXES.some((prefix) => lower.startsWith(prefix))
}

async function recordDeniedScopeBypass(
  runtime: MemoryScopeAuditRuntime,
  request: FastifyRequest,
  scopeTags: string[],
): Promise<void> {
  if (!runtime?.auditLogger) return
  const auth = request.authContext
  try {
    await runtime.auditLogger.log({
      timestamp: new Date().toISOString(),
      event: MEMORY_SCOPE_BYPASS_DENIED_EVENT,
      device: runtime.config?.device?.name ?? 'unknown-device',
      route: request.routeOptions.url ?? request.url.split('?', 1)[0],
      method: request.method,
      actor: auth?.kind === 'extension'
        ? `api:extension:${auth.tokenId}`
        : `api:${auth?.kind ?? 'anonymous'}`,
      authKind: auth?.kind ?? 'anonymous',
      scopeTags,
      requested: 'includeAllScopes',
      reason: 'extension_scope_bypass_denied',
      ...(auth?.kind === 'extension'
        ? {
            tokenId: auth.tokenId,
            label: auth.label,
            tokenScopes: auth.scopes,
          }
        : {}),
    } satisfies AuditEvent)
  } catch (error) {
    log.warn('Failed to record denied memory scope bypass', {
      error: error instanceof Error ? error.message : String(error),
    })
  }
}

async function resolveIncludeAllScopes(
  runtime: MemoryScopeAuditRuntime,
  request: FastifyRequest,
  reply: FastifyReply,
  value: unknown,
  scopeTags: string[],
): Promise<boolean | null> {
  if (!isIncludeAllScopesRequested(value)) return false
  if (request.authContext?.kind === 'extension') {
    await recordDeniedScopeBypass(runtime, request, scopeTags)
    reply.status(403).send({
      error: {
        code: 'SCOPE_BYPASS_DENIED',
        message: 'includeAllScopes requires the daemon master token or an unscoped local operator context.',
      },
    })
    return null
  }
  return true
}

function applyRelativeTimestampFilter(
  searchOptions: SemanticSearchOptions,
  field: 'createdAfter' | 'createdBefore',
  value: string | undefined,
  reply: FastifyReply,
): boolean {
  if (!value) return true
  const parsed = parseRelativePastTimestamp(value)
  if (!parsed) {
    reply.status(400).send({
      error: { code: 'INVALID_INPUT', message: `${field} "${value}" is not a recognised timestamp (ISO-8601, "yesterday", "5d ago", "지난주").` },
    })
    return false
  }
  searchOptions[field] = parsed.toISOString()
  return true
}

function resolveMemorySearchOptions<TOptions extends SemanticSearchOptions>(
  query: MemorySearchQueryBase,
  reply: FastifyReply,
  scopeTags: string[],
  includeAllScopes: boolean,
  options: TOptions,
): ResolvedMemorySearch<TOptions> | null {
  const requestedLimit = query.limit ?? 10
  const fetchLimit = scopeTags.length > 0 && !includeAllScopes
    ? Math.min(requestedLimit * 4, 100)
    : requestedLimit

  if (!includeAllScopes && scopeTags.length) options.scopeTags = scopeTags
  options.limit = fetchLimit
  if (query.type) options.type = query.type
  if (query.sources && query.sources.length > 0) options.sources = query.sources
  if (query.tags && query.tags.length > 0) options.tags = query.tags
  if (query.tagsLogic) options.tagsLogic = query.tagsLogic
  if (query.excludeTags && query.excludeTags.length > 0) options.excludeTags = query.excludeTags
  if (typeof query.minScore === 'number') options.minScore = query.minScore
  if (!applyRelativeTimestampFilter(options, 'createdAfter', query.createdAfter, reply)) return null
  if (!applyRelativeTimestampFilter(options, 'createdBefore', query.createdBefore, reply)) return null
  if (query.sortBy) options.sortBy = query.sortBy

  return { requestedLimit, searchOptions: options }
}


function matchesMemoryTagFilters(
  entryTags: string[] | undefined,
  query: Pick<MemoryRecentQuery, 'tags' | 'tagsLogic' | 'excludeTags'>,
): boolean {
  const tagSet = new Set((entryTags ?? []).map((tag) => tag.toLowerCase()))
  const requiredTags = (query.tags ?? []).map((tag) => tag.toLowerCase())
  const excludedTags = (query.excludeTags ?? []).map((tag) => tag.toLowerCase())

  if (excludedTags.some((tag) => tagSet.has(tag))) return false
  if (requiredTags.length === 0) return true
  if (query.tagsLogic === 'or') return requiredTags.some((tag) => tagSet.has(tag))
  return requiredTags.every((tag) => tagSet.has(tag))
}

function includeInternalAppIndex(
  query: Pick<MemoryRecentQuery | MemorySearchQuery | MemoryDocumentSearchQuery, 'tags'> & {
    documentId?: string
  },
): boolean {
  return explicitlyRequestsAppIndex({
    tags: query.tags,
    documentId: query.documentId,
  })
}

function isInternalAppIndexDocument(document: { id: string; path?: string; tags: string[] }): boolean {
  return isAppIndexMemoryEntry({
    source: 'document',
    id: document.id,
    tags: document.tags,
    path: document.path,
  })
}

function toMemoryAuditSnapshot(entry: MemoryEntry): Omit<MemoryEntry, 'score'> {
  return {
    evidence: entry.evidence,
    id: entry.id,
    content: entry.content,
    source: entry.source,
    tags: entry.tags,
  }
}

function withWritableFlag<T extends { tags?: string[] }>(entries: T[], scopeTags: string[]): Array<T & { writable: boolean }> {
  return entries.map((entry) => ({
    ...entry,
    writable: scopeTags.length === 0 || isMemoryWritableInScope(entry.tags, scopeTags),
  }))
}

function documentChunkConflict(error: unknown, reply: FastifyReply) {
  if (!(error instanceof MemoryDocumentChunkMutationError)) throw error
  return reply.status(409).send({ error: { code: error.code, message: error.message, details: { documentId: error.documentId } } })
}

async function deleteMemoryEntryById(
  runtime: RuntimeServices,
  request: FastifyRequest,
  reply: FastifyReply,
  id: string,
  reason: string | undefined,
  includeAllScopesRequested: unknown,
): Promise<unknown> {
  const scopeTags = readRequestScope(request)
  const includeAllScopes = await resolveIncludeAllScopes(
    runtime,
    request,
    reply,
    includeAllScopesRequested,
    scopeTags,
  )
  if (includeAllScopes === null) return

  try {
    const deleted = await runtime.semanticIndex.delete(id, {
      actor: 'api', reason, scopeTags: includeAllScopes || scopeTags.length === 0 ? undefined : scopeTags,
    })
    if (!deleted) return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Memory not found' } })
  } catch (error) {
    if (error instanceof MemorySelectionError && error.code === 'MEMORY_SCOPE_MISMATCH') {
      return reply.status(403).send({ error: { code: 'SCOPE_MISMATCH', message: 'Memory belongs to a different user/channel scope.' } })
    }
    return documentChunkConflict(error, reply)
  }
  return reply.status(204).send()
}

export async function memoryRoutes(app: FastifyInstance) {
  const runtime = app.runtime

  app.addHook('preValidation', async (request, reply) => {
    if (request.authContext?.kind === 'extension') {
      memoryRequestScopes.set(request, deriveExtensionMemoryScopeTags(request.authContext.tokenId))
      return
    }
    const query = parseRequestInput(reply, memoryRequestScopeQuerySchema, request.query ?? {}, 'Invalid memory scope query')
    if (!query) return reply
    memoryRequestScopes.set(request, deriveRequestScope(request, query))
  })

  app.addHook('preHandler', async (request, reply) => {
    if (request.authContext?.kind !== 'extension') return
    const path = request.routeOptions.url ?? ''
    const denied = EXTENSION_DENIED_MEMORY_ADMIN_PATHS.some(
      (prefix) => path === prefix || path.startsWith(`${prefix}/`),
    )
    if (!denied) return
    return reply.status(403).send({
      error: {
        code: 'MEMORY_ADMIN_DENIED',
        message: 'This memory administration endpoint requires the daemon master token.',
      },
    })
  })

  app.get('/memory/status', async (_request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    return { data: runtime.semanticIndex.getStatus() }
  })

  app.get<{ Querystring: MemoryLifecycleQuery }>('/memory/lifecycle', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryLifecycleQuerySchema,
        message: 'Invalid memory lifecycle query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    return {
      data: await runtime.semanticIndex.getLifecycleStatus({
        staleAfterDays: query.staleAfterDays,
        lowImportance: query.lowImportance,
      }),
    }
  })

  app.get<{ Querystring: MemoryAuditQuery }>('/memory/audit', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryAuditQuerySchema,
        message: 'Invalid memory audit query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return

    const actionFilter = (() => {
      if (!query.action) return null
      if (Array.isArray(query.action)) return new Set(query.action)
      if (typeof query.action === 'string') {
        return new Set(query.action.split(',').map((s) => s.trim()).filter(Boolean))
      }
      return null
    })()

    const sinceMs = query.since ? Date.parse(query.since) : NaN
    const untilMs = query.until ? Date.parse(query.until) : NaN
    if (query.since && Number.isNaN(sinceMs)) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: `since "${query.since}" is not a valid timestamp.` },
      })
    }
    if (query.until && Number.isNaN(untilMs)) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: `until "${query.until}" is not a valid timestamp.` },
      })
    }

    const requestedLimit = query.limit ?? 50
    const willPostFilter = Boolean(actionFilter || query.actor || query.since || query.until)
      || (scopeTags.length > 0 && !includeAllScopes)
    const fetchLimit = willPostFilter
      ? Math.min(requestedLimit * 4, 500)
      : requestedLimit

    const auditEntries = await runtime.semanticIndex.listAudit({
      memoryId: query.memoryId,
      limit: fetchLimit,
    })

    let visible = includeAllScopes ? auditEntries
      : auditEntries.map(entry => projectMemoryAuditEntry(entry, scopeTags)).filter(entry => entry !== undefined)
    if (actionFilter) {
      visible = visible.filter((entry) => actionFilter.has(entry.action))
    }
    if (query.actor) {
      visible = visible.filter((entry) => entry.actor === query.actor)
    }
    if (Number.isFinite(sinceMs)) {
      visible = visible.filter((entry) => Date.parse(entry.createdAt) >= sinceMs)
    }
    if (Number.isFinite(untilMs)) {
      visible = visible.filter((entry) => Date.parse(entry.createdAt) <= untilMs)
    }
    return { data: visible.slice(0, requestedLimit) }
  })

  app.get<{ Querystring: MemorySecurityAuditQuery }>('/memory/security-audit', {
    preValidation: zodRequestValidation({
      query: {
        schema: memorySecurityAuditQuerySchema,
        message: 'Invalid memory security audit query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
      })
    }
    if (request.authContext?.kind === 'extension') {
      return reply.status(403).send({
        error: {
          code: 'SCOPE_AUDIT_DENIED',
          message: 'Memory security audit history requires the daemon master token or an unscoped local operator context.',
        },
      })
    }
    const query = request.query
    const sinceMs = query.since ? Date.parse(query.since) : NaN
    if (query.since && Number.isNaN(sinceMs)) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: `since "${query.since}" is not a valid timestamp.` },
      })
    }

    const limit = query.limit ?? 100
    const auditEvents = runtime.auditLogger
      ? await runtime.auditLogger.query({
          event: MEMORY_SCOPE_BYPASS_DENIED_EVENT,
          since: query.since,
          limit: Math.min(limit * 4, 1000),
        })
      : []
    const filtered = auditEvents
      .filter((event) => !query.actor || event.actor === query.actor)
      .filter((event) => !query.authKind || event.authKind === query.authKind)
      .filter((event) => !query.route || event.route === query.route)
      .sort((left, right) => right.timestamp.localeCompare(left.timestamp))
      .slice(0, limit)

    return {
      data: filtered,
      meta: {
        limit,
        returned: filtered.length,
      },
    }
  })

  app.post<{ Body: MemoryMaintenanceBody }>('/memory/maintenance', {
    preValidation: zodRequestValidation({
      body: {
        schema: memoryMaintenanceRequestSchema,
        message: 'Invalid memory maintenance request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const body = request.body
    return {
      data: await runtime.semanticIndex.runMaintenance({
        staleAfterDays: body.maxAgeDays,
        lowImportance: body.maxImportance,
        dryRun: body.dryRun,
        actor: 'api',
        reason: body.reason,
      }),
    }
  })

  const resolveScopedFileMemory = (request: FastifyRequest) => {
    const scopeTags = readRequestScope(request)
    if (scopeTags.length > 0 && runtime?.fileMemoryRegistry) {
      return runtime.fileMemoryRegistry.get(scopeTags)
    }
    return runtime?.fileMemory
  }

  app.get('/memory/file', async (request, reply) => {
    const scopeTags = readRequestScope(request)
    const fileMemory = resolveScopedFileMemoryReadView(
      runtime?.fileMemory,
      runtime?.fileMemoryRegistry,
      scopeTags,
    )
    if (!fileMemory) {
      return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'File memory is not initialized' } })
    }
    const now = new Date()
    const yesterday = new Date(now)
    yesterday.setDate(yesterday.getDate() - 1)
    const [longTermMemory, todayNote, yesterdayNote, sections] = await Promise.all([
      fileMemory.readMemory(),
      fileMemory.readDailyNote(now),
      fileMemory.readDailyNote(yesterday),
      fileMemory.readMemorySections(),
    ])
    return {
      data: {
        memoryPath: fileMemory.getMemoryPath(),
        todayNotePath: fileMemory.getDailyNotePath(now),
        yesterdayNotePath: fileMemory.getDailyNotePath(yesterday),
        longTermMemory: longTermMemory ?? '',
        todayNote: todayNote ?? '',
        yesterdayNote: yesterdayNote ?? '',
        sections,
      },
    }
  })

  app.put<{ Params: MemoryFileSectionParams; Body: MemoryFileSectionUpdateBody }>('/memory/file/sections/:sectionTitle', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryFileSectionParamsSchema,
        message: 'Invalid memory file section',
      },
      body: {
        schema: memoryFileSectionUpdateSchema,
        message: 'Invalid memory file section update body',
      },
    }),
  }, async (request, reply) => {
    const fileMemory = resolveScopedFileMemory(request)
    if (!fileMemory) {
      return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'File memory is not initialized' } })
    }
    const { sectionTitle } = request.params
    const { content } = request.body
    const title = sectionTitle.trim()
    if (content.trim()) {
      await fileMemory.replaceMemorySection(title, content)
    } else {
      await fileMemory.deleteMemorySection(title)
    }
    const section = await fileMemory.readMemorySection(title)
    return {
      data: {
        title,
        content: section ?? '',
        deleted: !section,
      },
    }
  })

  app.delete<{ Params: MemoryFileSectionParams }>('/memory/file/sections/:sectionTitle', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryFileSectionParamsSchema,
        message: 'Invalid memory file section',
      },
    }),
  }, async (request, reply) => {
    const fileMemory = resolveScopedFileMemory(request)
    if (!fileMemory) {
      return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'File memory is not initialized' } })
    }
    const { sectionTitle } = request.params
    const deleted = await fileMemory.deleteMemorySection(sectionTitle.trim())
    return { data: { deleted } }
  })

  app.get<{ Querystring: MemoryRecentQuery }>('/memory/recent', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryRecentQuerySchema,
        message: 'Invalid memory recent query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    const includeSuperseded = query.includeSuperseded === true
    const includeArchived = query.includeArchived === true
    const requestedLimit = query.limit ?? 50

    const timeFilters: SemanticSearchOptions = {}
    if (!applyRelativeTimestampFilter(timeFilters, 'createdAfter', query.createdAfter, reply)) return
    if (!applyRelativeTimestampFilter(timeFilters, 'createdBefore', query.createdBefore, reply)) return

    const requestedSources = new Set(query.sources)
    const allowAppIndex = includeInternalAppIndex(query)
    const restrictScope = scopeTags.length > 0 && !includeAllScopes
    const accepts = (entry: Pick<MemoryEntry, 'id' | 'content' | 'source' | 'tags'>): boolean =>
      (!requestedSources.size || requestedSources.has(entry.source))
      && (!restrictScope || isMemoryVisibleInScope(entry.tags, scopeTags))
      && (includeSuperseded || !isMemorySuperseded(entry.tags))
      && (includeArchived || !isMemoryArchived(entry.tags))
      && (allowAppIndex || !isAppIndexMemoryEntry(entry))
      && matchesMemoryTagFilters(entry.tags, query)

    const recent = await runtime.semanticIndex.listRecentWithTimestamps(requestedLimit, {
      createdAfter: timeFilters.createdAfter,
      createdBefore: timeFilters.createdBefore,
      sortBy: query.sortBy,
      accepts,
    })

    return { data: withWritableFlag(recent, scopeTags) }
  })

  app.get<{ Querystring: MemorySearchQuery }>('/memory/search', {
    preValidation: zodRequestValidation({
      query: {
        schema: memorySearchQuerySchema,
        message: 'Invalid memory search query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    const includeSuperseded = query.includeSuperseded === true
    const includeArchived = query.includeArchived === true
    const resolvedSearch = resolveMemorySearchOptions<SemanticSearchOptions>(
      query,
      reply,
      scopeTags,
      includeAllScopes,
      {},
    )
    if (!resolvedSearch) return
    const { requestedLimit, searchOptions } = resolvedSearch
    const allowAppIndex = includeInternalAppIndex(query)
    searchOptions.limit = needsWiderSearchWindow(searchOptions)
      ? Math.min(requestedLimit * 4, 500)
      : requestedLimit
    searchOptions.scopeTags = includeAllScopes || scopeTags.length === 0 ? undefined : scopeTags
    searchOptions.asOf = query.asOf
    searchOptions.includeInactive = query.includeInactive
    searchOptions.excludeSuperseded = !includeSuperseded
    searchOptions.excludeArchived = !includeArchived
    searchOptions.excludeInternalAppIndex = !allowAppIndex

    const entries = await runtime.semanticIndex.search(query.query, searchOptions)
    const data = filterAppIndexEntries(entries, allowAppIndex).filter(entry =>
      (includeSuperseded || !isMemorySuperseded(entry.tags))
      && (includeArchived || !isMemoryArchived(entry.tags))
      && (!searchOptions.scopeTags || isMemoryVisibleInScope(entry.tags, searchOptions.scopeTags)),
    ).slice(0, requestedLimit)

    return { data: withWritableFlag(data, scopeTags) }
  })

  app.get<{ Querystring: MemoryGraphPageQuery }>('/memory/graph/page', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryGraphPageQuerySchema,
        message: 'Invalid memory graph page query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    if (scopeTags.length > 0) {
      return reply.status(403).send({
        error: {
          code: 'MEMORY_GRAPH_SCOPE_UNSUPPORTED',
          message: 'Memory graph pages require an unscoped administrator until graph projection is scope-aware.',
        },
      })
    }
    const page = await runtime.semanticIndex.getGraphWikiPage({
      query: query.query,
      nodeId: query.id,
      limit: query.limit,
      evidenceLimit: query.evidenceLimit,
    })
    return { data: page }
  })

  app.get<{ Querystring: MemoryGraphAuditQuery }>('/memory/graph/audit', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryGraphAuditQuerySchema,
        message: 'Invalid memory graph audit query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    if (scopeTags.length > 0 && !includeAllScopes) {
      return reply.status(403).send({
        error: {
          code: 'SCOPE_BYPASS_REQUIRED',
          message: 'Graph audit is global; includeAllScopes requires the daemon master token or an unscoped local operator context.',
        },
      })
    }

    const report: MemoryGraphQualityReport = await runtime.semanticIndex.inspectGraphQuality({
      limit: query.limit,
      signalLimit: query.signalLimit,
      lowConfidenceThreshold: query.lowConfidenceThreshold,
      staleAfterDays: query.staleAfterDays,
    })
    return { data: report }
  })

  app.post<{ Body: MemoryGraphRepairBody }>('/memory/graph/repair', {
    preValidation: zodRequestValidation({
      body: {
        schema: memoryGraphRepairRequestSchema,
        message: 'Invalid memory graph repair request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const body = request.body
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, body.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    if (scopeTags.length > 0 && !includeAllScopes) {
      return reply.status(403).send({
        error: {
          code: 'SCOPE_BYPASS_REQUIRED',
          message: 'Graph repair is global; includeAllScopes requires the daemon master token or an unscoped local operator context.',
        },
      })
    }

    const result: MemoryGraphRepairResult = await runtime.semanticIndex.repairGraphQuality({
      dryRun: body.dryRun,
      limit: body.limit,
      signalLimit: body.signalLimit,
      lowConfidenceThreshold: body.lowConfidenceThreshold,
      staleAfterDays: body.staleAfterDays,
    })
    if (!result.dryRun && (result.applied.prunedNodes > 0 || result.applied.prunedEdges > 0)) {
      await runtime.semanticIndex.recordAudit({
        memoryId: '__memory_graph__',
        action: 'maintenance',
        actor: 'api',
        reason: body.reason ?? 'memory graph safe repair',
      })
    }
    return { data: result }
  })

  app.post<{ Body: MemoryGraphRepairDecisionBody }>('/memory/graph/repair/decision', {
    preValidation: zodRequestValidation({
      body: {
        schema: memoryGraphRepairDecisionRequestSchema,
        message: 'Invalid memory graph repair decision request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const body = request.body
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, body.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return

    try {
      const result: MemoryGraphRepairDecisionResult = await runtime.semanticIndex.applyGraphRepairDecision({
        action: body.action,
        winnerMemoryId: body.winnerMemoryId,
        supersededMemoryIds: body.supersededMemoryIds,
        proposalId: body.proposalId,
        dryRun: body.dryRun,
        reason: body.reason,
        actor: 'api',
        scopeTags: includeAllScopes ? undefined : scopeTags,
      })
      return { data: result }
    } catch (error) {
      if (error instanceof MemorySelectionError && error.code === 'MEMORY_SCOPE_MISMATCH') {
        return reply.status(403).send({ error: { code: 'SCOPE_MISMATCH', message: error.message } })
      }
      return documentChunkConflict(error, reply)
    }
  })

  app.get<{ Querystring: MemoryDocumentSearchQuery }>('/memory/documents/search', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryDocumentSearchQuerySchema,
        message: 'Invalid memory document search query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    const resolvedSearch = resolveMemorySearchOptions(
      query,
      reply,
      scopeTags,
      includeAllScopes,
      { documentId: query.documentId } as SemanticSearchOptions,
    )
    if (!resolvedSearch) return
    const { requestedLimit, searchOptions } = resolvedSearch
    const allowAppIndex = includeInternalAppIndex(query)
    searchOptions.excludeInternalAppIndex = !allowAppIndex
    if (!needsWiderSearchWindow(searchOptions)) {
      searchOptions.limit = requestedLimit
    } else if (!allowAppIndex) {
      searchOptions.limit = Math.min((searchOptions.limit ?? requestedLimit) * 4, 500)
    }

    const raw = await runtime.semanticIndex.searchDocuments(query.query, searchOptions)
    let filtered = filterAppIndexEntries(raw, allowAppIndex)
    if (scopeTags.length > 0 && !includeAllScopes) {
      filtered = filtered.filter((chunk) => isMemoryVisibleInScope(chunk.tags, scopeTags))
    }
    return { data: filtered.slice(0, requestedLimit) }
  })

  app.get<{ Querystring: MemoryDocumentListQuery }>('/memory/documents', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryDocumentListQuerySchema,
        message: 'Invalid memory document list query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    const requestedLimit = query.limit ?? 50
    const fetchLimit = Math.min(requestedLimit * 4, 500)
    const documents = await runtime.semanticIndex.listDocuments({
      query: query.query,
      limit: fetchLimit,
      includeRevision: true,
    })
    let filtered = documents.filter((doc) => !isInternalAppIndexDocument(doc))
    if (scopeTags.length > 0 && !includeAllScopes) {
      filtered = filtered.filter((doc) => isMemoryVisibleInScope(doc.tags, scopeTags))
    }
    return { data: filtered.slice(0, requestedLimit) }
  })

  app.post<{ Body: MemoryCreateBody }>('/memory', {
    preValidation: zodRequestValidation({
      body: {
        schema: memoryCreateRequestSchema,
        message: 'Invalid memory create request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const body = request.body
    const { content, source, tags } = body
    const scopeTags = readRequestScope(request)
    const finalTags = attachScopeTags(tags ?? [], scopeTags)
    const { randomUUID } = await import('node:crypto')
    const id = randomUUID()
    try {
      await runtime.semanticIndex.add({
        id,
        content,
        source: source ?? 'user',
        evidence: body.evidence,
        tags: finalTags,
      }, body.sourceRevisions ? { sourceRevisions: body.sourceRevisions } : undefined)
    } catch (error) {
      if (!(error instanceof MemoryEvidenceRetractedError)) throw error
      return reply.status(409).send({ error: { code: 'MEMORY_EVIDENCE_RETRACTED', message: error.message } })
    }
    const created = await runtime.semanticIndex.get(id)
    await runtime.semanticIndex.recordAudit({
      memoryId: id,
      action: 'created',
      actor: 'api',
      reason: body.reason,
      after: created ? toMemoryAuditSnapshot(created) : {
        id,
        content,
        source: source ?? 'user',
        tags: finalTags,
      },
    })
    return { data: { id } }
  })

  app.get<{ Querystring: MemoryPinnedQuery }>('/memory/pinned', {
    preValidation: zodRequestValidation({
      query: {
        schema: memoryPinnedQuerySchema,
        message: 'Invalid memory pinned query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    const pinned = await runtime.semanticIndex.listPinned(query.limit ?? 50, {
      scopeTags: includeAllScopes ? undefined : scopeTags,
      accepts: entry => !isAppIndexMemoryEntry(entry),
    })
    return { data: withWritableFlag(pinned, scopeTags) }
  })

  app.post<{ Params: MemoryEntryIdParams }>('/memory/:id/pin', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryEntryIdParamsSchema,
        message: 'Invalid memory id',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const params = request.params
    const existing = await runtime.semanticIndex.get(params.id)
    if (!existing) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Memory not found' } })
    }
    const scopeTags = readRequestScope(request)
    if (scopeTags.length > 0 && !isMemoryWritableInScope(existing.tags, scopeTags)) {
      return reply.status(403).send({
        error: {
          code: 'SCOPE_MISMATCH',
          message: 'Memory belongs to a different user/channel scope.',
        },
      })
    }
    await runtime.semanticIndex.pin(existing.id)
    const after = await runtime.semanticIndex.get(existing.id)
    await runtime.semanticIndex.recordAudit({
      memoryId: existing.id,
      action: 'updated',
      actor: 'api',
      reason: 'Pinned from REST API',
      before: toMemoryAuditSnapshot(existing),
      after: after ? toMemoryAuditSnapshot(after) : toMemoryAuditSnapshot(existing),
    })
    return { data: { pinned: true } }
  })

  app.delete<{ Params: MemoryEntryIdParams }>('/memory/:id/pin', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryEntryIdParamsSchema,
        message: 'Invalid memory id',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const params = request.params
    const existing = await runtime.semanticIndex.get(params.id)
    if (!existing) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Memory not found' } })
    }
    const scopeTags = readRequestScope(request)
    if (scopeTags.length > 0 && !isMemoryWritableInScope(existing.tags, scopeTags)) {
      return reply.status(403).send({
        error: {
          code: 'SCOPE_MISMATCH',
          message: 'Memory belongs to a different user/channel scope.',
        },
      })
    }
    await runtime.semanticIndex.unpin(existing.id)
    const after = await runtime.semanticIndex.get(existing.id)
    await runtime.semanticIndex.recordAudit({
      memoryId: existing.id,
      action: 'updated',
      actor: 'api',
      reason: 'Unpinned from REST API',
      before: toMemoryAuditSnapshot(existing),
      after: after ? toMemoryAuditSnapshot(after) : toMemoryAuditSnapshot(existing),
    })
    return { data: { pinned: false } }
  })

  app.put<{ Params: MemoryEntryIdParams; Body: MemoryUpdateBody }>('/memory/:id', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryEntryIdParamsSchema,
        message: 'Invalid memory id',
      },
      body: {
        schema: memoryUpdateRequestSchema,
        message: 'Invalid memory update request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const params = request.params
    const body = request.body
    const existing = await runtime.semanticIndex.get(params.id)
    if (!existing) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Memory not found' } })
    }
    const scopeTags = readRequestScope(request)
    if (scopeTags.length > 0 && !isMemoryWritableInScope(existing.tags, scopeTags)) {
      return reply.status(403).send({
        error: {
          code: 'SCOPE_MISMATCH',
          message: 'Memory belongs to a different user/channel scope.',
        },
      })
    }
    const existingScopeTags = (existing.tags ?? []).filter((tag) =>
      tag.toLowerCase().startsWith('scope:'),
    )
    const baseTags = body.tags ?? existing.tags
    const finalTags = attachScopeTags(baseTags, existingScopeTags)
    let updated: MemoryEntry | null
    try {
      updated = body.expectedRevision !== undefined && body.expectedRevision !== existing.revision
        ? null
        : await runtime.semanticIndex.commitMemoryEdit({
          expected: existing,
          actor: 'api',
          reason: body.reason,
          ...(body.evidence?.origin === 'user' && body.evidence.status === 'active' && body.evidence.sourceIds.length === 0
            ? { userConfirmedEvidence: true } : {}),
          replacement: {
            content: body.content,
            evidence: body.evidence,
            source: body.source ?? existing.source,
            tags: finalTags,
          },
        })
    } catch (error) {
      return documentChunkConflict(error, reply)
    }
    if (!updated) {
      return reply.status(409).send({ error: { code: 'MEMORY_EDIT_CONFLICT', message: 'Memory changed since it was read. Read the current record before editing it again.' } })
    }
    return { data: updated }
  })

  app.delete<{ Params: MemoryEntryIdParams; Querystring: MemoryDeleteQuery }>('/memory/:id', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryEntryIdParamsSchema,
        message: 'Invalid memory id',
      },
      query: {
        schema: memoryDeleteQuerySchema,
        message: 'Invalid memory delete query',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const params = request.params
    const query = request.query
    return deleteMemoryEntryById(
      runtime,
      request,
      reply,
      params.id,
      query.reason,
      query.includeAllScopes,
    )
  })

  app.post<{ Body: MemoryDeleteBody }>('/memory/delete', {
    preValidation: zodRequestValidation({
      body: {
        schema: memoryDeleteRequestSchema,
        message: 'Invalid memory delete request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const body = request.body
    return deleteMemoryEntryById(
      runtime,
      request,
      reply,
      body.id,
      body.reason,
      body.includeAllScopes,
    )
  })

  app.post<{ Body: MemoryDocumentIngestBody }>('/memory/documents', {
    preValidation: zodRequestValidation({
      body: {
        schema: memoryDocumentIngestRequestSchema,
        message: 'Invalid memory document ingest request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const scopeTags = readRequestScope(request)
    const { expectedRevision, ...documentInput } = request.body
    if (expectedRevision !== undefined && !documentInput.id?.trim()) {
      return reply.status(400).send({ error: { code: 'INVALID_REQUEST', message: 'Document id is required when supplying an expected revision.' } })
    }
    const finalTags = attachScopeTags(documentInput.tags ?? [], scopeTags)
    try {
      const document = await runtime.semanticIndex.ingestDocument({
        ...documentInput,
        tags: finalTags.length > 0 ? finalTags : undefined,
      }, { scopeTags, expectedRevision })
      return { data: document }
    } catch (error) {
      return replyDocumentWriteFailure(reply, error)
    }
  })

  app.get<{ Params: MemoryDocumentIdParams; Querystring: { includeAllScopes?: string | boolean } }>('/memory/documents/:id', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryDocumentIdParamsSchema,
        message: 'Invalid memory document id',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const params = request.params
    const query = request.query
    const scopeTags = readRequestScope(request)
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    const document = await runtime.semanticIndex.getDocument(params.id, { includeRevision: true })
    if (!document) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Document not found' } })
    }
    if (isInternalAppIndexDocument(document)) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Document not found' } })
    }
    if (scopeTags.length > 0 && !includeAllScopes && !isMemoryVisibleInScope(document.tags, scopeTags)) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Document not found' } })
    }
    return { data: document }
  })

  app.delete<{ Params: MemoryDocumentIdParams; Querystring: MemoryDocumentDeleteQuery }>('/memory/documents/:id', {
    preValidation: zodRequestValidation({
      params: {
        schema: memoryDocumentIdParamsSchema,
        message: 'Invalid memory document id',
      },
      query: {
        schema: memoryDocumentDeleteQuerySchema,
        message: 'Invalid memory document revision',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const params = request.params
    const scopeTags = readRequestScope(request)
    const document = await runtime.semanticIndex.getDocument(params.id, { includeRevision: true })
    if (!document || isInternalAppIndexDocument(document)) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Document not found' } })
    }
    if (scopeTags.length > 0 && !isMemoryWritableInScope(document.tags, scopeTags)) {
      return reply.status(403).send({
        error: {
          code: 'SCOPE_MISMATCH',
          message: 'Document belongs to a different user/channel scope.',
        },
      })
    }
    let deleted: boolean
    const { expectedRevision } = request.query
    try {
      deleted = await runtime.semanticIndex.deleteDocument(params.id, {
        scopeTags, expectedRevision: expectedRevision ?? document.revision,
      })
    } catch (error) {
      return replyDocumentWriteFailure(reply, error)
    }
    if (!deleted) {
      return reply.status(404).send({ error: { code: 'NOT_FOUND', message: 'Document not found' } })
    }
    return reply.status(204).send()
  })

  app.post('/memory/reindex', async (_request, reply) => {
    if (!runtime) {
      return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    }

    const status = runtime.semanticIndex.getStatus()
    if (status.status === 'disabled') {
      return reply.status(409).send({
        error: {
          code: 'INVALID_STATE',
          message: 'Semantic memory is disabled. Configure memory.embeddingProvider and memory.embeddingModel first.',
        },
      })
    }
    if (status.status === 'backfilling') {
      return reply.status(409).send({
        error: {
          code: 'INVALID_STATE',
          message: 'Semantic memory is already backfilling.',
        },
      })
    }

    try {
      const started = runtime.semanticIndex.startBackgroundReindex()
      if (!started) {
        return reply.status(409).send({
          error: {
            code: 'INVALID_STATE',
            message: 'Semantic reindex is already in progress.',
          },
        })
      }

      return reply.status(202).send({
        data: {
          started: true,
          status: runtime.semanticIndex.getStatus(),
        },
      })
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      const statusCode = /unavailable/i.test(message) ? 503 : 409
      return reply.status(statusCode).send({
        error: {
          code: statusCode === 503 ? 'SERVICE_UNAVAILABLE' : 'INVALID_STATE',
          message,
        },
      })
    }
  })

  app.get('/memory/audit/stream', async (request, reply) => {
    if (!runtime?.semanticIndex || typeof runtime.semanticIndex.subscribeAudit !== 'function') {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Audit stream is not available' },
      })
    }
    const scopeTags = readRequestScope(request)
    const rawQuery = request.query
    const queryRaw = (rawQuery as Record<string, unknown> | undefined) ?? {}
    const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, queryRaw.includeAllScopes, scopeTags)
    if (includeAllScopes === null) return
    const actionsParam = typeof queryRaw.actions === 'string' ? queryRaw.actions : undefined
    const actorsParam = typeof queryRaw.actors === 'string' ? queryRaw.actors : undefined
    const memoryIdsParam = typeof queryRaw.memoryIds === 'string' ? queryRaw.memoryIds : undefined
    const actionsFilter = actionsParam
      ? new Set(actionsParam.split(',').map((s) => s.trim()).filter(Boolean))
      : null
    const actorsFilter = actorsParam
      ? new Set(actorsParam.split(',').map((s) => s.trim()).filter(Boolean))
      : null
    const memoryIdsFilter = memoryIdsParam
      ? new Set(memoryIdsParam.split(',').map((s) => s.trim()).filter(Boolean))
      : null

    reply.raw.setHeader('Content-Type', 'text/event-stream')
    reply.raw.setHeader('Cache-Control', 'no-cache')
    reply.raw.setHeader('Connection', 'keep-alive')
    reply.raw.flushHeaders?.()
    reply.raw.write(': memory audit stream\n\n')

    const send = (event: string, data: unknown) => {
      try {
        reply.raw.write(`event: ${event}\n`)
        reply.raw.write(`data: ${JSON.stringify(data)}\n\n`)
      } catch {
      }
    }

    const unsubscribe = runtime.semanticIndex.subscribeAudit((observed) => {
        const entry = includeAllScopes ? observed : projectMemoryAuditEntry(observed, scopeTags)
        if (!entry) return
        if (actionsFilter && !actionsFilter.has(entry.action)) return
        if (actorsFilter && !actorsFilter.has(entry.actor)) return
        if (memoryIdsFilter && !memoryIdsFilter.has(entry.memoryId)) return
        send('audit', {
          id: entry.id,
          memoryId: entry.memoryId,
          action: entry.action,
          actor: entry.actor,
          reason: entry.reason,
          createdAt: entry.createdAt,
        })
      })

    const keepalive = setInterval(() => {
      try { reply.raw.write(': keepalive\n\n') } catch {}
    }, 15_000)
    keepalive.unref?.()

    request.raw.on('close', () => {
      clearInterval(keepalive)
      unsubscribe()
      try { reply.raw.end() } catch {}
    })
  })

  app.post<{
    Params: { scope: string }
    Body: MemoryScopeTransferBody
  }>('/memory/scopes/:scope/transfer', {
    preValidation: zodRequestValidation({
      body: {
        schema: memoryScopeTransferRequestSchema,
        message: 'Invalid memory scope transfer request body',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
      })
    }
    const params = request.params
    const body = request.body
    const fromRaw = params.scope?.trim() ?? ''
    const targetRaw = (body?.target ?? '').trim()
    if (!fromRaw || !targetRaw) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: 'Both source scope and `target` are required.' },
      })
    }
    const normalizeScope = (raw: string, options?: { allowGlobal?: boolean }) => {
      const lower = raw.toLowerCase()
      if (options?.allowGlobal && (lower === 'global' || lower === 'scope:global')) {
        return 'global'
      }
      const tag = lower.startsWith('scope:') ? lower : `scope:${lower}`
      if (!isMemoryScopeTag(tag)) return null
      return tag
    }
    const fromTag = normalizeScope(fromRaw, { allowGlobal: true })
    const toTag = normalizeScope(targetRaw)
    if (!fromTag || !toTag) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: 'Source must be global or a user/channel/session/group tag; target must be a user/channel/session/group tag.' },
      })
    }
    if (fromTag === toTag) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: 'Source and target scopes must differ.' },
      })
    }

    const dryRun = body?.dryRun !== false
    const includeFile = body?.includeFile === true
    const includeReminders = body?.includeReminders !== false
    const fromGlobal = fromTag === 'global'
    const requestedIds = new Set((body?.ids ?? []).map((id) => id.trim()).filter(Boolean))
    const requestedLimit = typeof body?.limit === 'number' && Number.isFinite(body.limit)
      ? Math.min(Math.max(Math.floor(body.limit), 1), 10_000)
      : undefined

    if (!dryRun && fromGlobal && body?.confirmGlobal !== true) {
      return reply.status(400).send({
        error: {
          code: 'CONFIRMATION_REQUIRED',
          message: 'Migrating global memories requires confirmGlobal:true after reviewing a dry run.',
        },
      })
    }

    let pendingReminders: Array<{ id: string; scopeTags: string[]; dueAt: string; content: string; channelType?: string; chatId?: string }> = []
    if (includeReminders && runtime.remindersStore) {
      try {
        const list = await runtime.remindersStore.list()
        pendingReminders = list
          .filter((reminder) => !reminder.firedAt && !reminder.cancelledAt)
          .filter((reminder) => {
            if (fromGlobal) return !hasScopeTag(reminder.scopeTags)
            return reminder.scopeTags?.some((tag) => tag.toLowerCase() === fromTag)
          })
      } catch {
      }
    }

    const fromBucketKey = (() => {
      if (fromGlobal) return undefined
      if (fromTag.startsWith('scope:user:')) return `user-${fromTag.slice('scope:user:'.length)}`
      if (fromTag.startsWith('scope:channel:')) return `channel-${fromTag.slice('scope:channel:'.length).replace(':', '-')}`
      return undefined
    })()
    const toBucketKey = (() => {
      if (toTag.startsWith('scope:user:')) return `user-${toTag.slice('scope:user:'.length)}`
      if (toTag.startsWith('scope:channel:')) return `channel-${toTag.slice('scope:channel:'.length).replace(':', '-')}`
      return undefined
    })()
    const canMoveFile = includeFile && fromBucketKey && toBucketKey

    const transfer = await runtime.semanticIndex.transferMemoryScope({
      from: fromTag, to: toTag, dryRun, ids: [...requestedIds], limit: requestedLimit,
      reason: body?.reason ?? `transfer ${fromTag} → ${toTag}`,
    })
    if (dryRun) {
      return {
        data: {
          dryRun: true,
          globalSource: fromGlobal,
          fromScope: fromTag,
          toScope: toTag,
          matchedSemanticMemories: transfer.matched,
          wouldRetagSemanticMemories: transfer.selected,
          wouldUpdateReminders: pendingReminders.length,
          wouldMoveFileBucket: canMoveFile ? `${fromBucketKey} → ${toBucketKey}` : null,
          limited: transfer.selected < transfer.matched,
          requiresConfirmGlobal: fromGlobal,
          sampleSemanticIds: transfer.sampleIds,
          sampleReminderIds: pendingReminders.slice(0, 50).map((reminder) => reminder.id),
        },
      }
    }

    let retaggedReminders = 0
    if (includeReminders && runtime.remindersStore) {
      for (const reminder of pendingReminders) {
        try {
          const newScope = Array.from(new Set([
            ...(fromGlobal ? (reminder.scopeTags ?? []) : reminder.scopeTags.filter((tag) => tag.toLowerCase() !== fromTag)),
            toTag,
          ]))
          await runtime.remindersStore.cancel(reminder.id, `transfer ${fromTag} → ${toTag}`)
          await runtime.remindersStore.add({
            dueAt: reminder.dueAt,
            content: reminder.content,
            scopeTags: newScope,
            channelType: reminder.channelType,
            chatId: reminder.chatId,
          })
          retaggedReminders += 1
        } catch {
        }
      }
    }

    let fileBucketMoved = false
    if (canMoveFile && runtime.fileMemoryRegistry?.renameScope) {
      try {
        fileBucketMoved = await runtime.fileMemoryRegistry.renameScope(fromBucketKey!, toBucketKey!)
      } catch {
      }
    }

    return {
      data: {
        dryRun: false,
        globalSource: fromGlobal,
        fromScope: fromTag,
        toScope: toTag,
        matchedSemanticMemories: transfer.matched,
        retaggedSemanticMemories: transfer.selected,
        retaggedReminders,
        fileBucketMoved,
      },
    }
  })

  app.delete<{
    Params: { scope: string }
    Querystring: { confirm?: string | boolean; reason?: string; includeFile?: string | boolean }
  }>('/memory/scopes/:scope', async (request, reply) => {
    if (!runtime) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
      })
    }
    const deleteParams = request.params
    const deleteQuery = request.query
    const rawScope = deleteParams.scope?.trim() ?? ''
    if (!rawScope) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: 'Scope tag is required.' },
      })
    }
    const lower = rawScope.toLowerCase()
    const scopeTag = lower.startsWith('scope:') ? lower : `scope:${lower}`
    if (!isMemoryScopeTag(scopeTag)) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: `Scope ${rawScope} must target a user, channel, session, or group.` },
      })
    }

    const confirm = deleteQuery.confirm === true
      || deleteQuery.confirm === 'true'
      || deleteQuery.confirm === '1'

    let matchedReminders: Array<{ id: string }> = []
    if (runtime.remindersStore) {
      try {
        const all = await runtime.remindersStore.list()
        matchedReminders = all
          .filter((reminder) => !reminder.firedAt && !reminder.cancelledAt)
          .filter((reminder) =>
            reminder.scopeTags?.some((tag) => tag.toLowerCase() === scopeTag),
          )
      } catch {
      }
    }

    const includeFile = deleteQuery.includeFile === true
      || deleteQuery.includeFile === 'true'
      || deleteQuery.includeFile === '1'

    const sanitizeBucketSegment = (value: string): string =>
      value.toLowerCase().replace(/[^a-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '')
    const fileBucketKey = (() => {
      if (!includeFile || !runtime.fileMemoryRegistry) return undefined
      if (scopeTag.startsWith('scope:user:')) {
        const segment = sanitizeBucketSegment(scopeTag.slice('scope:user:'.length))
        return segment ? `user-${segment}` : undefined
      }
      if (scopeTag.startsWith('scope:channel:')) {
        const rest = scopeTag.slice('scope:channel:'.length).replace(':', '-')
        const segment = sanitizeBucketSegment(rest)
        return segment ? `channel-${segment}` : undefined
      }
      return undefined
    })()

    if (!confirm) {
      const wouldDeleteSemanticMemories = await runtime.semanticIndex.deleteScopeMemories(scopeTag, { dryRun: true })
      return {
        data: {
          dryRun: true,
          scope: scopeTag,
          wouldDeleteSemanticMemories,
          wouldCancelReminders: matchedReminders.length,
          wouldDeleteFileBucket: fileBucketKey ?? null,
        },
      }
    }

    const deletedSemantic = await runtime.semanticIndex.deleteScopeMemories(scopeTag, {
      dryRun: false, reason: deleteQuery.reason ?? `bulk-delete scope ${scopeTag}`,
    })
    let cancelledReminders = 0
    if (runtime.remindersStore) {
      for (const reminder of matchedReminders) {
        try {
          const result = await runtime.remindersStore.cancel(reminder.id, `bulk-delete scope ${scopeTag}`)
          if (result) cancelledReminders += 1
        } catch {
        }
      }
    }
    let fileBucketDeleted = false
    if (fileBucketKey && runtime.fileMemoryRegistry?.deleteScope) {
      try {
        fileBucketDeleted = await runtime.fileMemoryRegistry.deleteScope(fileBucketKey)
      } catch {
      }
    }

    return {
      data: {
        dryRun: false,
        scope: scopeTag,
        deletedSemanticMemories: deletedSemantic,
        cancelledReminders,
        fileBucketDeleted,
      },
    }
  })

  app.get('/memory/scopes', async (_request, reply) => {
    if (!runtime) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
      })
    }

    const fileScopes = runtime.fileMemoryRegistry?.list().map((entry) => entry.key)
      ?? (runtime.fileMemory ? ['global'] : [])

    const counts: Record<string, number> = {}
    let untagged = 0
    try {
      const all = await runtime.semanticIndex.listRecent(5000)
      for (const entry of all) {
        const scopeTags = (entry.tags ?? []).filter((tag) =>
          isMemoryScopeTag(tag),
        )
        if (scopeTags.length === 0) {
          untagged += 1
          continue
        }
        for (const tag of scopeTags) {
          counts[tag] = (counts[tag] ?? 0) + 1
        }
      }
    } catch {
    }

    const semanticScopes = Object.entries(counts)
      .map(([scope, count]) => ({ scope, count }))
      .sort((a, b) => b.count - a.count)

    const reminderCounts: Record<string, number> = {}
    if (runtime.remindersStore) {
      try {
        const list = await runtime.remindersStore.list()
        for (const reminder of list) {
          if (reminder.firedAt || reminder.cancelledAt) continue
          for (const tag of reminder.scopeTags ?? []) {
            const lower = tag.toLowerCase()
            if (isMemoryScopeTag(lower)) {
              reminderCounts[tag] = (reminderCounts[tag] ?? 0) + 1
            }
          }
        }
      } catch {}
    }

    return {
      data: {
        fileScopes,
        semanticScopes,
        untaggedSemanticEntries: untagged,
        pendingReminders: Object.entries(reminderCounts)
          .map(([scope, count]) => ({ scope, count }))
          .sort((a, b) => b.count - a.count),
      },
    }
  })

  app.post('/memory/dreaming/run', async (_request, reply) => {
    if (!runtime?.dreaming) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Dreaming engine is not initialized' },
      })
    }
    if (typeof runtime.dreaming.consolidate !== 'function') {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Dreaming consolidate is not available' },
      })
    }
    try {
      const result = await runtime.dreaming.consolidate()
      if (result.skipped) {
        return reply.status(409).send({
          error: { code: 'INVALID_STATE', message: 'Dreaming consolidation already in progress.' },
        })
      }
      return { data: { result, lastRun: runtime.dreaming.getLastRun?.() } }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      return reply.status(500).send({
        error: { code: 'DREAMING_FAILED', message },
      })
    }
  })

  app.get('/memory/dreaming/last', async (_request, reply) => {
    if (!runtime?.dreaming) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Dreaming engine is not initialized' },
      })
    }
    const snapshot = runtime.dreaming.getLastRun?.()
    if (!snapshot) {
      return { data: null }
    }
    return { data: snapshot }
  })

  app.get<{ Querystring: MemoryHotQuery }>(
    '/memory/hot',
    {
      preValidation: zodRequestValidation({
        query: { schema: memoryHotQuerySchema, message: 'Invalid memory hot query' },
      }),
    },
    async (request, reply) => {
      if (!runtime) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
        })
      }
      if (typeof runtime.semanticIndex.listHotMemories !== 'function') {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Access counter is not available on this index' },
        })
      }
      const scopeTags = readRequestScope(request)
      const query = request.query
      const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
      if (includeAllScopes === null) return
      const limit = Math.max(1, Math.min(query.limit ?? 20, 200))
      const raw = await runtime.semanticIndex.listHotMemories(limit, { scopeTags: includeAllScopes ? undefined : scopeTags })
      const visible = raw
        .filter((entry) => !isMemoryArchived(entry.tags) && !isMemorySuperseded(entry.tags))
        .filter((entry) => includeAllScopes || isMemoryVisibleInScope(entry.tags, scopeTags))
        .slice(0, limit)
      return {
        data: visible.map((entry) => ({
          id: entry.id,
          content: entry.content,
          source: entry.source,
          tags: entry.tags,
          accessCount: entry.accessCount,
          lastAccessedAt: entry.lastAccessedAt,
        })),
      }
    },
  )

  app.post<{ Params: MemoryEntryIdParams }>(
    '/memory/:id/access',
    {
      preValidation: zodRequestValidation({
        params: { schema: memoryEntryIdParamsSchema, message: 'Invalid memory id' },
      }),
    },
    async (request, reply) => {
      if (!runtime) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
        })
      }
      if (typeof runtime.semanticIndex.recordAccess !== 'function') {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Access counter is not available on this index' },
        })
      }
      const params = request.params
      const id = params.id
      const scopeTags = readRequestScope(request)
      const existing = await runtime.semanticIndex.get(id)
      if (!existing) {
        return reply.status(404).send({
          error: { code: 'NOT_FOUND', message: `Memory "${id}" not found.` },
        })
      }
      if (scopeTags.length > 0 && !isMemoryWritableInScope(existing.tags, scopeTags)) {
        return reply.status(404).send({
          error: { code: 'NOT_FOUND', message: `Memory "${id}" not found.` },
        })
      }
      await runtime.semanticIndex.recordAccess([id])
      const stats = typeof runtime.semanticIndex.getAccessStats === 'function'
        ? await runtime.semanticIndex.getAccessStats(id)
        : null
      return { data: { id, accessCount: stats?.accessCount ?? null, lastAccessedAt: stats?.lastAccessedAt ?? null } }
    },
  )

  app.get<{ Params: MemoryEntryIdParams }>(
    '/memory/:id/access',
    {
      preValidation: zodRequestValidation({
        params: { schema: memoryEntryIdParamsSchema, message: 'Invalid memory id' },
      }),
    },
    async (request, reply) => {
      if (!runtime) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
        })
      }
      if (typeof runtime.semanticIndex.getAccessStats !== 'function') {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Access counter is not available on this index' },
        })
      }
      const params = request.params
      const id = params.id
      const scopeTags = readRequestScope(request)
      const existing = await runtime.semanticIndex.get(id)
      if (!existing) {
        return reply.status(404).send({
          error: { code: 'NOT_FOUND', message: `Memory "${id}" not found.` },
        })
      }
      if (scopeTags.length > 0 && !isMemoryVisibleInScope(existing.tags, scopeTags)) {
        return reply.status(404).send({
          error: { code: 'NOT_FOUND', message: `Memory "${id}" not found.` },
        })
      }
      const stats = await runtime.semanticIndex.getAccessStats(id)
      return { data: { id, accessCount: stats?.accessCount ?? 0, lastAccessedAt: stats?.lastAccessedAt ?? null } }
    },
  )

  app.get('/memory/health', async (_request, reply) => {
    if (!runtime) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
      })
    }
    const semanticStatus = runtime.semanticIndex.getStatus()
    let lifecycle: Record<string, number | undefined> = {}
    try {
      const result = await runtime.semanticIndex.getLifecycleStatus({})
      lifecycle = {
        totalMemories: result.totalMemories,
        conversationMemories: result.conversationMemories,
        documentMemories: result.documentMemories,
        userMemories: result.userMemories,
        staleConversationMemories: result.staleConversationMemories,
        pruneCandidateMemories: result.pruneCandidateMemories,
        pendingEmbeddings: result.pendingEmbeddings,
        failedEmbeddings: result.failedEmbeddings,
      }
    } catch (error) {
      lifecycle = { errorMessage: undefined }
      void error
    }

    const fileMemoryScopes = runtime.fileMemoryRegistry?.list().map((entry) => entry.key)
      ?? (runtime.fileMemory ? ['global'] : [])

    let pendingReminders = 0
    if (runtime.remindersStore) {
      try {
        const all = await runtime.remindersStore.list()
        pendingReminders = all.filter((reminder) => !reminder.firedAt && !reminder.cancelledAt).length
      } catch {
        pendingReminders = -1
      }
    }

    return {
      data: {
        semantic: {
          status: semanticStatus.status,
          model: semanticStatus.indexedModel ?? semanticStatus.configuredModel,
          backend: semanticStatus.vectorBackend,
          backendAvailable: semanticStatus.backendAvailable,
          pending: semanticStatus.pendingCount,
          failed: semanticStatus.failedCount,
          lastError: semanticStatus.lastError,
        },
        lifecycle,
        fileMemory: {
          scopeCount: fileMemoryScopes.length,
          scopes: fileMemoryScopes.slice(0, 50),
        },
        reminders: {
          configured: Boolean(runtime.remindersStore),
          pending: pendingReminders,
        },
      },
    }
  })

  app.get('/memory/reminders', async (request, reply) => {
    if (!runtime?.remindersStore) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Reminders store is not initialized' },
      })
    }
    const scopeTags = readRequestScope(request)
    const list = scopeTags.length > 0
      ? await runtime.remindersStore.listForScope(scopeTags)
      : await runtime.remindersStore.list()
    return {
      data: list
        .filter((reminder) => !reminder.firedAt && !reminder.cancelledAt)
        .map((reminder) => ({
          id: reminder.id,
          dueAt: reminder.dueAt,
          content: reminder.content,
          channelType: reminder.channelType,
          chatId: reminder.chatId,
          createdAt: reminder.createdAt,
        })),
    }
  })

  app.post<{ Body: { when: string; content: string } }>('/memory/reminders', async (request, reply) => {
    if (!runtime?.remindersStore) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Reminders store is not initialized' },
      })
    }
    const body = request.body ?? ({} as { when?: unknown; content?: unknown })
    const when = typeof body.when === 'string' ? body.when : ''
    const content = typeof body.content === 'string' ? body.content.trim() : ''
    if (!when || !content) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: 'Both `when` and non-empty `content` are required.' },
      })
    }
    const dueAt = parseReminderTime(when)
    if (!dueAt) {
      return reply.status(400).send({
        error: {
          code: 'INVALID_INPUT',
          message: `Could not parse "when" value "${when}". Use a relative duration, "tomorrow", or an ISO-8601 timestamp.`,
        },
      })
    }
    if (dueAt.getTime() <= Date.now()) {
      return reply.status(400).send({
        error: { code: 'INVALID_INPUT', message: `Reminder time ${dueAt.toISOString()} is in the past.` },
      })
    }
    const scopeTags = readRequestScope(request)
    const scope = parseScopeFromTags(scopeTags)
    const reminder = await runtime.remindersStore.add({
      dueAt: dueAt.toISOString(),
      content,
      scopeTags,
      channelType: scope.channelType,
      chatId: scope.chatId,
    })
    return {
      data: {
        id: reminder.id,
        dueAt: reminder.dueAt,
        content: reminder.content,
        delivery: scope.channelType && scope.chatId
          ? { channelType: scope.channelType, chatId: scope.chatId }
          : { warning: 'No channel scope detected — reminder is stored but cannot be auto-delivered.' },
      },
    }
  })

  app.get<{ Querystring: { includeAllScopes?: string | boolean; includeFile?: string | boolean; includeSemantic?: string | boolean; includeReminders?: string | boolean; createdAfter?: string; createdBefore?: string } }>(
    '/memory/export',
    async (request, reply) => {
      if (!runtime) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
        })
      }
      const query = request.query ?? {}
      const includeFile = query.includeFile !== false && query.includeFile !== 'false'
      const includeSemantic = query.includeSemantic !== false && query.includeSemantic !== 'false'
      const includeReminders = query.includeReminders !== false && query.includeReminders !== 'false'
      const scopeTags = readRequestScope(request)
      const includeAllScopes = await resolveIncludeAllScopes(runtime, request, reply, query.includeAllScopes, scopeTags)
      if (includeAllScopes === null) return

      const payload: Record<string, unknown> = {
        version: '1.0',
        exportedAt: new Date().toISOString(),
        scope: parseScopeFromTags(scopeTags),
      }

      if (includeFile) {
        const fileMemory = (scopeTags.length > 0 && runtime.fileMemoryRegistry)
          ? runtime.fileMemoryRegistry.get(scopeTags)
          : runtime.fileMemory
        if (fileMemory) {
          const sections = await fileMemory.readMemorySections()
          payload.fileMemory = {
            sections: sections.map((s) => ({ title: s.title, content: s.content })),
          }
        }
      }

      if (includeSemantic) {
        let createdAfterIso: string | undefined
        let createdBeforeIso: string | undefined
        if (query.createdAfter) {
          const parsed = new Date(query.createdAfter)
          if (Number.isNaN(parsed.valueOf())) {
            return reply.status(400).send({
              error: { code: 'INVALID_INPUT', message: `createdAfter "${query.createdAfter}" is not a valid timestamp.` },
            })
          }
          createdAfterIso = parsed.toISOString()
        }
        if (query.createdBefore) {
          const parsed = new Date(query.createdBefore)
          if (Number.isNaN(parsed.valueOf())) {
            return reply.status(400).send({
              error: { code: 'INVALID_INPUT', message: `createdBefore "${query.createdBefore}" is not a valid timestamp.` },
            })
          }
          createdBeforeIso = parsed.toISOString()
        }

        let all: MemoryBackupEntry[]
        if (runtime.semanticIndex.exportMemoryBackup) {
          all = runtime.semanticIndex.exportMemoryBackup(5000, {
            scopeTags: scopeTags.length && !includeAllScopes ? scopeTags : undefined,
            createdAfter: createdAfterIso, createdBefore: createdBeforeIso,
          })
        } else if ((createdAfterIso || createdBeforeIso)
          && typeof runtime.semanticIndex.listRecentWithTimestamps === 'function') {
          all = await runtime.semanticIndex.listRecentWithTimestamps(5000, {
            createdAfter: createdAfterIso,
            createdBefore: createdBeforeIso,
          })
        } else {
          all = await runtime.semanticIndex.listRecent(5000)
        }
        const filtered = (scopeTags.length > 0 && !includeAllScopes)
          ? all.filter((entry) => isMemoryVisibleInScope(entry.tags, scopeTags))
          : all
        payload.semanticEntries = filtered.map((entry) => ({
          evidence: entry.evidence,
          id: entry.id,
          content: entry.content,
          source: entry.source,
          tags: entry.tags,
          ...(entry.sourceBindings !== undefined ? { sourceBindings: entry.sourceBindings } : {}),
        }))
        if (filtered.some(entry => entry.sourceBindings?.length)) payload.version = '1.1'
      }

      if (includeReminders && runtime.remindersStore) {
        const list = scopeTags.length > 0 && !includeAllScopes
          ? await runtime.remindersStore.listForScope(scopeTags)
          : await runtime.remindersStore.list()
        payload.reminders = list
          .filter((reminder) => !reminder.firedAt && !reminder.cancelledAt)
          .map((reminder) => ({
            id: reminder.id,
            dueAt: reminder.dueAt,
            content: reminder.content,
            scopeTags: reminder.scopeTags,
            channelType: reminder.channelType,
            chatId: reminder.chatId,
          }))
      }

      return { data: payload }
    },
  )

  app.post<{ Body: { data?: unknown; conflict?: 'skip' | 'replace'; dryRun?: boolean; applyIds?: string[] } }>(
    '/memory/import',
    async (request, reply) => {
      if (!runtime) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
        })
      }
      const body = request.body ?? ({} as { data?: unknown; conflict?: 'skip' | 'replace'; dryRun?: boolean; applyIds?: string[] })
      const raw = body.data
      if (raw === undefined || raw === null) {
        return reply.status(400).send({
          error: { code: 'INVALID_INPUT', message: 'Missing `data` field with the export payload.' },
        })
      }
      let payload: {
        version?: string
        fileMemory?: { sections: Array<{ title: string; content: string }> }
        semanticEntries?: MemoryBackupEntry[]
        reminders?: Array<{ dueAt: string; content: string; scopeTags?: string[]; channelType?: string; chatId?: string }>
      }
      try {
        payload = typeof raw === 'string' ? JSON.parse(raw) : (raw as never)
      } catch (error) {
        return reply.status(400).send({
          error: {
            code: 'INVALID_INPUT',
            message: `Could not parse import payload: ${error instanceof Error ? error.message : String(error)}`,
          },
        })
      }
      if (payload?.version !== '1.0' && payload?.version !== '1.1') {
        return reply.status(400).send({
          error: { code: 'INVALID_INPUT', message: `Unsupported export version ${payload?.version}` },
        })
      }
      if (payload.semanticEntries !== undefined && !Array.isArray(payload.semanticEntries)) {
        return reply.status(400).send({ error: { code: 'INVALID_INPUT', message: 'semanticEntries must be an array' } })
      }
      const conflict = body.conflict === 'replace' ? 'replace' : 'skip'
      const dryRun = body.dryRun === true
      const scopeTags = readRequestScope(request)
      const stats = {
        fileSectionsApplied: 0,
        semanticAdded: 0,
        semanticReplaced: 0,
        semanticSkipped: 0,
        remindersAdded: 0,
        warnings: [] as string[],
      }

      if (payload.fileMemory) {
        const fileMemory = (scopeTags.length > 0 && runtime.fileMemoryRegistry)
          ? runtime.fileMemoryRegistry.get(scopeTags)
          : runtime.fileMemory
        if (!fileMemory) {
          stats.warnings.push('file memory store unavailable; fileMemory section ignored')
        } else {
          for (const section of payload.fileMemory.sections) {
            if (!section.title || !section.content) continue
            if (!dryRun) {
              try {
                const items = section.content
                  .split('\n')
                  .map((line) => line.trim())
                  .filter((line) => line.startsWith('- '))
                  .map((line) => line.slice(2).trim())
                  .filter((line) => line.length > 0)
                if (items.length > 0) {
                  await fileMemory.mergeMemorySectionItems(section.title, items)
                } else {
                  await fileMemory.replaceMemorySection(section.title, section.content)
                }
              } catch (error) {
                stats.warnings.push(`fileSection ${section.title}: ${error instanceof Error ? error.message : String(error)}`)
                continue
              }
            }
            stats.fileSectionsApplied += 1
          }
        }
      }

      const applyIdsFilter = Array.isArray(body.applyIds)
        ? new Set(body.applyIds.filter((id): id is string => typeof id === 'string').map((id) => id.trim()).filter(Boolean))
        : null
      if (payload.semanticEntries && runtime.semanticIndex.importMemoryBackup) {
        const entries = payload.semanticEntries.filter(entry => entry && typeof entry.id === 'string' && entry.id
          && typeof entry.content === 'string' && entry.content && (!applyIdsFilter || applyIdsFilter.has(entry.id)))
          .map(entry => ({
            ...entry, tags: attachScopeTags(Array.isArray(entry.tags) ? entry.tags.filter(tag => typeof tag === 'string') : [], scopeTags),
          }))
        const restored = await runtime.semanticIndex.importMemoryBackup(entries, { conflict, dryRun, scopeTags, allowUnscopedReplace: true })
        stats.semanticAdded = restored.addIds.length
        stats.semanticReplaced = restored.replaceIds.length
        stats.semanticSkipped = restored.skipIds.length
        stats.warnings.push(...restored.warnings)
      } else if (payload.semanticEntries) {
        for (const entry of payload.semanticEntries) {
          if (!entry?.id || !entry.content) continue
          if (applyIdsFilter && !applyIdsFilter.has(entry.id)) continue
          if (entry.sourceBindings !== undefined) {
            stats.semanticSkipped += 1
            stats.warnings.push(`semantic ${entry.id}: backup source validation is unavailable`)
            continue
          }
          const importTags = attachScopeTags(entry.tags ?? [], scopeTags)
          let existing: MemoryEntry | null = null
          try {
            existing = await runtime.semanticIndex.get(entry.id)
          } catch {}
          if (existing) {
            if (conflict === 'skip') {
              stats.semanticSkipped += 1
              continue
            }
            if (scopeTags.length > 0 && !isMemoryWritableInScope(existing.tags, scopeTags)) {
              stats.semanticSkipped += 1
              stats.warnings.push(`semantic ${entry.id}: scope mismatch (kept existing)`)
              continue
            }
            if (!dryRun) {
              try {
                await runtime.semanticIndex.add({
                  id: entry.id,
                  evidence: entry.evidence,
                  content: entry.content,
                  source: entry.source,
                  tags: importTags,
                })
              } catch (error) {
                stats.warnings.push(`semantic ${entry.id}: ${error instanceof Error ? error.message : String(error)}`)
                continue
              }
            }
            stats.semanticReplaced += 1
          } else {
            if (!dryRun) {
              try {
                await runtime.semanticIndex.add({
                  id: entry.id,
                  evidence: entry.evidence,
                  content: entry.content,
                  source: entry.source,
                  tags: importTags,
                })
              } catch (error) {
                stats.warnings.push(`semantic ${entry.id}: ${error instanceof Error ? error.message : String(error)}`)
                continue
              }
            }
            stats.semanticAdded += 1
          }
        }
      }

      if (payload.reminders && runtime.remindersStore) {
        const nowMs = Date.now()
        for (const reminder of payload.reminders) {
          if (!reminder.dueAt || !reminder.content) continue
          if (Date.parse(reminder.dueAt) <= nowMs) {
            stats.warnings.push(`reminder due in the past dropped (${reminder.dueAt})`)
            continue
          }
          if (!dryRun) {
            try {
              await runtime.remindersStore.add({
                dueAt: reminder.dueAt,
                content: reminder.content,
                scopeTags: attachScopeTags(reminder.scopeTags ?? [], scopeTags),
                channelType: reminder.channelType,
                chatId: reminder.chatId,
              })
            } catch (error) {
              stats.warnings.push(`reminder: ${error instanceof Error ? error.message : String(error)}`)
              continue
            }
          }
          stats.remindersAdded += 1
        }
      } else if (payload.reminders && !runtime.remindersStore) {
        stats.warnings.push('reminders store unavailable; reminders ignored')
      }

      return { data: { dryRun, conflict, ...stats } }
    },
  )

  app.delete<{ Params: { id: string }; Querystring: { reason?: string } }>(
    '/memory/reminders/:id',
    async (request, reply) => {
      if (!runtime?.remindersStore) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Reminders store is not initialized' },
        })
      }
      const reminderParams = request.params
      const reminderQuery = request.query
      const id = reminderParams.id?.trim()
      if (!id) {
        return reply.status(400).send({
          error: { code: 'INVALID_INPUT', message: 'A reminder id is required.' },
        })
      }
      const scopeTags = readRequestScope(request)
      if (scopeTags.length > 0) {
        const visible = await runtime.remindersStore.listForScope(scopeTags)
        if (!visible.some((reminder) => reminder.id === id)) {
          return reply.status(403).send({
            error: {
              code: 'SCOPE_MISMATCH',
              message: 'Reminder belongs to a different user/channel scope.',
            },
          })
        }
      }
      const cancelled = await runtime.remindersStore.cancel(id, reminderQuery.reason)
      if (!cancelled) {
        return reply.status(404).send({
          error: { code: 'NOT_FOUND', message: 'Reminder not found or already fired/cancelled.' },
        })
      }
      return reply.status(204).send()
    },
  )
}
