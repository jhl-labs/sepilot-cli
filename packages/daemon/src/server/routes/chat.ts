import { resolveTurnMemoryPolicy, memoryToolAllowed } from '../../memory/turn-policy.js'
import { resolvePersonaMemoryScope } from '../../memory/persona-scope.js'
import { withSelectedBrowserTarget } from '../../tools/browser-target.js'
import { remoteBrowserBridge } from '../../tools/browser-remote.js'
import { createHash, randomUUID } from 'node:crypto'
import { resolveRequestedAutonomy } from '../../security/autonomy.js'
import type { AgentEvent, ApiError, ContentPart, RunStopReason, SessionEvent, ToolCall } from '@sepilotd/core'
import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify'
import { z } from 'zod'
import { appendSteeringNote, createSteeringNote } from '../../agent/graph/state-board.js'
import '../fastify-types.js'
import { AgentModeRouter, type AgentMode } from '../../agent/mode-router.js'
import { requiresNativeMultimodalInput } from '../../agent/multimodal-input.js'
import type { ApprovalCallback } from '../../agent/engine.js'
import { resolveInstantModeToolNames } from '../../agent/instant-mode-tool-intent.js'
import { resolveSkillExecutionContext } from '../../skills/execution-policy.js'
import {
  loadAutoCompactedSessionContextWithinBudget,
  loadLatestRoutedPersona,
  loadLatestRunContract,
  resolveSessionContextMaxMessages,
} from '../../agent/auto-compaction.js'
import { foldRepeatedPromptSections, validatePromptSectionSpans } from '../../agent/context-loader.js'
import { fallbackSessionTitle } from '../../agent/session-title.js'
import { stopReasonProviderError } from '../../agent/stop-reason.js'
import { DEFAULT_LIVE_VIEW_STILLS, createLiveViewTap, type LiveViewTap } from '../../views/live-view-event-tap.js'
import { liveViewRegistry } from '../../views/live-view-registry.js'
import { createLogger } from '../../logger.js'
import { resolveApiActor } from '../request-actor.js'
import { buildSseResponseHeaders, registerSseDisconnectHandler, trackSseConnection } from '../sse-response.js'
import { BackgroundChatEventHub } from '../background-chat-events.js'
import { triggerDreamingTurn } from '../../memory/dreaming.js'
import { createAgentOutputTracker } from '../../agent/event-output.js'
import { persistAgentSessionEvent } from '../session-events.js'
import { openApiComponentsFromZod } from '../openapi-zod.js'
import { toRunLimiterApiError, type RunLease } from '../runtime/run-limiter.js'
import { createSessionBusyLeaseLifecycle } from '../runtime/session-busy.js'
import { createRuntimeBackedModeRouterOptions } from '../runtime/mode-router-options.js'
import {
  chatRequestSchema,
  excludesLocalContext,
  isDesktopExternalAgentMode,
  resolveChatHardMaxIterations,
  resolveChatMaxIterations,
  resolveCustomInstructions,
  type ChatBody,
} from './chat-schema.js'
import {
  resolveImageGeneratorAutoSkillContent,
  resolveOfficeAutoSkillContent,
  resolveSkillRefsContent,
  filterLoadableSkillRefs,
  shouldDeferPptxAttachmentText,
  sendSkillNotFoundReply,
  sendSkillUnavailableReply,
  SkillNotFoundError,
  SkillUnavailableError,
} from './chat-skills.js'
import { extractAndStoreArtifacts } from './artifact-support.js'
import { loadProjectContext } from './project-context.js'
import { resolveFileIds, resolveSessionAttachmentRefs } from './file-registry.js'
import { AttachmentLimitError, assertChatAttachmentLimits } from '../../media/pipeline.js'
import { zodRequestValidation } from './utils.js'
import { createQuestionRequester } from '../../tools/question.js'
import { InvalidCwdError, invalidCwdResponse, resolveChatRequestWorkspace } from './request-cwd.js'
import { openApiJsonResponseRef, openApiSchemaRef, type OpenApiOverrideMap } from '../openapi.js'
import {
  appendChatProviderAttemptEvent,
  canRetryChatProviderAttempt,
  isAgentAttemptCommitted,
  providerRetryThinkingEvent,
  recordChatProviderFailure,
  buildProviderSelectionFailure,
  recordChatProviderSuccess,
  chatRequestPrefersVision,
  selectChatProviderCandidates,
  updateChatSessionProviderMeta,
} from './provider-selection.js'
import { IntentRouter, type IntentRouterOptions } from '../../agent/intent-router.js'
import { createAuxiliaryLlmTurnBudget } from '../../agent/auxiliary-llm.js'
import {
  applyRoleBotRequestDefaults,
  applyRoutedRoleBot,
  keepContinuingRoleBot,
  roleBotLongTermInjectKb,
  roleBotModeRouterOptions,
  withRoleBotPersonas,
  routerPersonaCandidates,
  roleBotSkillRefs,
} from '../chat-bots.js'
import {
  applyIntentRouting,
  resolveInitialExecutionMode,
  logIntentRouterDecision,
  resolveIntentRouterModel,
  INTENT_ROUTER_CIRCUIT_BREAKER,
  routingLeavesMemoryIntentUnresolved,
} from './chat-intent.js'
import {
  resolvePersona,
  resolvePersonaCatalog,
  resolvePersonas,
} from '../../agent/custom/persona-resolver.js'
import { createPersonaRepo } from '../../persona/repo.js'
import { publishChatCompletionNotification, publishStoredNotification } from '../../notifications/publish.js'
import { SessionInbox } from '../runtime/session-inbox.js'
import { resolveRequestSurface } from '../request-surface.js'
import { isExtensionSessionReuseDenied, isExtensionSystemPromptDenied, readChatMemoryScope } from '../chat-memory-context.js'
import { resolveScopedFileMemoryReadView } from '../../memory/scoped-file-memory-read-view.js'
import { buildChatKnowledgeContext } from '../chat-knowledge.js'
import {
  findUnknownChatPersonaIds,
  resolveChatPersonaSelection,
  unknownChatPersonaResponse,
} from '../chat-personas.js'
import { steeringCancelledNoteIds } from '../../agent/user-steering.js'
import { runWithBackgroundChatOrigin } from '../../agent/turn-hooks.js'
import {
  BackgroundChatAdmissionSealedError,
  hydrateBackgroundChatJobContent,
  JsonBackgroundChatJobStore,
  type BackgroundChatJob,
  type BackgroundChatProgress,
  type BackgroundChatJobStore,
  type BackgroundChatTodo,
} from '../background-chat-store.js'
import { expandChatSlashInput } from './chat-slash.js'
import { relaySessionQuestions } from './chat-question-relay.js'

const logger = createLogger('route.chat')
const BACKGROUND_CHAT_PARTIAL_CONTENT_LIMIT = 32_000
const BACKGROUND_CHAT_PARTIAL_WRITE_INTERVAL_MS = 500
const BACKGROUND_CHAT_ACTION_DETAIL_LIMIT = 240

const toolCallSchema = z.object({
  id: z.string(),
  name: z.string(),
  arguments: z.record(z.unknown()),
})

const tokenUsageSchema = z.object({
  inputTokens: z.number().int(),
  outputTokens: z.number().int(),
  thinkingTokens: z.number().int().optional(),
  cacheReadTokens: z.number().int().optional(),
  cacheCreationTokens: z.number().int().optional(),
  estimatedCost: z.number().optional(),
})

const routerDecisionSchema = z.object({
  mode: z.string().optional(),
  persona: z.string().optional(),
  skillIds: z.array(z.string()).optional(),
  confidence: z.string().optional(),
  reason: z.string().optional(),
  fallback: z.boolean().optional(),
  latencyMs: z.number().optional(),
})

const runStopReasonSchema = z.object({
  kind: z.enum(['completed', 'incomplete', 'blocked', 'cancelled', 'error']),
  code: z.string(),
  summary: z.string().optional(),
  detail: z.record(z.unknown()).optional(),
  resumable: z.boolean(),
  nextActions: z.array(z.string()),
})

const chatResponseSchema = z.object({
  data: z.object({
    sessionId: z.string(),
    messageId: z.string(),
    content: z.string(),
    toolCalls: z.array(toolCallSchema).optional(),
    usage: tokenUsageSchema,
    routerDecision: routerDecisionSchema.optional(),
    stopReason: runStopReasonSchema.optional(),
  }),
})

const chatBackgroundStatusValueSchema = z.enum(['running', 'completed', 'failed', 'cancelled'])

const chatBackgroundProgressActionSchema = z.union([
  z.object({
    type: z.literal('approval'),
    requestId: z.string(),
    toolName: z.string(),
    preview: z.string().optional(),
  }),
  z.object({
    type: z.literal('question'),
    questionId: z.string(),
    choices: z.array(z.string()).optional(),
  }),
])

const chatBackgroundProgressSchema = z.object({
  eventType: z.string(),
  label: z.string(),
  detail: z.string().optional(),
  action: chatBackgroundProgressActionSchema.optional(),
  eventCount: z.number().int().nonnegative(),
  updatedAt: z.string(),
  partialContent: z.string().optional(),
  todos: z.array(z.object({ content: z.string(), status: z.string(), owner: z.string().optional(), waitingOn: z.array(z.string()).optional() })).optional(),
})

const chatBackgroundListProgressSchema = chatBackgroundProgressSchema.omit({
  partialContent: true,
  todos: true,
})

const chatBackgroundJobStatusSchema = z.object({
  jobId: z.string(),
  sessionId: z.string(),
  status: chatBackgroundStatusValueSchema,
  messageId: z.string().optional(),
  content: z.string().optional(),
  progress: chatBackgroundProgressSchema.optional(),
  error: z
    .object({
      code: z.string().optional(),
      message: z.string(),
    })
    .optional(),
  stopReason: runStopReasonSchema.optional(),
  createdAt: z.string(),
  updatedAt: z.string(),
})

const chatBackgroundListJobStatusSchema = chatBackgroundJobStatusSchema
  .omit({ content: true, progress: true })
  .extend({
    progress: chatBackgroundListProgressSchema.optional(),
  })

const chatBackgroundStartResponseSchema = z.object({
  data: z.object({
    jobId: z.string(),
    sessionId: z.string(),
    status: chatBackgroundStatusValueSchema,
  }),
})

const chatBackgroundStatusResponseSchema = z.object({
  data: chatBackgroundJobStatusSchema,
})

const chatBackgroundListResponseSchema = z.object({
  data: z.object({
    jobs: z.array(chatBackgroundListJobStatusSchema),
  }),
})

export const chatOpenApiComponents = openApiComponentsFromZod({
  schemas: {
    ToolCall: toolCallSchema,
    TokenUsage: tokenUsageSchema,
    ChatRequest: chatRequestSchema,
    ChatResponse: chatResponseSchema,
    ChatBackgroundStartResponse: chatBackgroundStartResponseSchema,
    ChatBackgroundStatusResponse: chatBackgroundStatusResponseSchema,
    ChatBackgroundListResponse: chatBackgroundListResponseSchema,
  },
})

export const chatOpenApiOverrides: OpenApiOverrideMap = {
  '/api/v1/chat': {
    post: {
      summary: 'Send message',
      tags: ['Chat'],
      requestBody: {
        content: {
          'application/json': {
            schema: openApiSchemaRef('ChatRequest'),
          },
        },
      },
      responses: {
        200: openApiJsonResponseRef('ChatResponse'),
        400: { description: 'Invalid request' },
        503: { description: 'Service unavailable or agent run capacity exhausted' },
      },
    },
  },
  '/api/v1/chat/background': {
    get: {
      summary: 'List background chat jobs',
      tags: ['Chat'],
      responses: {
        200: openApiJsonResponseRef('ChatBackgroundListResponse'),
      },
    },
    post: {
      summary: 'Start background chat message',
      tags: ['Chat'],
      parameters: [{ name: 'Idempotency-Key', in: 'header', schema: { type: 'string' } }],
      requestBody: {
        content: {
          'application/json': {
            schema: openApiSchemaRef('ChatRequest'),
          },
        },
      },
      responses: {
        202: openApiJsonResponseRef('ChatBackgroundStartResponse'),
        400: { description: 'Invalid request' },
        409: { description: 'This start request key is sealed' },
        503: { description: 'Service unavailable or agent run capacity exhausted' },
      },
    },
  },
  '/api/v1/chat/background/receipt': {
    get: {
      summary: 'Recover an accepted background chat by its start request key',
      tags: ['Chat'],
      parameters: [
        { name: 'Idempotency-Key', in: 'header', required: true, schema: { type: 'string' } },
        { name: 'sessionId', in: 'query', schema: { type: 'string' } },
      ],
      responses: {
        200: openApiJsonResponseRef('ChatBackgroundStatusResponse'),
        400: { description: 'Invalid request' },
        404: { description: 'Background chat receipt not found' },
      },
    },
  },
  '/api/v1/chat/background/receipt/seal': {
    post: {
      summary: 'Seal a background start key or recover its accepted job',
      tags: ['Chat'],
      parameters: [
        { name: 'Idempotency-Key', in: 'header', required: true, schema: { type: 'string' } },
        { name: 'sessionId', in: 'query', schema: { type: 'string' } },
      ],
      responses: {
        200: { description: 'The key is sealed or its existing job was returned' },
        400: { description: 'Invalid request' },
      },
    },
  },
  '/api/v1/chat/background/{jobId}': {
    get: {
      summary: 'Get background chat status',
      tags: ['Chat'],
      parameters: [
        {
          name: 'jobId',
          in: 'path',
          required: true,
          schema: { type: 'string' },
        },
      ],
      responses: {
        200: openApiJsonResponseRef('ChatBackgroundStatusResponse'),
        404: { description: 'Background chat job not found' },
      },
    },
    delete: {
      summary: 'Cancel background chat',
      tags: ['Chat'],
      parameters: [
        {
          name: 'jobId',
          in: 'path',
          required: true,
          schema: { type: 'string' },
        },
      ],
      responses: {
        200: openApiJsonResponseRef('ChatBackgroundStatusResponse'),
        404: { description: 'Background chat job not found' },
      },
    },
  },
  '/api/v1/chat/background/{jobId}/steer': {
    post: {
      summary: 'Append or replay a steering request for an exact background chat job',
      tags: ['Chat'],
      parameters: [{ name: 'jobId', in: 'path', required: true, schema: { type: 'string' } }],
      requestBody: {
        required: true,
        content: { 'application/json': { schema: {
          type: 'object',
          required: ['sessionId', 'requestId', 'message'],
          properties: {
            sessionId: { type: 'string' },
            requestId: { type: 'string', pattern: '^[A-Za-z0-9_-]{1,128}$' },
            message: { type: 'string' },
            kind: { type: 'string', enum: ['instruction', 'question'] },
          },
        } } },
      },
      responses: {
        202: { description: 'The request was accepted or its existing receipt was returned' },
        404: { description: 'Background chat job not found' },
        409: { description: 'The job is inactive or the request conflicts with an existing receipt' },
      },
    },
  },
  '/api/v1/chat/background/{jobId}/steer/{requestId}': {
    get: {
      summary: 'Read a durable steering receipt by job and request ID',
      tags: ['Chat'],
      parameters: [
        { name: 'jobId', in: 'path', required: true, schema: { type: 'string' } },
        { name: 'requestId', in: 'path', required: true, schema: { type: 'string' } },
      ],
      responses: {
        200: { description: 'Receipt with state missing, accepted, consumed, or cancelled' },
        404: { description: 'Background chat job not found' },
      },
    },
  },
}

const backgroundChatAuthHeaderNames = [
  'authorization',
  'x-sepilotd-surface',
  'x-memory-scope-user-id',
  'x-memory-scope-channel-type',
  'x-memory-scope-channel-id',
  'x-memory-scope-session-id',
  'x-memory-scope-groups',
]

const BACKGROUND_CHAT_HEARTBEAT_MS = 10_000

const backgroundChatStores = new WeakMap<FastifyInstance, BackgroundChatJobStore>()
const backgroundChatEventHubs = new WeakMap<FastifyInstance, BackgroundChatEventHub>()

function getBackgroundChatEventHub(app: FastifyInstance): BackgroundChatEventHub {
  let hub = backgroundChatEventHubs.get(app)
  if (!hub) {
    hub = new BackgroundChatEventHub()
    backgroundChatEventHubs.set(app, hub)
  }
  return hub
}
type ActiveBackgroundChatRun = { sessionId: string; stop: () => Promise<void> }
const backgroundChatRuns = new WeakMap<
  FastifyInstance,
  {
    cancelled: Set<string>
    active: Map<string, ActiveBackgroundChatRun>
  }
>()
const chatIdempotencyRuns = new WeakMap<FastifyInstance, Set<string>>()

function getBackgroundChatStore(app: FastifyInstance): BackgroundChatJobStore {
  const existing = backgroundChatStores.get(app)
  if (existing) return existing
  const store = new JsonBackgroundChatJobStore({
    dataDir: app.runtime?.dataDir,
  })
  backgroundChatStores.set(app, store)
  return store
}

function getBackgroundChatRunRegistry(app: FastifyInstance) {
  const existing = backgroundChatRuns.get(app)
  if (existing) return existing
  const registry = {
    cancelled: new Set<string>(),
    active: new Map<string, ActiveBackgroundChatRun>(),
  }
  backgroundChatRuns.set(app, registry)
  return registry
}

function getChatIdempotencyRunRegistry(app: FastifyInstance) {
  const existing = chatIdempotencyRuns.get(app)
  if (existing) return existing
  const registry = new Set<string>()
  chatIdempotencyRuns.set(app, registry)
  return registry
}

function isBackgroundChatCancelled(app: FastifyInstance, jobId: string | undefined): boolean {
  return Boolean(jobId && getBackgroundChatRunRegistry(app).cancelled.has(jobId))
}

function registerBackgroundChatRun(
  app: FastifyInstance,
  jobId: string | undefined,
  sessionId: string,
  modeRouter: AgentModeRouter,
): () => void {
  if (!jobId) return () => {}
  const registry = getBackgroundChatRunRegistry(app)
  const registration = { sessionId, stop: () => modeRouter.stop() }
  registry.active.set(jobId, registration)
  if (registry.cancelled.has(jobId)) {
    void registration.stop().catch((error) => {
      logger.warn('failed to stop already-cancelled background chat run', {
        err: error instanceof Error ? error.message : String(error),
        jobId,
      })
    })
  }
  return () => {
    if (registry.active.get(jobId) === registration) {
      registry.active.delete(jobId)
    }
  }
}

async function cancelBackgroundChatRun(app: FastifyInstance, jobId: string): Promise<void> {
  const registry = getBackgroundChatRunRegistry(app)
  registry.cancelled.add(jobId)
  const active = registry.active.get(jobId)
  if (!active) return
  await active.stop()
}

function clearBackgroundChatRunCancellation(app: FastifyInstance, jobId: string): void {
  const registry = getBackgroundChatRunRegistry(app)
  registry.cancelled.delete(jobId)
  registry.active.delete(jobId)
}

function backgroundChatJobListItem(job: BackgroundChatJob): Omit<BackgroundChatJob, 'content'> {
  const { content: _content, progress, ...summary } = job
  if (!progress) return summary
  const { partialContent: _partialContent, todos: _todos, ...listProgress } = progress
  return {
    ...summary,
    progress: listProgress,
  }
}

function truncateBackgroundChatDetail(
  text: string,
  limit = BACKGROUND_CHAT_ACTION_DETAIL_LIMIT,
): string {
  return text.length > limit ? `${text.slice(0, limit - 3).trimEnd()}...` : text
}

function formatBackgroundToolCallPreview(toolCall: ToolCall): string {
  let input = '{}'
  try {
    input = JSON.stringify(toolCall.arguments ?? {})
  } catch {
    input = String(toolCall.arguments ?? {})
  }
  return truncateBackgroundChatDetail(`${toolCall.name}(${input})`)
}

function normalizeBackgroundChoices(choices: string[] | undefined): string[] | undefined {
  if (!choices?.length) return undefined
  return choices.slice(0, 8).map((choice) => truncateBackgroundChatDetail(choice, 120))
}

function backgroundChatProgressFromEvent(
  event: AgentEvent,
  eventCount: number,
): BackgroundChatProgress | null {
  const updatedAt = new Date().toISOString()
  if (event.type === 'state_change') {
    const labels: Record<string, string> = {
      acting: 'Running tools',
      done: 'Finalizing',
      error: 'Recovering from an error',
      idle: 'Preparing',
      observing: 'Reading tool output',
      thinking: 'Thinking',
    }
    return {
      eventType: event.type,
      label: labels[event.state] ?? event.state,
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'tool_call') {
    return {
      eventType: event.type,
      label: `Running ${event.toolCall.name}`,
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'approval_request') {
    const preview = formatBackgroundToolCallPreview(event.toolCall)
    return {
      eventType: event.type,
      label: `Waiting for approval: ${event.toolCall.name}`,
      detail: preview,
      action: {
        type: 'approval',
        requestId: event.requestId,
        toolName: event.toolCall.name,
        preview,
      },
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'question_request') {
    const choices = normalizeBackgroundChoices(event.choices)
    return {
      eventType: event.type,
      label: 'Waiting for answer',
      detail: event.prompt,
      action: {
        type: 'question',
        questionId: event.questionId,
        ...(choices ? { choices } : {}),
      },
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'auto_approval') {
    return {
      eventType: event.type,
      label: `Auto-approved ${event.toolCall.name}`,
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'reasoning_step') {
    return {
      eventType: event.type,
      label: event.label,
      ...(event.detail ? { detail: event.detail } : {}),
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'phase_change') {
    return {
      eventType: event.type,
      label: event.enteredPhase ? `Phase: ${event.enteredPhase}` : 'Finalizing phase',
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'cowork_task_start') {
    return {
      eventType: event.type,
      label: `Delegating to ${event.role}`,
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'cowork_synthesizing') {
    return {
      eventType: event.type,
      label: 'Synthesizing collaborator work',
      detail: event.summary,
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'panel_turn_start') {
    return {
      eventType: event.type,
      label: `${event.personaName} is responding`,
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'panel_synthesizing') {
    return {
      eventType: event.type,
      label: 'Synthesizing panel responses',
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'subagent_progress') {
    return {
      eventType: event.type,
      label: event.label ?? 'Subagent is working',
      eventCount,
      updatedAt,
    }
  }
  if (event.type === 'error') {
    return {
      eventType: event.type,
      label: 'Run hit an error',
      detail: event.error.message ?? event.error.code,
      eventCount,
      updatedAt,
    }
  }
  return null
}

function updateBackgroundChatProgress(
  store: BackgroundChatJobStore,
  jobId: string | undefined,
  event: AgentEvent,
  eventCount: number,
  partialContent?: string,
  forcePartialWrite = false,
): void {
  if (!jobId) return
  const progress =
    backgroundChatProgressFromEvent(event, eventCount) ??
    (forcePartialWrite && partialContent
      ? {
          eventType: 'text_delta',
          label: 'Answering',
          eventCount,
          updatedAt: new Date().toISOString(),
        }
      : null)
  if (!progress) return
  void store
    .updateProgress(jobId, {
      ...progress,
      ...(partialContent ? { partialContent } : {}),
    })
    .catch((error) => {
      logger.warn('failed to update background chat progress', {
        err: error instanceof Error ? error.message : String(error),
        jobId,
      })
    })
}

function updateBackgroundChatTodos(
  store: BackgroundChatJobStore,
  jobId: string | undefined,
  todos: BackgroundChatTodo[] | undefined,
): void {
  if (!jobId) return
  void store.updateTodos(jobId, todos ?? []).catch((error) => {
    logger.warn('failed to update background chat todos', {
      err: error instanceof Error ? error.message : String(error),
      jobId,
    })
  })
}

function toSingleHeader(value: string | string[] | undefined): string | undefined {
  if (Array.isArray(value)) return value.join(',')
  return value
}

type ChatResponseData = z.infer<typeof chatResponseSchema>['data']
type ChatIdempotencyState =
  | { status: 'missing' }
  | { status: 'pending' }
  | { status: 'completed'; result: ChatResponseData }

function resolveChatIdempotencyKey(request: FastifyRequest, messageId?: string): string | undefined {
  const headerValue =
    toSingleHeader(request.headers['idempotency-key']) ??
    toSingleHeader(request.headers['x-idempotency-key'])
  const key = headerValue?.trim() || messageId?.trim()
  return key ? key.slice(0, 256) : undefined
}

function chatIdempotencyId(sessionId: string, key: string): string {
  const digest = createHash('sha256')
    .update(sessionId)
    .update('\0')
    .update(key)
    .digest('hex')
    .slice(0, 32)
  return `idem-${digest}`
}

function backgroundChatReceiptId(sessionId: string | undefined, key: string): string {
  return chatIdempotencyId(sessionId ?? '', key)
}

function replayChatResultFromEvents(
  sessionId: string,
  messageId: string,
  events: readonly SessionEvent[],
): ChatIdempotencyState {
  const startIndex = events.findIndex(
    (event) => event.type === 'user_message' && event.id === messageId,
  )
  if (startIndex < 0) return { status: 'missing' }

  const laterEvents = events.slice(startIndex + 1)
  const assistant = laterEvents.find(
    (event): event is Extract<SessionEvent, { type: 'assistant_message' }> =>
      event.type === 'assistant_message',
  )
  const sessionEnd = laterEvents.find(
    (event): event is Extract<SessionEvent, { type: 'session_end' }> =>
      event.type === 'session_end',
  )
  if (!assistant || !sessionEnd) return { status: 'pending' }

  const toolCalls = laterEvents
    .filter(
      (event): event is Extract<SessionEvent, { type: 'tool_call' }> => event.type === 'tool_call',
    )
    .map((event) => ({
      id: event.id,
      name: event.tool,
      arguments: event.input,
    }))
  const routerDecision = laterEvents.find(
    (event): event is Extract<SessionEvent, { type: 'router_decision' }> =>
      event.type === 'router_decision',
  )?.decision
  const shouldSurfaceRouterDecision =
    routerDecision && !(routerDecision.fallback && routerDecision.reason === 'router disabled')

  return {
    status: 'completed',
    result: {
      sessionId,
      messageId,
      content: assistant.content,
      ...(sessionEnd.stopReason ? { stopReason: sessionEnd.stopReason } : {}),
      usage: {
        inputTokens: sessionEnd.totalTokens.input,
        outputTokens: sessionEnd.totalTokens.output,
      },
      ...(toolCalls.length > 0 ? { toolCalls } : {}),
      ...(shouldSurfaceRouterDecision && routerDecision ? { routerDecision } : {}),
    },
  }
}

function internalChatHeaders(request: FastifyRequest, jobId?: string) {
  const headers: Record<string, string> = {}
  for (const name of backgroundChatAuthHeaderNames) {
    const value = toSingleHeader(request.headers[name])
    if (value) headers[name] = value
  }
  headers['x-sepilotd-background-chat'] = '1'
  if (jobId) headers['x-sepilotd-background-job-id'] = jobId
  return headers
}

function parseJsonObject(text: string): Record<string, unknown> | null {
  try {
    const parsed = JSON.parse(text) as unknown
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null
  } catch {
    return null
  }
}

function parseBackgroundChatError(payload: Record<string, unknown> | null, fallback: string) {
  const error = payload?.error
  if (error && typeof error === 'object') {
    const code = (error as { code?: unknown }).code
    const message = (error as { message?: unknown }).message
    return {
      code: typeof code === 'string' ? code : undefined,
      message: typeof message === 'string' && message.trim() ? message : fallback,
    }
  }
  if (typeof error === 'string' && error.trim()) {
    const code = /^[A-Z][A-Z0-9_]{1,79}$/.test(error.trim())
      ? error.trim()
      : undefined
    const message = payload?.message
    return {
      code,
      message: typeof message === 'string' && message.trim()
        ? message
        : code ?? error.trim(),
    }
  }
  return { message: fallback }
}

function parseBackgroundChatResult(payload: Record<string, unknown> | null) {
  const data = payload?.data
  if (!data || typeof data !== 'object') return null
  const result = data as { sessionId?: unknown; messageId?: unknown; content?: unknown; stopReason?: unknown }
  if (
    typeof result.sessionId !== 'string' ||
    typeof result.messageId !== 'string' ||
    typeof result.content !== 'string'
  ) {
    return null
  }
  const stopReason = runStopReasonSchema.safeParse(result.stopReason)
  return {
    sessionId: result.sessionId,
    messageId: result.messageId,
    content: result.content,
    stopReason: stopReason.success ? (stopReason.data as RunStopReason) : undefined,
  }
}

function startBackgroundChatHeartbeat(
  store: BackgroundChatJobStore,
  jobId: string,
  intervalMs = BACKGROUND_CHAT_HEARTBEAT_MS,
): () => void {
  const timer = setInterval(() => {
    void store.touchRunning(jobId).catch((error) => {
      logger.warn('failed to update background chat heartbeat', {
        err: error instanceof Error ? error.message : String(error),
        jobId,
      })
    })
  }, intervalMs)
  timer.unref?.()
  return () => clearInterval(timer)
}

async function runBackgroundChatJob(
  app: FastifyInstance,
  store: BackgroundChatJobStore,
  jobId: string,
  chatUrl: string,
  payload: ChatBody & { sessionId: string },
  headers: Record<string, string>,
  surface: string | null,
) {
  const stopHeartbeat = startBackgroundChatHeartbeat(store, jobId)
  try {
    const response = await runWithBackgroundChatOrigin({ jobId, sessionId: payload.sessionId }, () =>
      app.inject({ method: 'POST', url: chatUrl, headers, payload }),
    )
    const parsed = parseJsonObject(response.body)
    const now = new Date().toISOString()
    const current = await store.get(jobId)
    if (!current) return
    if (current.status !== 'running') return
    const startedAt = Date.parse(current.createdAt)
    const durationMs = Number.isFinite(startedAt) ? Date.now() - startedAt : 0

    if (response.statusCode < 200 || response.statusCode >= 300) {
      const error = parseBackgroundChatError(
        parsed,
        `${response.statusCode}: ${response.statusMessage || 'Background chat failed'}`,
      )
      const { applied } = await store.finishRunning(jobId, {
        status: 'failed',
        error,
        updatedAt: now,
      })
      if (!applied) return
      try {
        publishChatCompletionNotification(app.runtime?.config, {
          outcome: 'failed',
          sessionId: current.sessionId,
          durationMs,
          surface,
          errorMessage: error.message,
        })
      } catch {
      }
      return
    }

    const result = parseBackgroundChatResult(parsed)
    if (!result) {
      const { applied } = await store.finishRunning(jobId, {
        status: 'failed',
        error: {
          code: 'INVALID_BACKGROUND_CHAT_RESPONSE',
          message: 'Background chat returned an invalid response envelope.',
        },
        updatedAt: now,
      })
      if (!applied) return
      try {
        publishChatCompletionNotification(app.runtime?.config, {
          outcome: 'failed',
          sessionId: current.sessionId,
          durationMs,
          surface,
          errorMessage: 'Background chat returned an invalid response envelope.',
        })
      } catch {
      }
      return
    }

    const session = app.runtime?.sessions?.get
      ? await app.runtime.sessions.get(result.sessionId).catch(() => null)
      : null
    const unsuccessful = result.stopReason && result.stopReason.kind !== 'completed'
    const outcome = unsuccessful ? 'failed' : 'completed'
    const { applied } = await store.finishRunning(jobId, {
      sessionId: result.sessionId,
      status: result.stopReason?.kind === 'cancelled' ? 'cancelled' : outcome,
      ...(unsuccessful ? { error: { code: result.stopReason!.code, message: result.stopReason!.summary ?? `Agent stopped: ${result.stopReason!.code}` } } : {}),
      messageId: result.messageId,
      content: result.content,
      ...(result.stopReason ? { stopReason: result.stopReason } : {}),
      updatedAt: now,
    })
    if (!applied) return
    try {
      publishChatCompletionNotification(app.runtime?.config, {
        outcome,
        sessionId: result.sessionId,
        sessionTitle: session?.title,
        durationMs,
        surface,
      })
    } catch {
    }
  } catch (error) {
    const current = await store.get(jobId)
    if (!current) return
    if (current.status !== 'running') return
    const startedAt = Date.parse(current.createdAt)
    const durationMs = Number.isFinite(startedAt) ? Date.now() - startedAt : 0
    const message = error instanceof Error ? error.message : String(error)
    const { applied } = await store.finishRunning(jobId, {
      status: 'failed',
      error: {
        code: 'BACKGROUND_CHAT_FAILED',
        message,
      },
      updatedAt: new Date().toISOString(),
    })
    if (!applied) return
    try {
      publishChatCompletionNotification(app.runtime?.config, {
        outcome: 'failed',
        sessionId: current.sessionId,
        durationMs,
        surface,
        errorMessage: message,
      })
    } catch {
    }
  } finally {
    stopHeartbeat()
    clearBackgroundChatRunCancellation(app, jobId)
    const final = await store.get(jobId).catch(() => undefined)
    getBackgroundChatEventHub(app).end(jobId, final?.status ?? 'failed')
  }
}

const backgroundChatEventsQuerySchema = z.object({
  after: z.preprocess((value) => {
    const parsed = Number(value ?? 0)
    return Number.isInteger(parsed) && parsed > 0 ? parsed : 0
  }, z.number().int().min(0)),
})
type BackgroundChatEventsQuery = z.infer<typeof backgroundChatEventsQuerySchema>

const jobIdParams = z.object({ jobId: z.string().min(1).max(200) })
const steeringRequestId = z.string().regex(/^[A-Za-z0-9_-]{1,128}$/u)
const jobSteeringBody = z.object({
  sessionId: z.string().min(1),
  requestId: steeringRequestId,
  message: z.string().min(1),
  kind: z.enum(['instruction', 'question']).optional(),
}).strict()

function backgroundSteeringNoteId(jobId: string, requestId: string): string {
  return `job-steer-${createHash('sha256').update(JSON.stringify([jobId, requestId])).digest('hex')}`
}

function findBackgroundSteeringReceipt(events: readonly SessionEvent[], noteId: string, status: BackgroundChatJob['status']) {
  const ack = events.find(event => event.type === 'steering_ack' && event.noteId === noteId)
  if (ack?.type !== 'steering_ack') return
  const end = events.findLast(event => event.type === 'steering_cancelled'
    ? steeringCancelledNoteIds(event).includes(noteId)
    : event.type === 'steering_consumed' && event.noteId === noteId)
  if (end?.type === 'steering_consumed') return { ack, state: 'consumed' }
  const state = end?.type === 'steering_cancelled' || status !== 'running' ? 'cancelled' : 'accepted'
  return { ack, state }
}

export function registerBackgroundSteeringRoutes(app: FastifyInstance, jobs: {
  find(jobId: string): Promise<Pick<BackgroundChatJob, 'sessionId' | 'status'> | undefined>
  isActive(jobId: string, sessionId: string): boolean
}): void {
  const outstanding = new Map<string, Promise<unknown>>()
  app.get<{ Params: { jobId: string; requestId: string } }>('/chat/background/:jobId/steer/:requestId', {
    preValidation: zodRequestValidation({ params: { schema: jobIdParams.extend({ requestId: steeringRequestId }), message: 'Invalid steering receipt' } }),
  }, async (request, reply) => {
    const sessions = app.runtime?.sessions
    if (!sessions) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const { jobId, requestId } = request.params
    const job = await jobs.find(jobId)
    if (!job) return reply.status(404).send({ error: { code: 'BACKGROUND_CHAT_NOT_FOUND', message: 'Background chat job not found' } })
    const { sessionId } = job
    const noteId = backgroundSteeringNoteId(jobId, requestId)
    await outstanding.get(noteId)?.catch(() => {})
    const receipt = findBackgroundSteeringReceipt(await sessions.getEvents(sessionId), noteId, job.status)
    return { data: receipt ? { sessionId, noteId, state: receipt.state } : { sessionId, state: 'missing' } }
  })
  app.post<{ Params: { jobId: string }; Body: z.infer<typeof jobSteeringBody> }>('/chat/background/:jobId/steer', {
    preValidation: zodRequestValidation({
      params: { schema: jobIdParams, message: 'Invalid background chat job' },
      body: { schema: jobSteeringBody, message: 'Invalid job steering request' },
    }),
  }, async (request, reply) => {
    const runtime = app.runtime
    if (!runtime?.activeRuns) return reply.status(503).send({ error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' } })
    const { jobId } = request.params
    const { requestId, message, kind = 'instruction', sessionId: expectedSession } = request.body
    const job = await jobs.find(jobId)
    if (!job) return reply.status(404).send({ error: { code: 'BACKGROUND_CHAT_NOT_FOUND', message: 'Background chat job not found' } })
    const { sessionId } = job
    if (sessionId !== expectedSession) {
      return reply.status(409).send({ error: { code: 'STEERING_SESSION_MISMATCH', message: 'The job belongs to a different session' } })
    }

    const noteId = backgroundSteeringNoteId(jobId, requestId)
    const task = (outstanding.get(noteId) ?? Promise.resolve()).catch(() => {}).then(async () => {
      const receipt = findBackgroundSteeringReceipt(await runtime.sessions.getEvents(sessionId), noteId, job.status)
      if (receipt) {
        if (receipt.ack.message !== message || receipt.ack.kind !== kind) {
          return reply.status(409).send({ error: { code: 'STEERING_REQUEST_CONFLICT', message: 'The request already has different steering content' } })
        }
        return reply.status(202).send({ data: { sessionId, noteId, state: receipt.state } })
      }

      const active = () => job.status === 'running' && jobs.isActive(jobId, sessionId) && runtime.activeRuns.get(sessionId)
      if (!active()) {
        return reply.status(409).send({ error: { code: 'BACKGROUND_STEERING_NOT_ACTIVE', message: 'The selected background job has no active run' } })
      }
      await runtime.sessions.appendEvent(sessionId, { type: 'steering_ack', id: randomUUID(),
        timestamp: new Date().toISOString(), backgroundJobId: jobId, noteId, message, kind })
      if (active()) {
        const live = runtime.activeRuns.getLiveState(sessionId)
        const note = { id: noteId, message, kind }
        if (live) appendSteeringNote(live, note)
        else runtime.activeRuns.queuePendingSteeringNote(sessionId, createSteeringNote(note))
        runtime.sessionWatchBroker?.emit({ type: 'steering_ack', sessionId, noteId, kind, message })
      }
      return reply.status(202).send({ data: { sessionId, noteId, state: 'accepted' } })
    })
    outstanding.set(noteId, task)
    try { return await task }
    finally { if (outstanding.get(noteId) === task) outstanding.delete(noteId) }
  })
}

export async function chatRoutes(app: FastifyInstance) {
  registerBackgroundSteeringRoutes(app, {
    find: jobId => getBackgroundChatStore(app).get(jobId),
    isActive: (jobId, sessionId) => {
      const runs = getBackgroundChatRunRegistry(app)
      return runs.active.get(jobId)?.sessionId === sessionId && !runs.cancelled.has(jobId)
    },
  })
  app.addHook('onReady', async () => {
    const store = getBackgroundChatStore(app)
    try { await store.init() } catch { return }
    for (const job of store.takeInterruptedOnLoad?.() ?? []) {
      try {
        publishStoredNotification({
          id: `background-chat-interrupted:${job.jobId}`,
          title: 'Background chat interrupted by daemon restart',
          body: `Session ${job.sessionId}. Continue it with sepilot sessions resume ${job.sessionId}.`,
          url: `sepilotd://chat?sessionId=${encodeURIComponent(job.sessionId)}`,
          topic: 'chat-completion',
          audience: ['cli', 'desktop', 'web', 'mobile'],
        })
      } catch {
      }
      new SessionInbox().tryPublish({
        sessionId: job.sessionId,
        source: 'scheduler',
        sourceId: job.jobId,
        eventKey: `interrupted:${job.jobId}`,
        title: 'Background turn interrupted by daemon restart',
        body: `The detached turn ${job.jobId} stopped when the daemon restarted. Completed steps are in this conversation; unfinished work was not retried automatically. Resume from the last checkpoint with sepilot sessions resume ${job.sessionId}.`,
      })
    }
  })
  app.post<{ Body: ChatBody }>(
    '/chat/background',
    {
      preValidation: zodRequestValidation({
        body: {
          schema: chatRequestSchema,
          message: 'Invalid chat request body',
        },
      }),
    },
    async (request, reply) => {
      const store = getBackgroundChatStore(app)
      await store.cleanup()
      const body = request.body
      if (isDesktopExternalAgentMode(body.mode)) {
        return reply.status(400).send({
          error: {
            code: 'UNSUPPORTED_MODE',
            message:
              'External CLI agent modes are desktop-only. Use the Electron desktop app so it can bridge the local CLI through a PTY.',
          },
        })
      }
      const idempotencyKey = resolveChatIdempotencyKey(request, body.messageId)
      const now = new Date().toISOString()
      const admission = await store.createIfAbsent({
        jobId: idempotencyKey ? backgroundChatReceiptId(body.sessionId, idempotencyKey) : randomUUID(),
        sessionId: body.sessionId ?? randomUUID(),
        status: 'running',
        createdAt: now,
        updatedAt: now,
      }).catch(error => {
        if (error instanceof BackgroundChatAdmissionSealedError) return undefined
        throw error
      })
      if (!admission) return reply.status(409).send({
        error: { code: 'BACKGROUND_CHAT_ADMISSION_SEALED', message: 'This background chat start request key is sealed.' },
      })
      const { job, created } = admission
      const { jobId, sessionId, status } = job
      if (created) {
        const payload = { ...body, sessionId, textDeltaMode: body.textDeltaMode ?? 'live' }
        const headers = internalChatHeaders(request, jobId)
        const surface = resolveRequestSurface(request)
        const chatUrl = request.url.replace(/\/chat\/background(?:\?.*)?$/, '/chat')
        setImmediate(() => {
          void runBackgroundChatJob(app, store, jobId, chatUrl, payload, headers, surface)
        })
      }
      return reply.status(202).send({ data: { jobId, sessionId, status } })
    },
  )

  app.get('/chat/background', async () => {
    const store = getBackgroundChatStore(app)
    await store.cleanup()
    const jobs = (await store.entries())
      .sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt))
      .map(backgroundChatJobListItem)
    return { data: { jobs } }
  })

  app.get<{ Params: { jobId: string }; Querystring: BackgroundChatEventsQuery }>(
    '/chat/background/:jobId/events',
    {
      preValidation: zodRequestValidation({
        query: { schema: backgroundChatEventsQuerySchema, message: 'Invalid background chat events query' },
      }),
    },
    async (request, reply) => {
      const store = getBackgroundChatStore(app)
      const { jobId } = request.params
      const job = await store.get(jobId)
      if (!job) {
        return reply.status(404).send({
          error: { code: 'BACKGROUND_CHAT_NOT_FOUND', message: 'Background chat job not found' },
        })
      }
      const { after } = request.query
      reply.hijack()
      reply.raw.writeHead(200, buildSseResponseHeaders(request, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      }))
      trackSseConnection(app, request, reply, { label: 'background-chat-events' })
      let closed = false
      let unsubscribe = () => {}
      const keepalive = setInterval(() => {
        if (!closed) reply.raw.write(': keepalive\n\n')
      }, 15_000)
      keepalive.unref?.()
      const close = () => {
        if (closed) return
        closed = true
        clearInterval(keepalive)
        unsubscribe()
        if (!reply.raw.writableEnded) reply.raw.end()
      }
      const write = (event: string, data: unknown, id?: number) => {
        if (closed || reply.raw.writableEnded) return
        reply.raw.write(`${id ? `id: ${id}\n` : ''}event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
      }
      registerSseDisconnectHandler(request, reply, close)
      write('background_status', {
        jobId: job.jobId, sessionId: job.sessionId, status: job.status,
        ...(job.progress ? { progress: { label: job.progress.label, eventType: job.progress.eventType } } : {}),
      })
      const hub = getBackgroundChatEventHub(app)
      if (job.status !== 'running' && !hub.has(jobId)) {
        write('background_end', { jobId, status: job.status, sessionId: job.sessionId, replayAvailable: false })
        close()
        return
      }
      const subscription = hub.subscribe(jobId, after, (item) => {
        if (item.kind === 'event') write(item.record.event.type, item.record.event, item.record.seq)
        else {
          write('background_end', { jobId, status: item.status, sessionId: job.sessionId })
          close()
        }
      })
      unsubscribe = subscription.unsubscribe
      if (subscription.gap) write('background_gap', { jobId, message: 'Earlier events are no longer retained; read the session transcript for them.' })
      for (const record of subscription.replay) write(record.event.type, record.event, record.seq)
      if (subscription.ended !== undefined) {
        write('background_end', { jobId, status: subscription.ended, sessionId: job.sessionId })
        close()
      }
    },
  )

  async function readBackgroundJob(jobId: string, reply: FastifyReply) {
    const store = getBackgroundChatStore(app)
    await store.cleanup()
    const job = await store.get(jobId)
    if (!job) {
      return reply.status(404).send({
        error: {
          code: 'BACKGROUND_CHAT_NOT_FOUND',
          message: 'Background chat job not found',
        },
      })
    }
    return {
      data: await hydrateBackgroundChatJobContent(job, app.runtime?.sessions),
    }
  }

  app.get<{ Querystring: Pick<ChatBody, 'sessionId'> }>(
    '/chat/background/receipt',
    {
      preValidation: zodRequestValidation({
        query: { schema: chatRequestSchema.pick({ sessionId: true }), message: 'Invalid background chat receipt query' },
      }),
    },
    async (request, reply) => {
      reply.header('cache-control', 'no-store')
      const key = resolveChatIdempotencyKey(request)
      if (!key) {
        return reply.status(400).send({
          error: { code: 'IDEMPOTENCY_KEY_REQUIRED', message: 'Provide the Idempotency-Key used to start the background chat.' },
        })
      }
      const { sessionId } = request.query
      return readBackgroundJob(backgroundChatReceiptId(sessionId, key), reply)
    },
  )

  app.post<{ Querystring: Pick<ChatBody, 'sessionId'> }>(
    '/chat/background/receipt/seal',
    {
      preValidation: zodRequestValidation({
        query: { schema: chatRequestSchema.pick({ sessionId: true }), message: 'Invalid background chat receipt query' },
      }),
    },
    async (request, reply) => {
      reply.header('cache-control', 'no-store')
      const key = resolveChatIdempotencyKey(request)
      if (!key) return reply.status(400).send({
        error: { code: 'IDEMPOTENCY_KEY_REQUIRED', message: 'Provide the Idempotency-Key used to start the background chat.' },
      })
      const { sessionId } = request.query
      const job = await getBackgroundChatStore(app).sealIfAbsent(backgroundChatReceiptId(sessionId, key))
      return { data: job
        ? { state: 'accepted', job: await hydrateBackgroundChatJobContent(job, app.runtime?.sessions) }
        : { state: 'sealed' } }
    },
  )

  app.get<{ Params: { jobId: string } }>('/chat/background/:jobId', (request, reply) => {
    const { jobId } = request.params
    return readBackgroundJob(jobId, reply)
  })

  app.delete<{ Params: { jobId: string } }>('/chat/background/:jobId', async (request, reply) => {
    const store = getBackgroundChatStore(app)
    await store.cleanup()
    const { jobId } = request.params
    const { job, applied } = await store.finishRunning(jobId, {
      status: 'cancelled',
      error: {
        code: 'BACKGROUND_CHAT_CANCELLED',
        message: 'Background chat was cancelled by the user.',
      },
      updatedAt: new Date().toISOString(),
    })
    if (!job) {
      return reply.status(404).send({
        error: {
          code: 'BACKGROUND_CHAT_NOT_FOUND',
          message: 'Background chat job not found',
        },
      })
    }

    if (!applied) {
      return {
        data: await hydrateBackgroundChatJobContent(job, app.runtime?.sessions),
      }
    }

    await cancelBackgroundChatRun(app, jobId).catch((error) => {
      logger.warn('failed to stop background chat run', {
        err: error instanceof Error ? error.message : String(error),
        jobId,
      })
    })
    return { data: job }
  })

  app.post<{ Body: ChatBody }>(
    '/chat',
    {
      preValidation: zodRequestValidation({
        body: {
          schema: chatRequestSchema,
          message: 'Invalid chat request body',
        },
      }),
    },
    async (request, reply) => {
      const runtime = app.runtime
      const roleBotRequest = applyRoleBotRequestDefaults(request.body, runtime?.roleBots)
      if (roleBotRequest.error) {
        return reply.status(400).send({ error: { code: roleBotRequest.error.code, message: roleBotRequest.error.message, details: { unknownIds: roleBotRequest.error.unknownIds } } })
      }
      const body = roleBotRequest.body
      const explicitRoleBot = roleBotRequest.bot
      const { message: rawMessage, sessionId: reqSessionId, model } = body
      const chatStartedAt = Date.now()
      const backgroundChatRequest =
        toSingleHeader(request.headers['x-sepilotd-background-chat']) === '1'
      const backgroundChatJobId = backgroundChatRequest
        ? toSingleHeader(request.headers['x-sepilotd-background-job-id'])
        : undefined
      const requestSurface = resolveRequestSurface(request)
      const baseScopeTags = readChatMemoryScope(request.headers, request.authContext)

      if (isExtensionSessionReuseDenied(request.authContext, reqSessionId)) {
        return reply.status(403).send({
          error: {
            code: 'EXTENSION_SESSION_REUSE_UNSUPPORTED',
            message: 'Extensions must omit sessionId until session ownership is persisted.',
          },
        })
      }

      if (isExtensionSystemPromptDenied(request.authContext, body.appendSystemPrompt)) {
        return reply.status(403).send({
          error: {
            code: 'EXTENSION_SYSTEM_PROMPT_UNSUPPORTED',
            message: 'Extensions cannot append to the system prompt.',
          },
        })
      }

      if (isDesktopExternalAgentMode(body.mode)) {
        return reply.status(400).send({
          error: {
            code: 'UNSUPPORTED_MODE',
            message:
              'External CLI agent modes are desktop-only. Use the Electron desktop app so it can bridge the local CLI through a PTY.',
          },
        })
      }

      if (!runtime) {
        return {
          data: {
            sessionId: reqSessionId ?? randomUUID(),
            messageId: randomUUID(),
            content: `[no runtime] Daemon is starting up. Try again shortly.`,
            usage: { inputTokens: 0, outputTokens: 0 },
          },
        }
      }

      if (isBackgroundChatCancelled(app, backgroundChatJobId)) {
        return reply.status(409).send({
          error: {
            code: 'BACKGROUND_CHAT_CANCELLED',
            message: 'Background chat was cancelled.',
          },
        })
      }

      const sessionId = reqSessionId ?? randomUUID()
      const idempotencyKey = resolveChatIdempotencyKey(request, body.messageId)
      const messageId = idempotencyKey ? chatIdempotencyId(sessionId, idempotencyKey) : randomUUID()
      const idempotencyRunKey = idempotencyKey ? `${sessionId}:${messageId}` : undefined
      const idempotencyRuns = idempotencyRunKey ? getChatIdempotencyRunRegistry(app) : undefined

      const sessionLeaseLifecycle = createSessionBusyLeaseLifecycle()
      request.raw.once('aborted', sessionLeaseLifecycle.releasePreflight)
      reply.raw.once('finish', sessionLeaseLifecycle.releasePreflight)
      reply.raw.once('close', sessionLeaseLifecycle.releasePreflight)
      if (request.raw.aborted || reply.raw.destroyed) {
        sessionLeaseLifecycle.releasePreflight()
        return reply
      }

      const sessionLease = runtime.sessionBusy
        ? await runtime.sessionBusy.acquireLeaseWithGrace(sessionId)
        : undefined
      if (!sessionLeaseLifecycle.attachLease(sessionLease)) return reply
      if (runtime.sessionBusy && !sessionLease) {
        return reply.status(409).send({
          error: {
            code: 'BUSY',
            message:
              'This session is already processing another turn; it did not free up within the grace window. Wait a moment and retry.',
          },
        })
      }
      if (idempotencyRunKey && idempotencyRuns?.has(idempotencyRunKey)) {
        return reply.status(409).send({
          error: {
            code: 'CHAT_IN_PROGRESS',
            message: 'A chat request with this Idempotency-Key is already running.',
          },
        })
      }
      if (idempotencyKey && runtime.sessions?.getEvents) {
        const idempotencyState = replayChatResultFromEvents(
          sessionId,
          messageId,
          await runtime.sessions.getEvents(sessionId).catch(() => []),
        )
        if (idempotencyState.status === 'completed') {
          return { data: idempotencyState.result }
        }
        if (idempotencyState.status === 'pending') {
          return reply.status(409).send({
            error: {
              code: 'CHAT_IN_PROGRESS',
              message: 'A chat request with this Idempotency-Key is already running.',
            },
          })
        }
      }
      const existingSession = runtime.sessions?.get ? await runtime.sessions.get(sessionId) : null
      const projectContext = await loadProjectContext(runtime, body.projectId)
      let requestCwd: string | undefined
      let requestWorkspaceRoot: string | undefined
      let requestWorkspaceIsolation: 'policy' | 'strict'
      try {
        const resolved = await resolveChatRequestWorkspace({
          cwd: body.cwd,
          workspaceRoot: body.workspaceRoot,
          session: existingSession,
          projectDirectory: projectContext?.workingDirectory,
          surface: requestSurface,
        })
        requestWorkspaceIsolation = resolved.workspaceIsolation
        requestCwd = resolved.cwd
        requestWorkspaceRoot = resolved.workspaceRoot
      } catch (error) {
        if (error instanceof InvalidCwdError) {
          return reply.status(400).send(invalidCwdResponse(error))
        }
        throw error
      }

      const attachments = [
        ...(body.attachments ?? []),
        ...(body.fileIds?.length ? resolveFileIds(body.fileIds) : []),
      ]
      const sessionAttachments = resolveSessionAttachmentRefs(body.fileIds ?? [])
      try {
        await assertChatAttachmentLimits(attachments)
      } catch (error) {
        if (error instanceof AttachmentLimitError) {
          return reply.status(error.statusCode).send({
            error: {
              code: error.code,
              message: error.message,
            },
          })
        }
        throw error
      }

      const autonomyResolution = resolveRequestedAutonomy(runtime.autonomy, body.autonomy)
      const effectiveAutonomy = autonomyResolution.effective
      const customCommands =
        (await runtime.customDefs
          ?.commandsForCwd(requestCwd, requestWorkspaceRoot)
          .catch(() => [])) ?? []
      const customAgents =
        (await runtime.customDefs
          ?.agentsForCwd(requestCwd, requestWorkspaceRoot)
          .catch(() => [])) ?? []
      const storedPersonas = createPersonaRepo().list()
      const userDefinedPersonaIds = new Set([...storedPersonas.map((persona) => persona.id), ...customAgents.map((agent) => agent.id)])
      const persistedPersonas = withRoleBotPersonas(storedPersonas, runtime.roleBots)
      const personaSelection = resolveChatPersonaSelection(body, existingSession)
      const unknownPersonaIds = findUnknownChatPersonaIds(
        personaSelection,
        (id) => Boolean(resolvePersona(id, customAgents, persistedPersonas)),
      )
      if (unknownPersonaIds.length > 0) {
        return reply.status(400).send(unknownChatPersonaResponse(unknownPersonaIds))
      }
      let memoryContext: ReturnType<typeof resolvePersonaMemoryScope>
      try { memoryContext = resolvePersonaMemoryScope(baseScopeTags, personaSelection, persistedPersonas, existingSession) }
      catch (error) { return reply.status(400).send({ error: { code: 'MEMORY_SPACE_MISMATCH', message: String(error) } }) }
      const { scopeTags, memoryNamespace } = memoryContext
      const resolvedPanelPersonas = resolvePersonas(
        personaSelection.personaIds,
        customAgents,
        persistedPersonas,
      )
      const slash = await expandChatSlashInput(rawMessage, {
        commands: customCommands,
        cwd: requestCwd,
        workspaceRoot: requestWorkspaceRoot,
        store: runtime.userCommandStore,
      })
      if (!slash.ok) {
        return reply.status(slash.status).send({ error: { code: slash.code, message: slash.message } })
      }
      const message = slash.message
      const priorRunContractForSelection = reqSessionId
        ? await loadLatestRunContract(runtime.sessions, sessionId)
        : undefined

      const selections = selectChatProviderCandidates({
        runtime,
        routing: body.modelRouting,
        message,
        requestedProvider: body.provider,
        requestedModel: model,
        existingSession,
        requireVision: body.mode === 'computer-use',
        preferVision: chatRequestPrefersVision(message, body.mode, priorRunContractForSelection),
      })
      const selection = selections[0]
      if (!selection) {
        const failure = buildProviderSelectionFailure(runtime, body.provider, model, body.modelRouting)
        return reply.status(failure.statusCode).send({ error: failure.error })
      }
      const provider = selection.provider
      const selectedModel = selection.model

      const declaredSkillToolNames = new Set<string>()
      const autoLoadedSkillToolNames = new Set<string>()
      const loadedExecutionSkillIds = new Set<string>()
      try {
        await resolveSkillRefsContent(
          body.skillRefs,
          runtime.skillRegistry,
          runtime.toolRegistry,
          requestCwd,
          effectiveAutonomy,
          declaredSkillToolNames,
          requestWorkspaceRoot,
        )
        await resolveImageGeneratorAutoSkillContent(
          message,
          body.imageGenEnabled,
          body.skillRefs,
          runtime.skillRegistry,
          runtime.toolRegistry,
          requestCwd,
          effectiveAutonomy,
          autoLoadedSkillToolNames,
          requestWorkspaceRoot,
        )
      } catch (error) {
        if (error instanceof SkillNotFoundError) {
          return sendSkillNotFoundReply(reply, error)
        }
        if (error instanceof SkillUnavailableError) {
          return sendSkillUnavailableReply(reply, error)
        }
        throw error
      }

      if (idempotencyRunKey) {
        idempotencyRuns?.add(idempotencyRunKey)
      }

      let runLease: RunLease | undefined
      try {
        runLease = await runtime.runLimiter?.acquire()
      } catch (error) {
        if (idempotencyRunKey) {
          idempotencyRuns?.delete(idempotencyRunKey)
        }
        return reply.status(503).send({
          error: toRunLimiterApiError(error),
        })
      }

      if (!sessionLeaseLifecycle.transferToRun()) {
        runLease?.release()
        if (idempotencyRunKey) {
          idempotencyRuns?.delete(idempotencyRunKey)
        }
        return reply
      }

      try {
        const sessionWorkspace = requestWorkspaceRoot ?? requestCwd
        let session = existingSession
        if (!session) {
          session = await runtime.sessions.create({
            id: sessionId,
            title: fallbackSessionTitle(message),
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            provider: provider.id,
            model: selectedModel,
            device: runtime.config.device.name,
            status: 'active',
            cwd: sessionWorkspace,
            workspaceIsolation: requestWorkspaceIsolation,
            tags: body.tags ?? [],
            personaIds: personaSelection.personaIds ?? (personaSelection.persona ? [personaSelection.persona] : undefined),
            memoryNamespace,
          })
        } else {
          const patch: {
            cwd?: string
            workspaceIsolation?: 'policy' | 'strict'
            memoryNamespace?: string
            personaIds?: string[]
          } = {}
          if (memoryNamespace) patch.memoryNamespace = memoryNamespace
          if (sessionWorkspace && session.cwd !== sessionWorkspace) patch.cwd = sessionWorkspace
          if (!session.cwd && sessionWorkspace) patch.workspaceIsolation = requestWorkspaceIsolation
          if (body.personaIds !== undefined || body.persona) patch.personaIds = body.personaIds ?? [body.persona!]
          if (Object.keys(patch).length > 0) {
            session = (await runtime.sessions.updateMeta?.(session.id, patch)) ?? session
          }
        }
        const userPromptHook = await runtime.hookRegistry.trigger({
          event: 'pre:user:prompt',
          data: {
            sessionId,
            prompt: message,
            actor: resolveApiActor(request.authContext, 'api-user'),
          },
        })
        if (userPromptHook.action === 'abort') {
          return reply.status(400).send({
            error: {
              code: 'USER_PROMPT_REJECTED',
              message: 'User prompt rejected by hook',
            },
          })
        }
        const rewrittenPrompt = (
          userPromptHook.modifiedPayload?.data as { prompt?: unknown } | undefined
        )?.prompt
        const finalPrompt = typeof rewrittenPrompt === 'string' ? rewrittenPrompt : message
        const presentationAttachmentIntent = [
          finalPrompt,
          ...attachments.map((attachment) => attachment.filename ?? ''),
        ].join('\n')
        const deferPptxTextExtraction = shouldDeferPptxAttachmentText(
          presentationAttachmentIntent,
          body.skillRefs,
          finalPrompt,
        )
        const officeAutoIntent = deferPptxTextExtraction
          ? presentationAttachmentIntent
          : finalPrompt

        let contentParts: ContentPart[] | undefined
        if (attachments.length) {
          const { buildAttachmentContentParts } = await import('../../media/pipeline.js')
          const { attachmentAllowedRoots } = await import('./file-registry.js')
          const built = await buildAttachmentContentParts(attachments, {
            allowedRoots: attachmentAllowedRoots({ dataDir: runtime.dataDir, cwd: requestCwd }),
            deferPptxTextExtraction,
          })
          contentParts = built.parts
          for (const skip of built.skipped) {
            logger.warn('attachment_skipped', {
              sessionId,
              messageId,
              source: skip.source,
              error: skip.reason,
            })
          }
        }

        let agentInput = finalPrompt
        if (contentParts?.length) {
          const { encodeMultimodalInput } = await import('../../agent/multimodal-input.js')
          agentInput = encodeMultimodalInput([{ type: 'text', text: finalPrompt }, ...contentParts])
        }

        const previousContext = reqSessionId
          ? await loadAutoCompactedSessionContextWithinBudget({
              sessionStore: runtime.sessions,
              sessionId,
              provider,
              model: selectedModel,
              hooks: runtime.hookRegistry,
              maxMessages: resolveSessionContextMaxMessages(),
            })
          : null
        const promptSections = finalPrompt === body.message ? validatePromptSectionSpans(finalPrompt, body.repeatedPromptSections) : []
        const replayedMessages = previousContext?.messages ?? []
        const previousMessages = promptSections.length
          ? foldRepeatedPromptSections(replayedMessages, { content: finalPrompt, spans: promptSections })
          : replayedMessages
        const previousRunContract = previousContext?.runContract

        await runtime.sessions.appendEvent(sessionId, {
          type: 'user_message',
          id: messageId,
          timestamp: new Date().toISOString(),
          content: finalPrompt,
          ...(promptSections.length ? { repeatedPromptSections: promptSections } : {}),
          ...(finalPrompt !== message ? { origin: 'rewritten' as const } : {}),
          ...(sessionAttachments.length > 0 ? { attachments: sessionAttachments } : {}),
        })

        const auxiliaryLlmBudget = createAuxiliaryLlmTurnBudget()
        const routerCfg = runtime.config.agent.intentRouter
        let intentRouter: IntentRouter | null = null
        if (routerCfg?.enabled) {
          try {
            const routerProvider = routerCfg.provider
              ? runtime.providerRegistry.get(routerCfg.provider)
              : provider
            const routerModel = resolveIntentRouterModel({
              routerProvider,
              configuredModel: routerCfg.model,
              configuredProviderId: routerCfg.provider,
              activeModel: routerProvider?.id === provider.id
                ? selectedModel
                : undefined,
              logger,
            })
            if (routerProvider && routerModel) {
              intentRouter = new IntentRouter({
                provider: routerProvider,
                model: routerModel,
                graphRegistry: runtime.graphRegistry,
                skillRegistry: runtime.skillRegistry,
                personaList: () => routerPersonaCandidates(
                  resolvePersonaCatalog(customAgents, persistedPersonas),
                  runtime.roleBots,
                  userDefinedPersonaIds,
                ),
                currentAutonomy: effectiveAutonomy,
                cwd: requestCwd,
                workspaceRoot: requestWorkspaceRoot,
                timeoutMs: routerCfg.timeoutMs,
                maxPreviousMessages: routerCfg.maxPreviousMessages,
                perMessageCharLimit: routerCfg.perMessageCharLimit,
                reasonMaxChars: routerCfg.reasonMaxChars,
                logger: logger as unknown as IntentRouterOptions['logger'],
                circuitBreaker: INTENT_ROUTER_CIRCUIT_BREAKER,
                auxiliaryLlmBudget,
                activeRunContract: previousContext?.runContract,
                availableToolNames: runtime.toolRegistry.list().map((tool) => tool.name),
              })
            }
          } catch (err) {
            logger.warn('intent_router.init_failed', { err: (err as Error).message })
          }
        }

        const panelLocked =
          body.mode === 'persona-panel' && (personaSelection.personaIds?.length ?? 0) > 0
        const personaLocked = panelLocked || Boolean(personaSelection.persona)
        const effectiveIntentRouting = personaLocked ? { enabled: false } : body.intentRouting
        const routingMode = body.mode

        const initialRouting = await applyIntentRouting({
          defaultMode: runtime.config.agent.mode,
          router: intentRouter,
          graphRegistry: runtime.graphRegistry,
          message: finalPrompt,
          prevMessages: previousMessages,
          body: {
            mode: routingMode,
            persona: personaSelection.persona,
            skillRefs: body.skillRefs,
            intentRouting: effectiveIntentRouting,
          },
          isMultimodal: contentParts
            ? requiresNativeMultimodalInput(contentParts)
            : false,
        })
        const continuingRouting = initialRouting.decision.contractRelation === 'continue'
          ? keepContinuingRoleBot(
              initialRouting,
              await loadLatestRoutedPersona(runtime.sessions, sessionId).catch(() => undefined),
              runtime.roleBots,
            )
          : initialRouting
        const { routing, bot: routedRoleBot } = applyRoutedRoleBot(continuingRouting, runtime.roleBots)
        const turnRoleBot = explicitRoleBot ?? routedRoleBot

        logIntentRouterDecision(
          logger,
          routing,
          {
            mode: body.mode,
            persona: personaSelection.persona,
            skillCount: body.skillRefs?.length ?? 0,
          },
          finalPrompt.length,
          sessionId,
          routerCfg?.model,
        )

        const memoryPolicy = resolveTurnMemoryPolicy(body.memoryPolicy, routing.decision.memoryPolicy, routingLeavesMemoryIntentUnresolved(routing.decision))
        await runtime.sessions.appendEvent(sessionId, {
          type: 'router_decision',
          id: randomUUID(),
          timestamp: new Date().toISOString(),
          decision: {
            memoryPolicy,
            mode: routing.decision.mode,
            persona: routing.decision.persona,
            skillIds: routing.decision.skillIds,
            toolGroups: routing.decision.toolGroups,
            reason: routing.decision.reason,
            confidence: routing.decision.confidence,
            fallback: routing.decision.fallback,
          },
        })

        const botSkillRefs = await filterLoadableSkillRefs(
          roleBotSkillRefs(turnRoleBot, routing.effectiveSkillRefs),
          runtime.skillRegistry, requestCwd, effectiveAutonomy, requestWorkspaceRoot,
          routing.effectiveSkillRefs.length,
        )
        let skillPrefix = ''
        let botSkillPrefix = ''
        try {
          skillPrefix = await resolveSkillRefsContent(
            routing.effectiveSkillRefs,
            runtime.skillRegistry,
            runtime.toolRegistry,
            requestCwd,
            effectiveAutonomy,
            declaredSkillToolNames,
            requestWorkspaceRoot,
            loadedExecutionSkillIds,
          )
          botSkillPrefix = await resolveSkillRefsContent(
            botSkillRefs,
            runtime.skillRegistry,
            runtime.toolRegistry,
            requestCwd,
            effectiveAutonomy,
            autoLoadedSkillToolNames,
            requestWorkspaceRoot,
            loadedExecutionSkillIds,
          )
          skillPrefix += resolveInitialExecutionMode(routing, runtime.config.agent.mode, false, requestSurface ?? undefined) === 'instant' ? '' : await resolveOfficeAutoSkillContent(
            officeAutoIntent,
            routing.effectiveSkillRefs,
            runtime.skillRegistry,
            runtime.toolRegistry,
            requestCwd,
            effectiveAutonomy,
            requestWorkspaceRoot,
            autoLoadedSkillToolNames,
            previousMessages,
            loadedExecutionSkillIds,
            finalPrompt,
            turnRoleBot ? turnRoleBot.skills ?? [] : undefined,
          )
          skillPrefix += await resolveImageGeneratorAutoSkillContent(
            message,
            body.imageGenEnabled,
            routing.effectiveSkillRefs,
            runtime.skillRegistry,
            runtime.toolRegistry,
            requestCwd,
            effectiveAutonomy,
            autoLoadedSkillToolNames,
            requestWorkspaceRoot,
            loadedExecutionSkillIds,
          )
        } catch (error) {
          if (error instanceof SkillNotFoundError) {
            return sendSkillNotFoundReply(reply, error)
          }
          if (error instanceof SkillUnavailableError) {
            return sendSkillUnavailableReply(reply, error)
          }
          throw error
        }

        const { buildDeferredSystemPrompt } = await import('../../agent/system-prompt.js')
        const { collectAgentsMd, formatAgentsMdSection } = await import('../../memory/agents-md.js')
        const { withContextualToolExposure, withTurnToolAuthority, withDirectApiMemoryToolset, withSwarmToolsForSession, withToolNameDenylist, withWritingDocTools } =
          await import('../../tools/role-filter.js')
        const { getDocRegistry } = await import('../../agent/doc/session.js')
        const directApiToolRegistry = withToolNameDenylist(withWritingDocTools(
          withSwarmToolsForSession(
            withDirectApiMemoryToolset(
              runtime.toolRegistry,
              runtime.config.memory.directApiToolset,
            ),
            sessionId,
          ),
          getDocRegistry().getActiveId(),
        ), body.deniedToolNames)
        const persona = resolvePersona(
          routing.effectivePersona,
          customAgents,
          persistedPersonas,
        )
        const activeRemoteBrowser = remoteBrowserBridge(runtime.toolRegistry).list().some(
          (connection) => connection.sessionId === sessionId,
        )
        const initialMode = resolveInitialExecutionMode(routing, runtime.config.agent.mode, activeRemoteBrowser, requestSurface ?? undefined)
        const turnToolAuthority = withTurnToolAuthority(directApiToolRegistry, {
          explicitToolNames: (body.toolNames ?? directApiToolRegistry.list().map(tool => tool.name)).filter(name => memoryToolAllowed(name, memoryPolicy)), declaredSkillToolNames,
          personaAllowedTools: persona?.allowedTools, personaDeniedTools: persona?.deniedTools,
        })
        const delegationToolRegistry = withSelectedBrowserTarget(turnToolAuthority.delegation, activeRemoteBrowser)
        const authorizedToolRegistry = withSelectedBrowserTarget(turnToolAuthority.own, activeRemoteBrowser)
        const agentToolRegistry = withContextualToolExposure(authorizedToolRegistry, {
          previousMessages,
          surface: requestSurface,
          semanticRouting: true,
          activeRemoteBrowser,
          selectedGroups: routing.decision.toolGroups,
          botToolGroups: turnRoleBot?.toolGroups,
          routedMode: initialMode,
          routingConfidence: routing.decision.confidence,
          routingFallback: routing.decision.fallback,
          activeWritingDocument: Boolean(getDocRegistry().getActiveId()),
          swarmSession: sessionId.startsWith('swarm_'),
          supplementalToolNames: autoLoadedSkillToolNames,
          declaredSkillToolNames,
          requestInput: finalPrompt,
          explicitToolNames: resolveInstantModeToolNames(
            finalPrompt,
            initialMode,
            body.toolNames,
            routing.decision.executionIntent,
            routing.decision.mode,
            activeRemoteBrowser,
          ),
        })
        const closedToolSurface = body.toolNames !== undefined || declaredSkillToolNames.size > 0
        const agentsFiles = await collectAgentsMd({
          cwd: requestCwd,
          includeUserLevel: !excludesLocalContext(body),
          boundaryRoot: requestWorkspaceRoot,
        })
        const agentsMemory = formatAgentsMdSection(agentsFiles) ?? undefined
        const relevantKnowledgeContext = memoryPolicy.read && memoryPolicy.automaticRead !== false ? await buildChatKnowledgeContext({
          registry: app.chatKnowledgeProviders,
          message: finalPrompt,
          previousMessages,
          allowLocalKnowledge: request.authContext?.kind !== 'extension' && !excludesLocalContext(body),
        }) : undefined
        const { prompt: baseSystemPrompt, systemToolGuidance } = await buildDeferredSystemPrompt({
          config: runtime.config,
          profile: initialMode === 'instant' ? 'instant' : 'agent',
          longTermInjectKb: roleBotLongTermInjectKb(turnRoleBot),
          skillInventory: turnRoleBot ? (turnRoleBot.skills ?? []) : undefined,
          tools: agentToolRegistry,
          skills: runtime.skillRegistry,
          fileMemory: !excludesLocalContext(body) && memoryPolicy.read && memoryPolicy.automaticRead !== false ? resolveScopedFileMemoryReadView(
            runtime.fileMemory,
            runtime.fileMemoryRegistry,
            scopeTags,
          ) : undefined,
          agentsMemory,
          relevantMemoryContext: relevantKnowledgeContext,
          customInstructions: resolveCustomInstructions(persona?.systemPromptAddition, body),
          projectContext,
          cwd: requestCwd,
          workspaceRoot: requestWorkspaceRoot,
          sessionId,
          closedToolSurface,
          includeDailyNotes: false,
        })
        const systemPrompt = skillPrefix + botSkillPrefix + baseSystemPrompt
        const strictFinalAnswerProtocol =
          process.env.SEPILOTD_STRICT_ANSWER_PROTOCOL === '1' || skillPrefix.trim().length > 0

        const approvalCallback: ApprovalCallback = (toolCall, requestId, options) =>
          runtime.approvalRegistry.waitForApproval({
            sessionId,
            toolCall,
            requestId,
            runId: messageId,
            recheckPolicy: options?.recheckPolicy,
            forcePrompt: options?.forcePrompt,
            previewDiff: options?.previewDiff,
            signal: options?.signal,
          })
        const requestQuestion = createQuestionRequester(runtime.questions)

        const createModeRouter = (nextSelection: typeof selection) =>
          new AgentModeRouter({
            systemToolGuidance,
            provider: nextSelection.provider,
            tools: agentToolRegistry,
            authorizedTools: authorizedToolRegistry,
            delegationTools: delegationToolRegistry,
            activeRemoteBrowser,
            policy: runtime.policyEngine,
            autonomy: effectiveAutonomy,
            auxiliaryLlmBudget,
            semanticIndex: excludesLocalContext(body) ? undefined : runtime.semanticIndex,
            systemPrompt,
            previousMessages,
            maxIterations: resolveChatMaxIterations({ ...body, maxIterations: body.maxIterations ?? turnRoleBot?.maxIterations }),
            ...roleBotModeRouterOptions(turnRoleBot),
            hardMaxIterations: resolveChatHardMaxIterations(body),
            auditLogger: runtime.auditLogger,
            usageTracker: runtime.usageTracker,
            spendBudget: runtime.config.limits,
            hookRegistry: runtime.hookRegistry,
            deviceName: runtime.config.device.name,
            thinkingLevel: body.thinkingLevel ?? runtime.config.agent.thinkingLevel,
            thinkingLevelSource: body.thinkingLevel === undefined ? 'default' : 'request',
            maxTokens: body.maxTokens,
            temperature: body.temperature,
            textDeltaMode: body.textDeltaMode,
            ragEnabled: body.ragEnabled ?? turnRoleBot?.documents,
            panelPersonas: resolvedPanelPersonas,
            panelStrategy: body.panelStrategy,
            llmCache: runtime.llmCache,
            providerCircuitBreaker: runtime.providerCircuitBreaker,
            defaultMode: runtime.config.agent.mode,
            graphRegistry: runtime.graphRegistry,
            intentModeHint: {
              mode: routing.decision.mode,
              confidence: routing.decision.confidence,
              fallback: routing.decision.fallback,
              executionIntent: routing.decision.executionIntent,
              contractRelation: routing.decision.contractRelation,
            },
            approvalCallback,
            evaluateAutoApproval: (toolCall) =>
              runtime.approvalRegistry.tryAutoApproval({ sessionId, toolCall, runId: messageId }),
            requestQuestion,
            ...createRuntimeBackedModeRouterOptions(runtime),
            strictFinalAnswerProtocol,
            reviewToollessFinals: true,
          })

        const outputTracker = createAgentOutputTracker()
        let totalUsage = { inputTokens: 0, outputTokens: 0 }
        let stopReason: RunStopReason | undefined
        const toolCalls: ToolCall[] = []
        let activeSelection = selection
        let terminalError: ApiError | null = null
        let backgroundProgressEventCount = 0
        let backgroundPartialContent = ''
        let backgroundPartialLastWriteAt = 0

        const requestMode = routing.effectiveMode as AgentMode | undefined
        const consumeEvent = async (event: AgentEvent): Promise<void> => {
          await persistAgentSessionEvent(runtime.sessions, sessionId, event)
          if (backgroundChatRequest) {
            if (backgroundChatJobId) getBackgroundChatEventHub(app).push(backgroundChatJobId, event)
            backgroundProgressEventCount += 1
            let forcePartialWrite = false
            if (event.type === 'text_delta' && typeof event.text === 'string') {
              backgroundPartialContent = `${backgroundPartialContent}${event.text}`.slice(
                -BACKGROUND_CHAT_PARTIAL_CONTENT_LIMIT,
              )
              const now = Date.now()
              if (
                backgroundPartialContent &&
                (backgroundPartialLastWriteAt === 0 ||
                  now - backgroundPartialLastWriteAt >= BACKGROUND_CHAT_PARTIAL_WRITE_INTERVAL_MS)
              ) {
                backgroundPartialLastWriteAt = now
                forcePartialWrite = true
              }
            }
            updateBackgroundChatProgress(
              getBackgroundChatStore(app),
              backgroundChatJobId,
              event,
              backgroundProgressEventCount,
              backgroundPartialContent || undefined,
              forcePartialWrite,
            )
            if (event.type === 'state_board') {
              updateBackgroundChatTodos(getBackgroundChatStore(app), backgroundChatJobId, event.todos)
            }
          }
          outputTracker.consume(event)
          if (event.type === 'done') {
            totalUsage = event.usage
            if (event.stopReason) stopReason = event.stopReason
          }
          if (event.type === 'tool_call') toolCalls.push(event.toolCall)
          if (event.type === 'error') {
            terminalError = event.error
          }
        }

        let clientDisconnected = false
        let activeRunRouter: AgentModeRouter | null = null
        const releaseDisconnect = backgroundChatRequest
          ? () => {}
          : registerSseDisconnectHandler(request, reply, () => {
              clientDisconnected = true
              void activeRunRouter?.stop().catch(() => {})
            })

        let liveViewTap: LiveViewTap | undefined
        const stopQuestionRelay = backgroundChatJobId
          ? relaySessionQuestions(runtime.sessionWatchBroker, sessionId, (event) => {
              backgroundProgressEventCount += 1
              updateBackgroundChatProgress(getBackgroundChatStore(app), backgroundChatJobId, event, backgroundProgressEventCount)
            })
          : () => {}
        try {
          for (let attemptIndex = 0; attemptIndex < selections.length; attemptIndex += 1) {
            const attemptSelection = selections[attemptIndex]!
            const nextSelection = selections[attemptIndex + 1]
            const attempt = attemptIndex + 1
            const modeRouter = createModeRouter(attemptSelection)
            activeRunRouter = modeRouter
            const buffer: AgentEvent[] = []
            let committed = false
            let retrying = false
            const unregisterBackgroundRun = registerBackgroundChatRun(
              app,
              backgroundChatJobId,
              sessionId,
              modeRouter,
            )

            await appendChatProviderAttemptEvent(
              runtime.sessions,
              sessionId,
              attemptSelection,
              attempt,
              'started',
            )

            const attemptViewTap = createLiveViewTap({
              views: liveViewRegistry(runtime.toolRegistry),
              sessionId,
              stills: runtime.config.views?.stills ?? DEFAULT_LIVE_VIEW_STILLS,
            })
            liveViewTap = attemptViewTap
            try {
              for await (const event of attemptViewTap.wrap(modeRouter.run(
                agentInput,
                {
                  sessionId,
                  userMessageId: messageId,
                  provider: attemptSelection.provider.id,
                  model: attemptSelection.model,
                  cwd: requestCwd,
                  workspaceRoot: requestWorkspaceRoot,
                  workspaceIsolation: requestWorkspaceIsolation,
                  executionPolicy: {
                    requestedAutonomy: autonomyResolution.requested,
                    configuredAutonomy: autonomyResolution.configured,
                    effectiveAutonomy: autonomyResolution.effective,
                    clamped: autonomyResolution.clamped,
                    clampReason: autonomyResolution.reason,
                    agentMode: requestMode ?? runtime.config.agent.mode ?? 'auto',
                    primaryAgentId: runtime.primaryAgents?.get(sessionId),
                    workspaceBoundary: requestWorkspaceRoot ? 'strict' : 'unrestricted',
                    freshApprovalRequired: body.requireToolApproval === true,
                  },
                  ...(backgroundChatJobId ? { backgroundJobId: backgroundChatJobId } : {}),
                  ...(requestSurface ? { surface: requestSurface } : {}),
                  providerAttempt: { attempt, isFallbackPending: () => retrying },
                  ...(turnRoleBot?.id ? { roleBotId: turnRoleBot.id } : {}),
                  ...(body.toolNames !== undefined ? { requestedToolNames: body.toolNames } : {}),
                  requestAuthorityComplete: true,
                  systemPrompt,
                  previousMessages,
                  toolAllowlist: authorizedToolRegistry.list().map((tool) => tool.name),
                  delegationToolAllowlist: delegationToolRegistry.list().map((tool) => tool.name),
                  ...resolveSkillExecutionContext(
                    loadedExecutionSkillIds,
                    new Set([...declaredSkillToolNames, ...autoLoadedSkillToolNames]),
                  ),
                  runContract: previousRunContract,
                  runContractScope: 'previous-turn',
                  deadlineAt: body.deadlineAt,
                  completionRequest: body.completionRequest,
                  memoryPolicy,
                  memoryQuery: finalPrompt,
                  scopeTags,
                  primaryAgentId: runtime.primaryAgents?.get(sessionId),
                  autoApprove: runtime.autoApprove,
                  requireToolApproval: body.requireToolApproval,
                },
                requestMode,
              ))) {
                if (
                  event.type === 'error' &&
                  nextSelection &&
                  canRetryChatProviderAttempt(attemptSelection, event.error, committed, true)
                ) {
                  recordChatProviderFailure(runtime, attemptSelection, event.error)
                  await appendChatProviderAttemptEvent(
                    runtime.sessions,
                    sessionId,
                    attemptSelection,
                    attempt,
                    'failed',
                    {
                      error: event.error,
                      retryable: true,
                      nextSelection,
                    },
                  )
                  await consumeEvent(
                    providerRetryThinkingEvent(attemptSelection, nextSelection, event.error),
                  )
                  retrying = true
                  break
                }

                if (!committed) {
                  buffer.push(event)
                  if (!isAgentAttemptCommitted(event)) {
                    continue
                  }
                  committed = true
                  activeSelection = attemptSelection
                  for (const bufferedEvent of buffer) {
                    await consumeEvent(bufferedEvent)
                  }
                  buffer.length = 0
                  continue
                }

                await consumeEvent(event)
              }
            } finally {
              unregisterBackgroundRun()
            }

            if (clientDisconnected) {
              break
            }

            if (retrying) {
              continue
            }

            if (isBackgroundChatCancelled(app, backgroundChatJobId)) {
              terminalError = {
                code: 'CONFLICT',
                message: 'Background chat was cancelled.',
                details: { reason: 'BACKGROUND_CHAT_CANCELLED' },
              }
              break
            }

            if (!committed) {
              activeSelection = attemptSelection
              for (const bufferedEvent of buffer) {
                await consumeEvent(bufferedEvent)
              }
            }
            break
          }
        } finally {
          releaseDisconnect()
          stopQuestionRelay()
        }

        const liveViewRecords = liveViewTap?.records() ?? []
        const finalTerminalError = terminalError as ApiError | null
        if (finalTerminalError) {
          recordChatProviderFailure(runtime, activeSelection, finalTerminalError)
          await appendChatProviderAttemptEvent(
            runtime.sessions,
            sessionId,
            activeSelection,
            activeSelection.rank + 1,
            'failed',
            { error: finalTerminalError, retryable: false },
          )
          if (!backgroundChatRequest) {
            try {
              publishChatCompletionNotification(runtime.config, {
                outcome: 'failed',
                sessionId,
                sessionTitle: session.title,
                durationMs: Date.now() - chatStartedAt,
                surface: requestSurface,
                errorMessage: finalTerminalError.message ?? finalTerminalError.code,
              })
            } catch {
            }
          }

          const retainedEvidenceIncomplete = backgroundChatRequest
            ? null
            : outputTracker.providerFailureContent(finalTerminalError)
          if (retainedEvidenceIncomplete) {
            const failureStopReason = stopReasonProviderError({
              layer: finalTerminalError.code,
              summary: finalTerminalError.message,
            })
            await persistAgentSessionEvent(runtime.sessions, sessionId, {
              type: 'recovery',
              scope: 'output_synthesis',
              kind: 'provider_failure_with_retained_evidence',
              action: 'synthesize_from_retained_evidence',
              message: 'The provider failed after successful tool execution; closing the foreground turn with a deterministic incomplete response from retained evidence.',
              recoverable: true,
              details: {
                provider: activeSelection.provider.id,
                model: activeSelection.model,
                errorCode: finalTerminalError.code,
              },
            })
            await runtime.sessions.appendEvent(sessionId, {
              type: 'assistant_message',
              id: randomUUID(),
              timestamp: new Date().toISOString(),
              content: retainedEvidenceIncomplete,
              ...(liveViewRecords.length > 0 ? { views: liveViewRecords } : {}),
            })
            await persistAgentSessionEvent(runtime.sessions, sessionId, {
              type: 'done',
              usage: totalUsage,
              stopReason: failureStopReason,
            })
            return {
              data: {
                sessionId,
                messageId,
                content: retainedEvidenceIncomplete,
                toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
                usage: totalUsage,
                stopReason: failureStopReason,
                routerDecision:
                  routing.decision.fallback && routing.decision.reason === 'router disabled'
                    ? undefined
                    : {
                        mode: routing.decision.mode,
                        persona: routing.decision.persona,
                        skillIds: routing.decision.skillIds,
                        toolGroups: routing.decision.toolGroups,
                        confidence: routing.decision.confidence,
                        reason: routing.decision.reason,
                        fallback: routing.decision.fallback,
                        latencyMs: routing.decision.latencyMs,
                      },
              },
            }
          }

          await runtime.sessions.updateMeta?.(sessionId, { status: 'abandoned' })
          return reply
            .status(finalTerminalError.code === 'SERVICE_UNAVAILABLE' ? 503 : 500)
            .send({ error: finalTerminalError })
        }
        recordChatProviderSuccess(runtime, activeSelection)
        await appendChatProviderAttemptEvent(
          runtime.sessions,
          sessionId,
          activeSelection,
          activeSelection.rank + 1,
          'succeeded',
        )
        await updateChatSessionProviderMeta(runtime.sessions, sessionId, activeSelection)

        const syntheticMessage = outputTracker.syntheticMessageEvent()
        if (syntheticMessage) {
          await persistAgentSessionEvent(runtime.sessions, sessionId, syntheticMessage)
        }
        const content = outputTracker.finalContent()

        await extractAndStoreArtifacts(runtime, sessionId, content)

        await runtime.sessions.appendEvent(sessionId, {
          type: 'assistant_message',
          id: randomUUID(),
          timestamp: new Date().toISOString(),
          content,
          ...(liveViewRecords.length > 0 ? { views: liveViewRecords } : {}),
        })
        if (!stopReason || stopReason.kind === 'completed') {
          app.sessionTitleUpdates?.schedule({
            sessions: runtime.sessions,
            session,
            provider: activeSelection.provider,
            model: activeSelection.model,
            firstMessage: finalPrompt,
            assistantReply: content,
          })
          if (!excludesLocalContext(body)) triggerDreamingTurn(runtime.dreaming, sessionId, 'chat', scopeTags)
        }
        if (!backgroundChatRequest) {
          try {
            publishChatCompletionNotification(runtime.config, {
              outcome: 'completed',
              sessionId,
              sessionTitle: session.title,
              durationMs: Date.now() - chatStartedAt,
              surface: requestSurface,
            })
          } catch {
          }
        }

        return {
          data: {
            sessionId,
            messageId,
            content,
            toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
            usage: totalUsage,
            ...(stopReason ? { stopReason } : {}),
            routerDecision:
              routing.decision.fallback && routing.decision.reason === 'router disabled'
                ? undefined
                : {
                    mode: routing.decision.mode,
                    persona: routing.decision.persona,
                    skillIds: routing.decision.skillIds,
                    toolGroups: routing.decision.toolGroups,
                    confidence: routing.decision.confidence,
                    reason: routing.decision.reason,
                    fallback: routing.decision.fallback,
                    latencyMs: routing.decision.latencyMs,
                  },
          },
        }
      } catch (error) {
        const failedSession = await runtime.sessions.get(sessionId).catch(() => null)
        if (failedSession?.status === 'active') {
          await runtime.sessions.updateMeta?.(sessionId, { status: 'abandoned' })
        }
        throw error
      } finally {
        runLease?.release()
        sessionLeaseLifecycle.releaseRun()
        if (idempotencyRunKey) {
          idempotencyRuns?.delete(idempotencyRunKey)
        }
      }
    },
  )
}
