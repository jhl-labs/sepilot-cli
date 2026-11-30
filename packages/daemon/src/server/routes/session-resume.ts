import { resolveResumeAutonomy } from '../runtime/resume-autonomy.js'
import { randomUUID } from 'node:crypto'
import type { AgentEvent } from '@sepilotd/core'
import type { FastifyInstance } from 'fastify'
import '../fastify-types.js'
import { AgentModeRouter } from '../../agent/mode-router.js'
import type { ApprovalCallback } from '../../agent/engine.js'
import { stopReasonClientDisconnected } from '../../agent/stop-reason.js'
import { appendStateBoardEvent } from '../../agent/graph/state-board-journal.js'
import {
  recoverStateBoard,
  latestStateBoardAt,
  applyRecoveredBoard,
} from '../../agent/graph/state-board-recover.js'
import { isStateBoardEnabled } from '../../agent/graph/state-board.js'
import { zodRequestValidation } from './utils.js'
import {
  checkpointMatchesSessionTurn,
  describeRunResumeTarget,
  findRecordedApprovalResume,
  publishedRunApproval,
  CONSUMED_APPROVAL_ERROR,
  prepareRunResume,
  reconcileCheckpointSteering,
  refreshResumeFileMemory,
  resumeToolPlanMemoryIndex,
  SUPERSEDED_CHECKPOINT_ERROR,
} from '../runtime/resume.js'
import {
  toRunLimiterApiError,
  type RunLease,
} from '../runtime/run-limiter.js'
import { persistAgentSessionEvent } from '../session-events.js'
import { resolveApiActor } from '../request-actor.js'
import {
  buildSseResponseHeaders,
  createAgentInactivityProbe,
  createSseLifecycle,
  isSubstantiveAgentActivity,
  registerSseDisconnectHandler,
  resolveAgentInactivityMs,
  resolvePendingDecisionTimeoutMs,
  trackSseConnection,
} from '../sse-response.js'
import { createAgentStreamOutputTracker } from './agent-stream-output.js'
import { createQuestionRequester } from '../../tools/question.js'
import { checkpointMatchesSessionWorkspace } from './request-cwd.js'
import {
  assertCheckpointPendingToolCalls,
  CheckpointToolScopeError,
  resolveCheckpointToolRegistry,
} from '../runtime/resume-tools.js'
import {
  sessionIdParamsSchema,
  sessionResumeRequestInputSchema,
  type SessionIdParams,
  type SessionResumeBody,
} from './sessions-schema.js'

export function registerSessionResumeRoute(app: FastifyInstance): void {
  const runtime = app.runtime

  app.post<{ Params: SessionIdParams; Body: SessionResumeBody }>('/sessions/:id/resume', {
    preValidation: zodRequestValidation({
      params: {
        schema: sessionIdParamsSchema,
        message: 'Invalid session id',
      },
      body: {
        schema: sessionResumeRequestInputSchema,
        message: 'Invalid resume request body',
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
    const requestActor = resolveApiActor(request.authContext, 'api:resume')

    const checkpointClaim = await runtime.runCheckpoints?.claim(params.id)
    if (checkpointClaim?.status === 'busy') {
      await runtime.auditLogger?.log?.({
        timestamp: new Date().toISOString(),
        event: 'session.resume.blocked',
        device: runtime.config.device.name,
        session: params.id,
        actor: requestActor,
        reason: 'already_running',
        force: Boolean(body.force),
      })
      return reply.status(409).send({
        error: {
          code: 'RESUME_ALREADY_RUNNING',
          message: 'A resume run is already active for this session',
        },
      })
    }
    if (checkpointClaim?.status === 'unavailable') {
      await runtime.auditLogger?.log?.({
        timestamp: new Date().toISOString(),
        event: 'session.resume.blocked',
        device: runtime.config.device.name,
        session: params.id,
        actor: requestActor,
        reason: 'checkpoint_unavailable',
        checkpointStatus: checkpointClaim.issue.status,
        force: Boolean(body.force),
      })
      return reply.status(409).send({
        error: {
          code: 'RESUME_CHECKPOINT_UNAVAILABLE',
          message: checkpointClaim.issue.message,
        },
      })
    }

    const claimedRun = checkpointClaim?.status === 'claimed' ? checkpointClaim : undefined

    const sessionLease = runtime.sessionBusy
      ? await runtime.sessionBusy.acquireLeaseWithGrace(params.id)
      : undefined
    if (runtime.sessionBusy && !sessionLease) {
      await claimedRun?.release()
      return reply.status(409).send({
        error: {
          code: 'BUSY',
          message: 'This session is already processing another turn; it did not free up within the grace window. Wait a moment and retry.',
        },
      })
    }

    try {
    const session = await runtime.sessions.get(params.id)
    if (!session) {
      return reply.status(404).send({
        error: { code: 'NOT_FOUND', message: 'Session not found' },
      })
    }

    const steeringEvents = await runtime.sessions.getEvents(params.id)
    const inspection = claimedRun ? await runtime.runCheckpoints.inspect(params.id) : undefined
    if (inspection?.status === 'unavailable') {
      return reply.status(409).send({ error: {
        code: 'RESUME_CHECKPOINT_UNAVAILABLE', message: inspection.issue.message,
      } })
    }
    const regularCheckpoint = inspection?.status === 'available' ? inspection.checkpoint : undefined
    if (regularCheckpoint) reconcileCheckpointSteering(regularCheckpoint, steeringEvents)
    const publishedApproval = regularCheckpoint
      && checkpointMatchesSessionTurn(regularCheckpoint, steeringEvents)
      && checkpointMatchesSessionWorkspace(session, regularCheckpoint)
      ? publishedRunApproval(regularCheckpoint, steeringEvents) : undefined
    if (publishedApproval?.awaitingDecision) {
      return reply.status(409).send({ error: {
        code: 'APPROVAL_REQUIRED', message: 'Answer the existing approval request to continue this run.',
        details: { requestId: publishedApproval.requestId },
      } })
    }
    const recordedApproval = !regularCheckpoint || publishedApproval
      ? await findRecordedApprovalResume(runtime, session, steeringEvents) : null
    if (publishedApproval && !recordedApproval) {
      return reply.status(409).send({ error: CONSUMED_APPROVAL_ERROR })
    }
    const checkpoint = recordedApproval?.checkpoint ?? regularCheckpoint
    if (!checkpoint) {
      return reply.status(404).send({
        error: { code: 'NOT_FOUND', message: 'No resumable run checkpoint found' },
      })
    }
    const checkpointedAt = 'requestId' in checkpoint ? checkpoint.createdAt : checkpoint.checkpointedAt
    const resumedAutonomy = resolveResumeAutonomy(checkpoint.autonomy, runtime.autonomy)
    if (checkpoint.autonomy !== undefined && checkpoint.autonomy !== runtime.autonomy) checkpoint.requireToolApproval = true
    if (!checkpointMatchesSessionWorkspace(session, checkpoint)) {
      await claimedRun?.release()
      return reply.status(409).send({
        error: {
          code: 'WORKSPACE_BINDING_CHANGED',
          message: 'The session workspace changed; this run checkpoint cannot resume',
        },
      })
    }
    if (!checkpointMatchesSessionTurn(checkpoint, steeringEvents)) {
      await claimedRun?.release()
      return reply.status(409).send({ error: SUPERSEDED_CHECKPOINT_ERROR })
    }
    reconcileCheckpointSteering(checkpoint, steeringEvents)
    let checkpointTools
    try {
      checkpointTools = recordedApproval?.tools ?? resolveCheckpointToolRegistry(runtime.toolRegistry, checkpoint)
      if (
        'pendingToolExecution' in checkpoint
        && checkpoint.pendingToolExecution
        && !checkpoint.pendingToolExecution.userActionRequired
        && !checkpoint.pendingToolExecution.supersededBySteering
      ) {
        assertCheckpointPendingToolCalls(
          checkpoint,
          checkpoint.pendingToolExecution.toolCalls,
          checkpoint.pendingToolExecution.startIndex,
        )
      }
    } catch (error) {
      await claimedRun?.release()
      return reply.status(409).send({
        error: {
          code: 'RESUME_TOOL_SCOPE_INVALID',
          message: error instanceof CheckpointToolScopeError
            ? error.message
            : 'The checkpoint tool scope is invalid',
        },
      })
    }
    const preparation = 'requestId' in checkpoint ? {
      assessment: {
        mode: 'exact' as const, forceRequired: false,
        currentTool: checkpoint.toolCalls[checkpoint.currentToolIndex]?.name, currentToolCount: 1,
      },
      execution: null,
      parallelCompletions: new Map(),
    } : await prepareRunResume(
      checkpoint, checkpointTools, runtime.toolExecutions, runtime.policyEngine, resumedAutonomy, body.force === true,
    )
    const resumableRun = preparation.assessment
    const recoveredResult = preparation.execution?.result?.recovery === 'probe'
    if (resumableRun.forceRequired && body.force !== true) {
      await runtime.auditLogger?.log?.({
        timestamp: new Date().toISOString(),
        event: 'session.resume.blocked',
        device: runtime.config.device.name,
        session: checkpoint.sessionId,
        actor: requestActor,
        reason: 'force_required',
        force: Boolean(body.force),
        checkpointedAt,
        mode: resumableRun.mode,
        currentTool: resumableRun.currentTool,
        currentToolCount: resumableRun.currentToolCount,
      })
      await claimedRun?.release()
      return reply.status(409).send({
        error: {
          code: 'RESUME_REQUIRES_FORCE',
          message: `Resuming this checkpoint may replay ${describeRunResumeTarget(resumableRun)}. Retry with force: true to continue.`,
        },
      })
    }

    const provider = runtime.providerRegistry.get(checkpoint.provider)
    if (!provider) {
      await claimedRun?.release()
      return reply.status(503).send({
        error: {
          code: 'SERVICE_UNAVAILABLE',
          message: `Provider ${checkpoint.provider} is unavailable for resume`,
        },
      })
    }

    let runLease: RunLease | undefined
    try {
      runLease = await runtime.runLimiter?.acquire()
    } catch (error) {
      await claimedRun?.release()
      return reply.status(503).send({
        error: toRunLimiterApiError(error),
      })
    }

    let lifecycle: ReturnType<typeof createSseLifecycle> | null = null
    try {
      await runtime.auditLogger?.log?.({
        timestamp: new Date().toISOString(),
        event: 'session.resume.started',
        device: runtime.config.device.name,
        session: checkpoint.sessionId,
        actor: requestActor,
        force: Boolean(body.force),
        checkpointedAt,
        mode: resumableRun.mode,
        currentTool: resumableRun.currentTool,
        currentToolCount: resumableRun.currentToolCount,
      })

      let clientClosed = false
      let terminalDoneEvent: Extract<AgentEvent, { type: 'done' }> | null = null
      const send = (event: string, data: unknown) => {
        if (clientClosed || reply.raw.destroyed || reply.raw.writableEnded) {
          return
        }
        const frame = `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
        try {
          reply.raw.write(frame)
        } catch {
          stopRun()
        }
      }

      const approvalCallback: ApprovalCallback = (toolCall, requestId, options) =>
        runtime.approvalRegistry.waitForApproval({
          sessionId: checkpoint.sessionId,
          toolCall,
          requestId,
          recheckPolicy: options?.recheckPolicy,
          forcePrompt: options?.forcePrompt,
          previewDiff: options?.previewDiff,
            signal: options?.signal,
        })
      const requestQuestion = createQuestionRequester(runtime.questions)

      if (checkpoint.graphState) {
        const events = steeringEvents

        if (isStateBoardEnabled()) {
          const boardAt = latestStateBoardAt(events)
          const checkpointAt = Date.parse(checkpointedAt)
          if (
            boardAt !== undefined
            && (!Number.isFinite(checkpointAt) || boardAt > checkpointAt)
          ) {
            applyRecoveredBoard(checkpoint.graphState, recoverStateBoard(events))
          }
        }
      }

      const liveFileMemory = await refreshResumeFileMemory(checkpoint, runtime)
      let pendingExecution = preparation.execution
      const modeRouter = new AgentModeRouter({
        provider,
        tools: checkpointTools,
        policy: runtime.policyEngine,
        autonomy: resumedAutonomy,
        maxIterations: checkpoint.maxIterations,
        systemPrompt: checkpoint.systemPrompt,
        liveFileMemory,
        semanticIndex: resumeToolPlanMemoryIndex(checkpoint, runtime),
        auditLogger: runtime.auditLogger,
        usageTracker: runtime.usageTracker,
        spendBudget: runtime.config.limits,
        hookRegistry: runtime.hookRegistry,
        deviceName: runtime.config.device.name,
        thinkingLevel: checkpoint.thinkingLevel,
        thinkingLevelSource: checkpoint.thinkingLevelSource,
        textDeltaMode: checkpoint.textDeltaMode,
        llmCache: runtime.llmCache,
        providerCircuitBreaker: runtime.providerCircuitBreaker,
        graphRegistry: runtime.graphRegistry,
        activeRuns: runtime.activeRuns,
        approvalCallback,
        evaluateAutoApproval: (toolCall) =>
          runtime.approvalRegistry.tryAutoApproval({
            sessionId: checkpoint.sessionId,
            toolCall,
          }),
        requestQuestion,
        saveApprovalCheckpoint: (nextCheckpoint) =>
          runtime.approvalCheckpoints.save(nextCheckpoint),
        clearApprovalCheckpoint: (requestId) =>
          runtime.approvalCheckpoints.delete(requestId),
        saveRunCheckpoint: (nextCheckpoint) =>
          runtime.runCheckpoints.save(nextCheckpoint),
        clearRunCheckpoint: (nextSessionId) =>
          runtime.runCheckpoints.delete(nextSessionId),
        journalStateBoard: isStateBoardEnabled()
          ? (nextSessionId, board) =>
              appendStateBoardEvent(runtime.sessions, nextSessionId, board)
          : undefined,
        journalSteeringConsumed: (nextSessionId, noteId) =>
          runtime.sessions.appendEvent(nextSessionId, {
            type: 'steering_consumed',
            id: randomUUID(),
            timestamp: new Date().toISOString(),
            noteId,
          }),
        loadToolExecution: async (nextSessionId, parallelExecutionId) => {
          const receipt = parallelExecutionId
            ? preparation.parallelCompletions.get(parallelExecutionId)
            : pendingExecution
          return receipt?.sessionId === nextSessionId
            ? receipt
            : runtime.toolExecutions.get(nextSessionId, parallelExecutionId)
        },
        saveToolExecution: async (record) => {
          await runtime.toolExecutions.save(record)
          if (!record.parallel && pendingExecution?.sessionId === record.sessionId) pendingExecution = null
        },
        clearToolExecution: (nextSessionId) =>
          runtime.toolExecutions.clearActive(nextSessionId),
        editSnapshotStore: runtime.editSnapshotStore,
        toolStatsStore: runtime.toolStatsStore,
        workspaceMutationTracker: runtime.workspaceMutationTracker,
        pluginEvents: runtime.pluginEvents,
        reviewToollessFinals: true,
      })

      const stopRun = () => {
        clientClosed = true
        if (!terminalDoneEvent) void modeRouter.stop('client_disconnected').catch(() => {})
      }

      reply.hijack()
      if (request.raw.aborted || reply.raw.destroyed) {
        stopRun()
      } else {
        registerSseDisconnectHandler(request, reply, stopRun)
        trackSseConnection(app, request, reply, { label: 'session-resume' })
        reply.raw.writeHead(200, buildSseResponseHeaders(request, {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache',
          Connection: 'keep-alive',
          'X-Request-ID': request.requestId ?? randomUUID(),
        }))
      }

      const AGENT_INACTIVITY_MS = resolveAgentInactivityMs()
      const inactivityProbe = createAgentInactivityProbe()
      lifecycle = createSseLifecycle({
        reply,
        inactivityMs: AGENT_INACTIVITY_MS,
        pendingDecision: () => inactivityProbe.pendingDecision(),
        decisionTimeoutMs: resolvePendingDecisionTimeoutMs(),
        onInactivity: () => {
          void modeRouter.stop().catch(() => {})
        },
        onDecisionTimeout: () => {
          void modeRouter.stop().catch(() => {})
        },
      })

      send('session', { sessionId: checkpoint.sessionId })

      const outputTracker = createAgentStreamOutputTracker()
      let finalContent = ''
      let terminalStateChangeEvent: Extract<AgentEvent, { type: 'state_change' }> | null = null
      const persistOutcome = async (done: Extract<AgentEvent, { type: 'done' }> | null) => {
        const cancelled = done?.stopReason?.kind === 'cancelled'
        const synthetic = cancelled ? null : outputTracker.syntheticMessageEvent()
        finalContent = cancelled ? '' : synthetic?.content ?? outputTracker.finalContent()
        if (finalContent) {
          await runtime.sessions.appendEvent(checkpoint.sessionId, {
            type: 'assistant_message',
            id: randomUUID(),
            timestamp: new Date().toISOString(),
            content: finalContent,
          })
        }
        if (done) await persistAgentSessionEvent(runtime.sessions, checkpoint.sessionId, done)
        if (synthetic) send(synthetic.type, synthetic)
      }
      try {
        const resumedRun = 'requestId' in checkpoint
          ? modeRouter.resumeFromApprovalCheckpoint(checkpoint, recordedApproval!.decision)
          : modeRouter.resumeFromRunCheckpoint(checkpoint)
        for await (const event of resumedRun) {
          if (isSubstantiveAgentActivity(event)) {
            lifecycle.recordEvent()
            inactivityProbe.note(event)
          }

          outputTracker.consume(event)
          if (event.type === 'done') {
            if (lifecycle.isInactivityTripped()) break
            terminalDoneEvent = event
            lifecycle.dispose()
            await persistOutcome(event)
            continue
          }
          if (event.type === 'state_change' && event.state === 'done') {
            terminalStateChangeEvent = event
            continue
          }

          send(event.type, event)
          await persistAgentSessionEvent(runtime.sessions, checkpoint.sessionId, event)
        }

        if (lifecycle.isInactivityTripped()) {
          throw new Error('Resume stopped after an inactivity timeout.')
        }

        if (!terminalDoneEvent) {
          if (clientClosed) {
            terminalDoneEvent = {
              type: 'done', usage: checkpoint.totalUsage, stopReason: stopReasonClientDisconnected(),
            }
          }
          await persistOutcome(terminalDoneEvent)
        }
        if (terminalStateChangeEvent) send(terminalStateChangeEvent.type, terminalStateChangeEvent)
        if (terminalDoneEvent) send(terminalDoneEvent.type, terminalDoneEvent)

        const stopReason = terminalDoneEvent?.stopReason
        const auditOutcome = stopReason?.kind === 'cancelled' ? 'interrupted'
          : terminalDoneEvent && (!stopReason || stopReason.kind === 'completed') ? 'completed' : 'failed'
        await runtime.auditLogger?.log?.({
          timestamp: new Date().toISOString(),
          event: `session.resume.${auditOutcome}`,
          device: runtime.config.device.name,
          session: checkpoint.sessionId,
          actor: requestActor,
          force: Boolean(body.force),
          checkpointedAt,
          mode: resumableRun.mode,
          recoveredResult: Boolean(recoveredResult),
          finalContentPresent: Boolean(finalContent),
          stopReason: stopReason?.code,
        })

        if (!clientClosed) {
          send('close', {})
          reply.raw.end()
        }
      } catch (err) {
        if (lifecycle.isInactivityTripped()) {
          try {
            await runtime.sessions.updateMeta?.(checkpoint.sessionId, { status: 'abandoned' })
            if (!reply.raw.writableEnded) {
              reply.raw.write(
                `event: error\ndata: ${JSON.stringify({
                  type: 'error',
                  error: inactivityProbe.describe({
                    inactivityMs: AGENT_INACTIVITY_MS,
                    provider: provider.id,
                    model: provider.models[0]?.id,
                    activityLabel: 'Resume',
                  }),
                })}\n\n`,
              )
              reply.raw.end()
            }
          } catch {}
          return
        }
        throw err
      }
    } catch (err) {
      try {
        if (!reply.raw.writableEnded) {
          reply.raw.write(
            `event: error\ndata: ${JSON.stringify({
              type: 'error',
              error: {
                code: 'INTERNAL_ERROR',
                message: err instanceof Error ? err.message : String(err),
              },
            })}\n\n`,
          )
        }
      } catch {}
      throw err
    } finally {
      lifecycle?.dispose()
      try {
        if (!reply.raw.writableEnded) reply.raw.end()
      } catch {}
      runLease?.release()
    }
    } finally {
      sessionLease?.release()
      await claimedRun?.release()
    }
  })
}
