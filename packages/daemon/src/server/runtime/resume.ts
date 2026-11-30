import { randomUUID } from 'node:crypto'
import { hasPendingUserInstruction } from '../../agent/user-steering.js'
import { reconcileRecoveredSteeringNotes } from '../../agent/graph/state-board-recover.js'
import { recoveredReactSteering, withSteeringCheckpoint } from '../../agent/react-steering.js'
import type { AutonomyLevel, Message, SessionEvent, SessionMeta, ToolCall } from '@sepilotd/core'
import { checkpointFileMemoryProjection, createLiveFileMemoryPrompt, type LiveFileMemoryPrompt } from '../../agent/system-prompt.js'
import { PENDING_MEMORY_EVIDENCE_KEY } from '../../memory/auto-retrieve.js'
import { resolveScopedFileMemoryReadView } from '../../memory/scoped-file-memory-read-view.js'
import type { PolicyEngine } from '../../security/policy-engine.js'
import type { ApprovalRunCheckpoint } from './checkpoints.js'
import type { RuntimeServices } from './types.js'
import { buildPendingApprovals, findPendingApproval, readRecordedApproval } from '../approval-state.js'
import { checkpointMatchesSessionWorkspace } from '../routes/request-cwd.js'
import { assertApprovalCheckpointIdentity, assertCheckpointPendingToolCalls, CheckpointToolScopeError, resolveCheckpointToolRegistry } from './resume-tools.js'
import {
  resolveToolResumeSafety,
  type ToolRegistry,
} from '../../tools/registry.js'
import { pendingToolReplayCount, type SessionRunCheckpoint } from './runs.js'
import {
  LIVE_RECOVERY_ATTACHMENTS,
  matchesCompletedParallelToolExecution,
  matchesToolExecution,
  supportsToolExecutionEvidence,
  type ToolExecutionRecord,
  type ToolExecutionStore,
} from './tool-executions.js'

export type RunResumeMode = 'exact' | 'replay-safe' | 'replay-risky'

export const SUPERSEDED_CHECKPOINT_ERROR = {
  code: 'RESUME_TURN_SUPERSEDED',
  message: 'The session has moved on from the user request that owns this checkpoint.',
}

export function checkpointMatchesSessionTurn(
  checkpoint: Pick<SessionRunCheckpoint, 'userMessageId' | 'checkpointedAt'> | Pick<ApprovalRunCheckpoint, 'userMessageId' | 'createdAt'>,
  events: readonly SessionEvent[],
): boolean {
  const latest = events.findLast(event => event.type === 'user_message')
  if (checkpoint.userMessageId !== undefined) {
    return typeof checkpoint.userMessageId === 'string' && checkpoint.userMessageId.length > 0
      && latest?.id === checkpoint.userMessageId
  }
  if (!latest) return true
  const savedAt = 'checkpointedAt' in checkpoint ? checkpoint.checkpointedAt : checkpoint.createdAt
  return !(Date.parse(latest.timestamp) > Date.parse(savedAt))
}

type WorkspaceExecutionRuntime = Pick<RuntimeServices, 'sessions'> & Partial<Pick<RuntimeServices,
  'approvalRegistry' | 'approvalDecisions' | 'approvalCheckpoints' | 'runCheckpoints' | 'toolExecutions'
  | 'sessionRuntimeSnapshots' | 'workspaceMutationTracker'
>>

export async function invalidateWorkspaceExecutionState(
  runtime: WorkspaceExecutionRuntime, sessionId: string, reason: string,
): Promise<void> {
  runtime.approvalRegistry?.cancelForSession(sessionId, reason)
  runtime.approvalDecisions?.clear({ sessionId, scope: 'session' })
  const revoked = await Promise.allSettled([
    runtime.approvalCheckpoints?.deleteForSession(sessionId),
    runtime.runCheckpoints?.delete(sessionId, { preserveClaim: true }),
    runtime.toolExecutions?.delete(sessionId),
    runtime.approvalDecisions?.flush(),
  ])
  const failed = revoked.find(result => result.status === 'rejected')
  if (failed) throw failed.reason
  const events = await runtime.sessions.getEvents(sessionId)
  for (const approval of buildPendingApprovals(sessionId, events)) {
    await runtime.sessions.appendEvent(sessionId, {
      type: 'approval_response', id: randomUUID(), timestamp: new Date().toISOString(),
      requestId: approval.requestId, decision: 'denied', approved: false, approvedBy: 'system:workspace',
      note: reason, executionCancelled: true,
    })
  }
  runtime.workspaceMutationTracker?.clearObservations(sessionId)
  runtime.sessionRuntimeSnapshots?.delete(sessionId)
}

type RecordedApprovalRuntime = Pick<RuntimeServices, 'activeRuns' | 'approvalCheckpoints' | 'runCheckpoints' | 'toolExecutions' | 'toolRegistry'>

export const CONSUMED_APPROVAL_ERROR = {
  code: 'APPROVAL_ALREADY_CONSUMED',
  message: 'The recorded approval no longer owns an unstarted call. Resume the session execution checkpoint if available.',
}

export async function recordedApprovalWasConsumed(
  runtime: Pick<RecordedApprovalRuntime, 'runCheckpoints' | 'toolExecutions'>,
  sessionId: string,
  record: NonNullable<ReturnType<typeof readRecordedApproval>>,
): Promise<boolean> {
  if (record.consumed || !runtime.runCheckpoints?.inspect) return true
  const inspection = await runtime.runCheckpoints.inspect(sessionId)
  if (inspection.status === 'unavailable') return true
  if (inspection.status === 'available') {
    const pending = inspection.checkpoint.pendingToolExecution
    if (pending?.awaitingApprovalRequestId !== record.request.id || pending.supersededBySteering) return true
    try {
      assertApprovalCheckpointIdentity(pending.toolCalls[pending.startIndex], record.request)
    } catch (error) {
      if (!(error instanceof CheckpointToolScopeError)) throw error
      return true
    }
  }
  const attempt = await runtime.toolExecutions?.get(sessionId)
  return attempt?.toolCallId === record.request.toolCallId
}

export function publishedRunApproval(checkpoint: SessionRunCheckpoint, events: SessionEvent[]) {
  const pending = checkpoint.pendingToolExecution
  const requestId = pending?.awaitingApprovalRequestId
  if (!requestId || pending.supersededBySteering
    || !events.some(event => event.type === 'approval_request' && event.id === requestId)) return undefined
  return { requestId, awaitingDecision: findPendingApproval(checkpoint.sessionId, events, requestId) !== null }
}

export async function findRecordedApprovalResume(
  runtime: RecordedApprovalRuntime,
  session: SessionMeta,
  events: readonly SessionEvent[],
) {
  if (!runtime.approvalCheckpoints || runtime.activeRuns?.get(session.id)) return null
  const latest = events.findLast(event =>
    event.type === 'user_message' || event.type === 'approval_request' || event.type === 'approval_response')
  if (latest?.type !== 'approval_response') return null
  const record = readRecordedApproval(events, latest.requestId)
  if (!record || await recordedApprovalWasConsumed(runtime, session.id, record)) return null
  const checkpoint = await runtime.approvalCheckpoints.get(latest.requestId)
  if (!checkpoint || checkpoint.sessionId !== session.id || checkpoint.requestId !== latest.requestId
    || !checkpointMatchesSessionWorkspace(session, checkpoint) || !checkpointMatchesSessionTurn(checkpoint, events)) return null
  try {
    const tools = resolveCheckpointToolRegistry(runtime.toolRegistry, checkpoint)
    assertApprovalCheckpointIdentity(checkpoint.toolCalls[checkpoint.currentToolIndex], record.request)
    assertCheckpointPendingToolCalls(checkpoint, checkpoint.toolCalls, checkpoint.currentToolIndex)
    return { checkpoint, tools, decision: record.decision }
  } catch (error) {
    if (!(error instanceof CheckpointToolScopeError)) throw error
    return null
  }
}

export interface RunResumeAssessment {
  mode: RunResumeMode
  forceRequired: boolean
  currentTool?: string
  currentToolCount?: number
  currentTools?: string[]
  journaledResultAvailable?: boolean
  recoveryProbeAvailable?: boolean
}

export function resumeToolPlanMemoryIndex(
  checkpoint: SessionRunCheckpoint | ApprovalRunCheckpoint,
  runtime: Pick<RuntimeServices, 'semanticIndex'>,
) {
  if (checkpoint.memoryPolicy?.read !== true || !Array.isArray(checkpoint.scopeTags)) return undefined
  const ordered = 'requestId' in checkpoint ? checkpoint.toolCalls : checkpoint.pendingToolExecution?.toolCalls
  if (!ordered?.length) return undefined
  const callIds = new Set(ordered.map(call => call.id))
  const hasProof = checkpoint.messages.some(message => message.role === 'assistant'
    && message.metadata?.[PENDING_MEMORY_EVIDENCE_KEY] && message.toolCalls?.some(call => callIds.has(call.id)))
  return hasProof ? runtime.semanticIndex : undefined
}

export async function refreshResumeFileMemory(
  checkpoint: SessionRunCheckpoint | ApprovalRunCheckpoint,
  runtime: Pick<RuntimeServices, 'fileMemory' | 'fileMemoryRegistry'>,
): Promise<LiveFileMemoryPrompt | undefined> {
  const { systemPrompt, scopeTags, memoryPolicy } = checkpoint
  const runtimeContext = checkpoint.messages?.find(message =>
    message.role === 'system' && message.metadata?.runtimeContext === true,
  )
  const sourcePrompt = systemPrompt ?? (typeof runtimeContext?.content === 'string' ? runtimeContext.content : undefined)
  let fileMemory: ReturnType<typeof resolveScopedFileMemoryReadView>
  const project = await checkpointFileMemoryProjection(sourcePrompt, () => {
    if (memoryPolicy?.read !== true || memoryPolicy.automaticRead === false) return undefined
    if (!Array.isArray(scopeTags) || scopeTags.some((tag) => typeof tag !== 'string')) return undefined
    if (scopeTags.length > 0 && !runtime.fileMemoryRegistry) return undefined
    fileMemory = resolveScopedFileMemoryReadView(runtime.fileMemory, runtime.fileMemoryRegistry, scopeTags)
    return fileMemory
  })
  const updateMessages = (messages: Message[] | undefined): void => {
    for (const message of messages ?? []) {
      if (message.role === 'system' && typeof message.content === 'string'
        && (message.metadata?.runtimeContext === true || (systemPrompt && message.content.startsWith(systemPrompt)))) {
        message.content = project(message.content)
      }
    }
  }
  if (systemPrompt !== undefined) checkpoint.systemPrompt = project(systemPrompt)
  updateMessages(checkpoint.messages)
  for (let state: typeof checkpoint.graphState | undefined = checkpoint.graphState; state; state = state.subgraphState?.state) updateMessages(state.messages)
  return sourcePrompt && fileMemory ? createLiveFileMemoryPrompt(project(sourcePrompt), fileMemory) : undefined
}

export function reconcileCheckpointSteering(checkpoint: ApprovalRunCheckpoint | SessionRunCheckpoint, events: readonly SessionEvent[]): void {
  let superseded = false
  if (checkpoint.graphState) {
    for (let state: typeof checkpoint.graphState | undefined = checkpoint.graphState; state; state = state.subgraphState?.state) {
      reconcileRecoveredSteeringNotes(state, events, checkpoint.userMessageId)
      superseded ||= hasPendingUserInstruction(state.steeringNotes)
    }
  } else {
    const messages = checkpoint.messages ?? []
    const state = { steeringNotes: recoveredReactSteering(messages) }
    if (reconcileRecoveredSteeringNotes(state, events, checkpoint.userMessageId)) {
      checkpoint.messages = withSteeringCheckpoint(messages, state.steeringNotes)
    }
    superseded = hasPendingUserInstruction(state.steeringNotes)
  }
  if (superseded && 'pendingToolExecution' in checkpoint && checkpoint.pendingToolExecution) {
    checkpoint.pendingToolExecution.supersededBySteering = true
  }
}

function getPendingReplayToolCalls(
  checkpoint: SessionRunCheckpoint,
): ToolCall[] {
  if (checkpoint.stage !== 'acting' || !checkpoint.pendingToolExecution) {
    return []
  }

  const { startIndex, toolCalls } = checkpoint.pendingToolExecution
  return toolCalls.slice(startIndex, startIndex + pendingToolReplayCount(checkpoint.pendingToolExecution))
}

function buildReplayTarget(
  toolCalls: readonly ToolCall[],
): Pick<RunResumeAssessment, 'currentTool' | 'currentToolCount' | 'currentTools'> {
  if (toolCalls.length === 0) {
    return {}
  }

  return {
    currentTool: toolCalls[0]?.name,
    currentToolCount: toolCalls.length,
    currentTools: toolCalls.map((toolCall) => toolCall.name),
  }
}

export function describeRunResumeTarget(
  assessment: Pick<RunResumeAssessment, 'currentTool' | 'currentToolCount' | 'currentTools'>,
): string {
  const currentTools = assessment.currentTools ?? []
  const currentToolCount =
    assessment.currentToolCount
    ?? (currentTools.length > 0 ? currentTools.length : (assessment.currentTool ? 1 : 0))

  if (currentToolCount <= 1) {
    return assessment.currentTool ?? 'the active tool'
  }

  const counts = new Map<string, number>()
  for (const toolName of currentTools) {
    counts.set(toolName, (counts.get(toolName) ?? 0) + 1)
  }

  const summary =
    counts.size > 0
      ? ` (${Array.from(counts.entries())
          .slice(0, 2)
          .map(([toolName, count]) => count > 1 ? `${toolName} x${count}` : toolName)
          .join(', ')}${counts.size > 2 ? `, +${counts.size - 2} more` : ''})`
      : ''

  return `${currentToolCount} tool calls${summary}`
}

async function readPendingExecution(
  checkpoint: SessionRunCheckpoint,
  tools: ToolRegistry,
  toolExecutions?: ToolExecutionStore,
): Promise<ToolExecutionRecord | null> {
  const currentTool = getPendingReplayToolCalls(checkpoint)[0]
  const executionId = checkpoint.pendingToolExecution?.currentExecutionId
  if (!currentTool || !executionId || !toolExecutions) return null

  const execution = await toolExecutions.get(checkpoint.sessionId)
  return matchesToolExecution(execution, checkpoint.sessionId, executionId, currentTool)
    && supportsToolExecutionEvidence(execution, !!tools.get(currentTool.name)?.recoverInterruptedExecution) ? execution : null
}

async function readParallelCompletions(
  checkpoint: SessionRunCheckpoint,
  tools: ToolRegistry,
  toolExecutions?: ToolExecutionStore,
): Promise<Map<string, ToolExecutionRecord>> {
  const ids = checkpoint.pendingToolExecution?.parallelExecutionIds
  const completed = new Map<string, ToolExecutionRecord>()
  if (!toolExecutions || !ids) return completed
  await Promise.all(getPendingReplayToolCalls(checkpoint).map(async call => {
    if (!Object.hasOwn(ids, call.id)) return
    const id = ids[call.id]!
    const record = await toolExecutions.get(checkpoint.sessionId, id)
    if (matchesCompletedParallelToolExecution(record, checkpoint.sessionId, id, call)
      && supportsToolExecutionEvidence(record, !!tools.get(call.name)?.recoverInterruptedExecution)) {
      completed.set(id, record)
    }
  }))
  return completed
}

export async function prepareRunResume(
  checkpoint: SessionRunCheckpoint,
  tools: ToolRegistry,
  toolExecutions: ToolExecutionStore,
  policy: PolicyEngine,
  autonomy: AutonomyLevel,
  force: boolean,
): Promise<{
  assessment: RunResumeAssessment
  execution: ToolExecutionRecord | null
  parallelCompletions: Map<string, ToolExecutionRecord>
}> {
  const [previousExecution, parallelCompletions] = await Promise.all([
    readPendingExecution(checkpoint, tools, toolExecutions),
    readParallelCompletions(checkpoint, tools, toolExecutions),
  ])
  let execution = previousExecution
  if (!force && !checkpoint.pendingToolExecution?.userActionRequired
    && !checkpoint.pendingToolExecution?.supersededBySteering && execution?.status === 'running') {
    const tool = tools.get(execution.tool)
    if (tool?.recoverInterruptedExecution && policy.check({
      tool: execution.tool,
      input: execution.input,
      cwd: checkpoint.cwd,
      workspaceRoot: checkpoint.workspaceRoot,
      registrationSource: tools.registrationSource(execution.tool),
      security: tools.securityDescriptor(execution.tool),
    }, autonomy).allowed) {
      const result = await tool.recoverInterruptedExecution(execution.input, {
        executionId: execution.executionId,
        startedAt: execution.startedAt,
        sessionId: checkpoint.sessionId,
        cwd: checkpoint.cwd,
        workspaceRoot: checkpoint.workspaceRoot,
        scopeTags: checkpoint.scopeTags,
      })
      if (result) {
        execution = {
          ...execution,
          completedAt: new Date().toISOString(),
          status: 'completed',
          result: {
            output: result.output,
            status: result.status,
            durationMs: result.durationMs,
            code: result.code,
            recovery: 'probe',
            executionPosture: result.executionPosture,
            metadata: result.metadata,
          },
          [LIVE_RECOVERY_ATTACHMENTS]: { contentParts: result.contentParts, images: result.images },
        }
        await toolExecutions.save(execution)
      }
    }
  }
  return { assessment: assessResumeWithExecution(checkpoint, tools, execution, parallelCompletions), execution, parallelCompletions }
}

export async function assessRunResume(
  checkpoint: SessionRunCheckpoint,
  tools: ToolRegistry,
  toolExecutions?: ToolExecutionStore,
): Promise<RunResumeAssessment> {
  const [execution, parallelCompletions] = await Promise.all([
    readPendingExecution(checkpoint, tools, toolExecutions),
    readParallelCompletions(checkpoint, tools, toolExecutions),
  ])
  return assessResumeWithExecution(checkpoint, tools, execution, parallelCompletions)
}

function assessResumeWithExecution(
  checkpoint: SessionRunCheckpoint,
  tools: ToolRegistry,
  execution: ToolExecutionRecord | null,
  parallelCompletions: ReadonlyMap<string, ToolExecutionRecord>,
): RunResumeAssessment {
  const pending = checkpoint.pendingToolExecution
  if (pending?.awaitingApprovalRequestId && !pending.supersededBySteering) {
    return { mode: 'exact', forceRequired: false, ...buildReplayTarget(pending.toolCalls.slice(pending.startIndex, pending.startIndex + 1)) }
  }
  const currentToolCalls = getPendingReplayToolCalls(checkpoint)
  if (currentToolCalls.length === 0 || checkpoint.pendingToolExecution?.userActionRequired
    || checkpoint.pendingToolExecution?.supersededBySteering) {
    return { mode: 'exact', forceRequired: false }
  }
  const hasReceipt = execution?.status === 'completed' && !!execution.result
  const settledIds = new Set(Array.from(parallelCompletions.values(), record => record.toolCallId))
  const unresolved = currentToolCalls.filter((call, index) => !(index === 0 && hasReceipt) && !settledIds.has(call.id))
  if (unresolved.length === 0) {
    return { mode: 'exact', forceRequired: false, ...buildReplayTarget(currentToolCalls), journaledResultAvailable: true }
  }
  const replayTarget = buildReplayTarget(unresolved)

  if (execution?.status === 'running' && tools.get(execution.tool)?.recoverInterruptedExecution) {
    return { mode: 'replay-risky', forceRequired: true, ...replayTarget, recoveryProbeAvailable: unresolved.length === 1 }
  }

  const mode = unresolved.every((call) => resolveToolResumeSafety(tools.get(call.name), call.arguments) === 'replay-safe')
    ? 'replay-safe'
    : 'replay-risky'
  return { mode, forceRequired: mode === 'replay-risky', ...replayTarget }
}
