import { waitForSteeringCancellation } from '../user-steering.js'
import { resolveRunWallClock } from '../progress-signal.js'
import type { AgentEvent, Message } from '@sepilotd/core'
import { liveTodoSnapshots } from '../live-todos.js'
import { isAbortError, throwIfAborted } from '../../abort.js'
import {
  logAgentDebugTrace,
  logAgentRunTrace,
} from '../../observability/agent-trace.js'
import { toProviderApiError } from '../../providers/circuit-breaker.js'
import { buildLlmRequestEvent } from '../../observability/llm-request-event.js'
import { IrreducibleContextOverflowError } from '../context-manager.js'
import { sanitizeFinalAnswerPresentation } from '../final-answer-presentation.js'
import type { RunResumeStage } from '../../server/runtime/runs.js'
import { ToolJournalPersistenceError } from '../../server/runtime/tool-executions.js'
import { cloneGraphState, createGraphRunCheckpoint } from './checkpoints.js'
import {
  reconcileWorkspaceVerification,
  terminalVerificationIncompleteOutput,
  terminalWorkspaceCompletionBlocker,
} from './evidence-ledger.js'
import { buildStateBoard, type AgentSteeringNote } from './state-board.js'
import {
  captureContinuationProgress,
  hasContinuationProgress,

} from './continuation-progress.js'
import type {
  AgentState,
  AgentSeedContract,
  GraphEdgeDefinition,
  GraphEdgeTarget,
  GraphExecutionContext,
  GraphNodeDefinition,
  GraphNodeMeta,
  GraphRuntimeState,
  NodeFn,
  RouterFn,
  StreamingNodeFn,
} from './types.js'
import {
  buildBudgetExhaustedMessage,
  buildContinuationPrompt,
  resolveMaxContinuationCycles,
} from '../task-contract.js'
import {
  isIncompleteOutput,
  incompleteOutputReason,
  stopReasonApprovalDenied,
  stopReasonBudget,
  stopReasonCompleted,
  stopReasonCompletionGate,
  stopReasonNoProgress,
  stopReasonObservationBudget,
  stopReasonProviderError,
  stopReasonStuckRepeat,
  stopReasonUserAbort,
  stopReasonWallClock,
} from '../stop-reason.js'
import type { RunStopReason } from '@sepilotd/core'

type GraphMemoryResponseCheck = () => boolean | Promise<boolean>
const graphMemoryResponseChecks = new WeakMap<Partial<AgentState>, GraphMemoryResponseCheck>()
const GRAPH_MEMORY_RESPONSE_MESSAGE = 'graphMemoryResponseCandidate'

export const GRAPH_MEMORY_CHANGED = 'Personal memory changed or could not be verified before accepting the response.'

export function graphMemoryResponseCheck(state: Partial<AgentState>): GraphMemoryResponseCheck | undefined {
  if (!state.memoryResponsePending) return undefined
  return graphMemoryResponseChecks.get(state) ?? (() => false)
}

export function stageGraphMemoryResponse(state: AgentState, check: GraphMemoryResponseCheck | undefined): void {
  if (!check) return
  state.memoryResponsePending = true
  graphMemoryResponseChecks.set(state, check)
}

export function appendGraphMemoryResponseMessage(state: AgentState, message: Message): void {
  if (state.memoryResponsePending) message.metadata = { ...message.metadata, [GRAPH_MEMORY_RESPONSE_MESSAGE]: true }
  state.messages.push(message)
}

export function clearGraphMemoryResponse(state: Partial<AgentState>): void {
  if (!state.memoryResponsePending) return
  delete state.memoryResponsePending
  delete state.memoryResponseHandoff
  graphMemoryResponseChecks.delete(state)
  for (const message of state.messages ?? []) {
    if (message.metadata?.[GRAPH_MEMORY_RESPONSE_MESSAGE]) delete message.metadata[GRAPH_MEMORY_RESPONSE_MESSAGE]
  }
}

export function discardGraphMemoryResponse(state: Partial<AgentState>): void {
  if (state.memoryResponsePending && state.messages) {
    const pendingIds = new Set(state.toolCalls?.map(call => call.id))
    const resultIds = new Set(state.messages.flatMap(message => message.toolCallId ? [message.toolCallId] : []))
    state.messages = state.messages.flatMap(message => {
      if (!message.metadata?.[GRAPH_MEMORY_RESPONSE_MESSAGE]
        && !message.toolCalls?.some(call => pendingIds.has(call.id))) return [message]
      const executed = message.toolCalls?.filter(call => resultIds.has(call.id))
      return executed?.length ? [{ role: 'assistant', content: '', toolCalls: executed }] : []
    })
  }
  clearGraphMemoryResponse(state)
  state.completionGateRejectedDraft = undefined
  state.toolCalls = []
  state.output = ''
  state.pendingActionProgress = undefined
  state.pendingLengthContinuationText = undefined
  state.pendingLengthContinuationIsToolCall = undefined
  state.pendingTruncatedToolCalls = undefined
  state.lengthContinuationPrefix = undefined
}

export function finishGraphMemoryResponseIncomplete(state: Partial<AgentState>): void {
  discardGraphMemoryResponse(state)
  state.memoryResponseHandoff = 'invalidated'
  state.shouldStop = true
  state.output = `INCOMPLETE: ${GRAPH_MEMORY_CHANGED} Retry the request with current memory.`
  state.stopReason = {
    ...stopReasonCompletionGate({ source: 'answer_verification', unmet: [GRAPH_MEMORY_CHANGED] }),
    resumable: false,
    nextActions: ['retry'],
  }
}

async function validatePendingGraphMemoryHandoff(state: Partial<AgentState>): Promise<boolean> {
  const check = graphMemoryResponseCheck(state)
  if (check && await check()) return true
  finishGraphMemoryResponseIncomplete(state)
  return false
}

export interface StateGraphRunOptions {
  maxNodeExecutions?: number
  deferMemoryResponsePublication?: boolean
}

export interface GraphChildErrorInfo {
  code: string
  message: string
}

export class GraphChildHaltError extends Error {
  constructor(readonly childError: GraphChildErrorInfo) {
    super(childError.message)
    this.name = 'GraphChildHaltError'
  }
}

export class GraphRoutingError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'GraphRoutingError'
  }
}

const MAX_STATE_BOARD_EVENT_ITEMS = 20
const MAX_STATE_BOARD_EVENT_TEXT_CHARS = 120

function truncateBoardEventText(text: string): string {
  const normalized = text.trim().replace(/\s+/g, ' ')
  return normalized.length > MAX_STATE_BOARD_EVENT_TEXT_CHARS
    ? `${normalized.slice(0, MAX_STATE_BOARD_EVENT_TEXT_CHARS - 1)}…`
    : normalized
}

function isStreamingNodeExecution<
  State extends GraphRuntimeState,
  Context,
>(
  execution: ReturnType<NodeFn<State, Context>>,
): execution is ReturnType<StreamingNodeFn<State, Context>> {
  return typeof execution === 'object'
    && execution !== null
    && Symbol.asyncIterator in execution
}

function lifecycleStateToRunStage(
  lifecycleState: import('@sepilotd/core').AgentState,
): RunResumeStage {
  if (lifecycleState === 'acting') {
    return 'acting'
  }
  if (lifecycleState === 'observing') {
    return 'observing'
  }
  return 'thinking'
}

function runContractKey(contract: AgentSeedContract | undefined): string | undefined {
  return contract ? JSON.stringify(contract) : undefined
}

function buildNodeTraceEvent(
  node: string,
  startedAt: number,
  nextEdge?: GraphEdgeTarget | null,
): Extract<AgentEvent, { type: 'node_trace' }> {
  return {
    type: 'node_trace',
    node,
    durationMs: Math.max(0, Date.now() - startedAt),
    ...(nextEdge ? { nextEdge } : {}),
  }
}

async function* observeAuxiliaryLlmRequests<T>(
  promise: Promise<T>,
  context: unknown,
): AsyncGenerator<AgentEvent, T> {
  if (!isGraphExecutionContext(context)) {
    return await promise
  }

  const budgets = [context.auxiliaryLlmBudget, context.controlLlmBudget]
    .filter((budget, index, all): budget is NonNullable<typeof budget> => (
      Boolean(budget) && all.indexOf(budget) === index
    ))
  if (budgets.length === 0) {
    return await promise
  }
  context.emittedLlmRequestObjects ??= new WeakSet()
  let settled = false
  let value: T | undefined
  let failure: unknown
  const completion = promise.then(
    (result) => {
      value = result
      settled = true
    },
    (error) => {
      failure = error
      settled = true
    },
  )

  while (!settled) {
    for (const budget of budgets) {
      for (const active of budget.snapshotActiveRequests()) {
        if (context.emittedLlmRequestObjects.has(active.request)) continue
        context.emittedLlmRequestObjects.add(active.request)
        yield buildLlmRequestEvent({
          sessionId: context.agentContext.sessionId,
          iteration: context.activeGraphIteration,
          source: `aux:${active.label}`,
          request: active.request,
          providerId: active.providerId,
          startedAt: active.startedAt,
          timeoutMs: active.timeoutMs,
          auxiliary: true,
        })
      }
    }
    if (settled) break
    await new Promise<void>((resolve) => {
      let unsubscribes: Array<() => void> = []
      const finish = () => {
        for (const unsubscribe of unsubscribes) unsubscribe()
        unsubscribes = []
        resolve()
      }
      unsubscribes = budgets.map((budget) => budget.subscribe(finish))
      void completion.then(finish, finish)
    })
  }

  await completion
  if (failure !== undefined) throw failure
  return value as T
}

function resolveNodeModelOverride(
  context: GraphExecutionContext,
  nodeId: string,
): string | undefined {
  const model = context.graphNodeModelOverrides?.[context.graphId]?.[nodeId]?.model?.trim()
  if (!model) {
    return undefined
  }
  const providerModels = context.provider?.models ?? []
  return providerModels.some((candidate) => candidate.id === model)
    ? model
    : undefined
}

export class StateGraph<
  State extends GraphRuntimeState,
  Context,
> {
  private nodes = new Map<string, GraphNodeDefinition<State, Context>>()
  private edges = new Map<string, GraphEdgeDefinition<State, Context>>()
  private startNode = 'start'

  addNode(
    name: string,
    fn: NodeFn<State, Context>,
    meta?: GraphNodeMeta,
  ): this
  addNode(
    name: string,
    definition: GraphNodeDefinition<State, Context>,
  ): this
  addNode(
    name: string,
    fnOrDefinition: NodeFn<State, Context> | GraphNodeDefinition<State, Context>,
    meta?: GraphNodeMeta,
  ): this {
    const definition =
      typeof fnOrDefinition === 'function'
        ? { run: fnOrDefinition, meta }
        : fnOrDefinition
    this.nodes.set(name, definition)
    return this
  }

  addEdge(from: string, to: GraphEdgeTarget): this {
    this.edges.set(from, { type: 'direct', to })
    return this
  }

  addConditionalEdge(
    from: string,
    router: RouterFn<State, Context>,
    targets: readonly GraphEdgeTarget[] = [],
  ): this {
    this.edges.set(from, {
      type: 'conditional',
      router,
      targets: [...targets],
    })
    return this
  }

  setStart(name: string): this {
    this.startNode = name
    return this
  }

  getNodes(): Map<string, GraphNodeDefinition<State, Context>> {
    return this.nodes
  }

  getEdges(): Map<string, GraphEdgeDefinition<State, Context>> {
    return this.edges
  }

  getStartNode(): string {
    return this.startNode
  }

  protected resolveNodeMeta(
    definition: GraphNodeDefinition<State, Context>,
  ): Required<GraphNodeMeta> {
    const lifecycleState = definition.meta?.lifecycleState ?? 'thinking'
    return {
      lifecycleState,
      resumeStage:
        definition.meta?.resumeStage
        ?? lifecycleStateToRunStage(lifecycleState),
      pendingToolExecutionNode:
        definition.meta?.pendingToolExecutionNode ?? false,
    }
  }

  findNodeByMeta(
    predicate: (
      meta: Required<GraphNodeMeta>,
      name: string,
      definition: GraphNodeDefinition<State, Context>,
    ) => boolean,
  ): string | null {
    for (const [name, definition] of this.nodes.entries()) {
      if (predicate(this.resolveNodeMeta(definition), name, definition)) {
        return name
      }
    }
    return null
  }

  private resolveNextNode(
    currentNode: string,
    state: State,
    context?: Context,
  ): GraphEdgeTarget | null {
    const edge = this.edges.get(currentNode)
    if (!edge) {
      return null
    }

    if (edge.type === 'direct') {
      return edge.to
    }

    const next = edge.router(state, context)
    if (edge.targets.length > 0) {
      if (next === undefined || next === null) {
        throw new GraphRoutingError(
          `conditional edge from '${currentNode}' returned no target`,
        )
      }
      if (next !== '__end__' && !edge.targets.includes(next)) {
        throw new GraphRoutingError(
          `conditional edge from '${currentNode}' returned undeclared target '${String(next)}'`,
        )
      }
    }
    return next
  }

  async *run(
    state: State,
    context?: Context,
    options?: StateGraphRunOptions,
  ): AsyncIterable<AgentEvent> {
    let current = state.currentStep && this.nodes.has(state.currentStep)
      ? state.currentStep
      : this.startNode
    let nodeExecutions = 0
    const maxNodeExecutions = options?.maxNodeExecutions ?? state.maxIterations * 10
    const noProgressLimit = Math.max(6, state.maxIterations * 2)
    const signatureCounts = new Map<string, number>()
    const maxContinuationCycles = isGraphExecutionContext(context)
      ? resolveMaxContinuationCycles(context.maxContinuationCycles)
      : resolveMaxContinuationCycles()
    let continuationCycle = 0
    let terminalHandoffCommitted = false
    let terminalStatus: 'success' | 'error' | 'aborted' | 'incomplete' = 'success'
    let terminalError: string | undefined
    let lastRunContractKey: string | undefined
    let lastStateBoardFingerprint: string | undefined
    const emittedMessageContents = new Set<string>()
    const publishedToolResultIds = new Set<string>()
    const initialToolState = state as Partial<AgentState>
    for (const summaries of [initialToolState.toolResults, initialToolState.recentToolResults]) {
      if (Array.isArray(summaries)) {
        for (const result of summaries) publishedToolResultIds.add(result.toolCallId)
      }
    }
    const publishTerminalOutput = async function* (agentState: Partial<AgentState>): AsyncGenerator<AgentEvent> {
      const memoryCheck = graphMemoryResponseCheck(agentState)
      const deferred = agentState.workspaceFinalOutputPending
      delete agentState.workspaceFinalOutputPending
      if (deferred) {
        await reconcileWorkspaceVerification(agentState.evidenceLedger)
        if (contextAbortSignal(context)?.aborted) return
        const blocker = terminalWorkspaceCompletionBlocker(agentState.evidenceLedger)
        if (blocker && (!agentState.stopReason || agentState.stopReason.kind === 'completed')) {
          terminalStatus = 'incomplete'
          const incomplete = terminalVerificationIncompleteOutput(blocker, agentState.evidenceLedger)
          const last = agentState.messages?.at(-1)
          if (last?.role === 'assistant') last.content = incomplete
          agentState.output = isGraphExecutionContext(context) && !context.agentSubgraphNodeId
            ? sanitizeFinalAnswerPresentation(incomplete).content
            : incomplete
          agentState.stopReason = {
            ...stopReasonCompletionGate({ source: 'answer_verification', unmet: [blocker] }),
            resumable: false,
            nextActions: ['retry'],
          }
          agentState.completionDiagnostics = {
            ...agentState.completionDiagnostics,
            gate: { decision: 'block', unmet: [blocker] },
          }
        }
      }
      if (memoryCheck && !await memoryCheck()) {
        finishGraphMemoryResponseIncomplete(agentState)
        terminalStatus = 'incomplete'
      } else if (!options?.deferMemoryResponsePublication) {
        clearGraphMemoryResponse(agentState)
      }
      if (contextAbortSignal(context)?.aborted) return
      if (options?.deferMemoryResponsePublication && (memoryCheck || agentState.memoryResponseHandoff === 'invalidated')) return
      const output = agentState.output
      if (typeof output !== 'string' || !output || emittedMessageContents.has(output)) return
      emittedMessageContents.add(output)
      if ((deferred || memoryCheck) && isGraphExecutionContext(context) && context.textDeltaMode === 'live'
        && !context.agentSubgraphNodeId && !context.suppressSpeculativeFinalDeltas) {
        yield { type: 'text_delta', text: output }
      }
      yield { type: 'message', content: output }
    }
    const wallStartedAt = Date.now()
    const wallClock = resolveRunWallClock(wallStartedAt, isGraphExecutionContext(context) ? context.agentContext.deadlineAt : undefined)
    const wallDeadlineMs = wallClock.budgetMs
    if (isGraphExecutionContext(context) && wallDeadlineMs !== undefined) context.agentContext = { ...context.agentContext, deadlineAt: wallStartedAt + wallDeadlineMs }
    if (maxContinuationCycles > 0) {
      const agentState = state as Partial<AgentState>
      agentState.continuationProgressSnapshot = captureContinuationProgress(
        agentState as AgentState,
      )
    }
    const continuationProgressed = (): boolean => {
      const agentState = state as Partial<AgentState>
      const current = captureContinuationProgress(agentState as AgentState)
      const progressed = hasContinuationProgress(
        agentState.continuationProgressSnapshot,
        current,
      )
      agentState.continuationProgressSnapshot = current
      return progressed
    }
    const stopWithoutContinuationProgress = (
      layerBudget: number,
    ): string => {
      const agentState = state as Partial<AgentState>
      state.shouldStop = true
      terminalStatus = 'incomplete'
      agentState.budgetExhausted = true
      agentState.stopReason = stopReasonNoProgress({
        layer: 'continuation',
        budget: maxContinuationCycles,
        used: continuationCycle,
        contract: agentState.seedContract,
      })
      const output = buildBudgetExhaustedMessage({
        mode: isGraphExecutionContext(context) ? context.graphId : 'graph',
        layer: 'continuation',
        iterationBudget: layerBudget,
        detail: `cycle ${continuationCycle + 1}/${maxContinuationCycles + 1}, ${layerBudget} steps, no new verified evidence, tool execution or artifact change`,
        contract: agentState.seedContract,
      })
      agentState.output = output
      return output
    }

    if (context && isGraphExecutionContext(context)) {
      await logAgentDebugTrace({
        event: 'graph.run.start',
        source: 'graph',
        sessionId: context.agentContext.sessionId,
        runId: context.agentContext.sessionId,
        mode: context.graphId,
        graphId: context.graphId,
        iteration: state.iteration,
        data: {
          startNode: current,
          maxNodeExecutions,
          maxContinuationCycles,
          state: graphDebugState(state),
        },
      })
    }

    try {
    while (current && current !== '__end__') {
      const handoff = state as Partial<AgentState>
      const signal = contextAbortSignal(context)
      const steeringSettlement = waitForSteeringCancellation(handoff.steeringNotes, signal)
      if (steeringSettlement) await steeringSettlement
      if (signal?.aborted) {
        terminalStatus = 'aborted'
        yield { type: 'done', usage: state.totalUsage, stopReason: stopReasonUserAbort() }
        return
      }
      if (handoff.memoryResponseHandoff === 'invalidated'
        || (handoff.memoryResponseHandoff === 'pending' && !await validatePendingGraphMemoryHandoff(handoff))) {
        terminalStatus = 'incomplete'
        yield* publishTerminalOutput(handoff)
        break
      }
      if (wallDeadlineMs != null && Date.now() - wallStartedAt >= wallDeadlineMs) {
        terminalStatus = 'incomplete'
        state.shouldStop = true
        const agentState = state as Partial<AgentState>
        agentState.budgetExhausted = true
        agentState.stopReason = stopReasonWallClock(wallDeadlineMs)
        agentState.output = (!agentState.workspaceFinalOutputPending && !graphMemoryResponseCheck(agentState) && agentState.output)
          || buildBudgetExhaustedMessage({
            mode: isGraphExecutionContext(context) ? context.graphId : 'graph',
            layer: 'wall_clock',
            iterationBudget: wallDeadlineMs,
            contract: agentState.seedContract,
          })
        delete agentState.workspaceFinalOutputPending
        yield* publishTerminalOutput(agentState)
        break
      }
      if (state.shouldStop) {
        const definition = this.nodes.get(current)
        const meta = definition ? this.resolveNodeMeta(definition) : null
        if (!meta || meta.lifecycleState !== 'done') {
          yield* publishTerminalOutput(state as Partial<AgentState>)
          break
        }
      }

      nodeExecutions++
      if (nodeExecutions > maxNodeExecutions) {
        if (continuationCycle < maxContinuationCycles && !continuationProgressed()) {
          const output = stopWithoutContinuationProgress(maxNodeExecutions)
          emittedMessageContents.add(output)
          yield { type: 'message', content: output }
          break
        }
        if (continuationCycle < maxContinuationCycles) {
          continuationCycle++
          const agentState = state as Partial<AgentState>
          const prompt = buildContinuationPrompt({
            mode: isGraphExecutionContext(context) ? context.graphId : 'graph',
            cycle: continuationCycle,
            maxCycles: maxContinuationCycles,
            contract: agentState.seedContract,
          })
          agentState.messages = [
            ...(agentState.messages ?? []),
            { role: 'system', content: prompt },
          ]
          agentState.budgetExhausted = false
          agentState.internalGraphContinuation = true
          agentState.output = ''
          state.shouldStop = false
          state.iteration = 0
          state.currentStep = ''
          nodeExecutions = 0
          current = this.startNode
          yield {
            type: 'thinking',
            content: `[continuation] Node execution budget reached; continuing automatically (${continuationCycle}/${maxContinuationCycles}).`,
          }
          if (context && isGraphExecutionContext(context)) {
            await context.saveRunCheckpoint?.(
              createGraphRunCheckpoint(state as unknown as AgentState, context, 'observing'),
            )
          }
          continue
        }
        state.shouldStop = true
        terminalStatus = 'incomplete'
        const agentState = state as Partial<AgentState>
        agentState.budgetExhausted = true
        agentState.stopReason = stopReasonBudget(
          'node',
          maxNodeExecutions,
          nodeExecutions,
          agentState.seedContract,
        )
        const output = buildBudgetExhaustedMessage({
          mode: isGraphExecutionContext(context) ? context.graphId : 'graph',
          layer: 'node',
          iterationBudget: maxNodeExecutions,
          contract: agentState.seedContract,
        })
        agentState.output = output
        emittedMessageContents.add(output)
        yield {
          type: 'message',
          content: output,
        }
        break
      }

      if (isGraphExecutionContext(context)) {
        context.remainingNodeBudget = Math.max(0, maxNodeExecutions - nodeExecutions + 1)
      }

      const definition = this.nodes.get(current)
      if (!definition) {
        terminalStatus = 'error'
        terminalError = `Unknown node: ${current}`
        yield {
          type: 'error',
          error: {
            code: 'INTERNAL_ERROR',
            message: terminalError,
          },
        }
        if (context && isGraphExecutionContext(context)) {
          await logAgentRunTrace({
            source: 'graph',
            status: terminalStatus,
            mode: context.graphId,
            graphId: context.graphId,
            sessionId: context.agentContext.sessionId,
            provider: context.agentContext.provider,
            model: context.agentContext.model,
            usage: state.totalUsage,
            error: terminalError,
            meta: { currentStep: current, iteration: state.iteration },
          })
        }
        return
      }

      const nodeName = current
      const meta = this.resolveNodeMeta(definition)
      yield { type: 'state_change', state: meta.lifecycleState }

      let restoreGraphContext: (() => void) | null = null
      if (context && isGraphExecutionContext(context)) {
        const previousNodeId = context.activeGraphNodeId
        const previousGraphIteration = context.activeGraphIteration
        const previousAgentContext = context.agentContext
        const overrideModel = resolveNodeModelOverride(context, nodeName)
        context.activeGraphNodeId = nodeName
        context.activeGraphIteration = state.iteration
        if (overrideModel) {
          context.agentContext = {
            ...context.agentContext,
            model: overrideModel,
          }
        }
        restoreGraphContext = () => {
          context.activeGraphNodeId = previousNodeId
          context.activeGraphIteration = previousGraphIteration
          context.agentContext = previousAgentContext
        }
      }

      state.currentStep = nodeName
      updateActiveRun(context, state, nodeName)
      if (context && isGraphExecutionContext(context)) {
        const agentState = state as unknown as AgentState
        const pendingToolExecution = context.pendingToolExecution ?? (
          meta.pendingToolExecutionNode
          && Array.isArray(agentState.toolCalls)
          && agentState.toolCalls.length > 0
            ? {
                toolCalls: agentState.toolCalls,
                startIndex: 0,
                batchSize: 0,
              }
            : undefined
        )
        if (context.pendingToolExecution?.initialApprovalDecision === undefined) {
          await context.saveRunCheckpoint?.(
            createGraphRunCheckpoint(
              agentState,
              context,
              context.pendingToolExecution ? 'acting' : meta.resumeStage,
              pendingToolExecution,
            ),
          )
        }
        const stateBoard = buildStateBoard(agentState, context)
        const stateBoardFingerprint = JSON.stringify(stateBoard)
        if (stateBoardFingerprint !== lastStateBoardFingerprint) {
          lastStateBoardFingerprint = stateBoardFingerprint
          await context.journalStateBoard?.(stateBoard)
          yield {
            type: 'state_board',
            criteriaTotal: stateBoard.completionCriteria.length,
            planTotal: stateBoard.plan.length,
            planDone: stateBoard.plan.filter((step) => step.status === 'done').length,
            todosTotal: stateBoard.todos.length,
            todosDone: stateBoard.todos.filter((todo) => todo.status === 'completed').length,
            currentNode: nodeName,
            nodeState: meta.lifecycleState,
            iteration: agentState.iteration,
            todos: stateBoard.todos.length > 0
              ? liveTodoSnapshots(stateBoard.todos)
              : undefined,
            plan: stateBoard.plan.length > 0
              ? stateBoard.plan.slice(0, MAX_STATE_BOARD_EVENT_ITEMS).map((step) => ({
                  title: truncateBoardEventText(step.title),
                  status: step.status,
                  depth: step.depth,
                }))
              : undefined,
          }
        }
      }

      const nodeStartedAt = Date.now()
      if (context && isGraphExecutionContext(context)) {
        await logAgentDebugTrace({
          event: 'graph.node.start',
          source: 'graph',
          sessionId: context.agentContext.sessionId,
          runId: context.agentContext.sessionId,
          mode: context.graphId,
          graphId: context.graphId,
          node: nodeName,
          iteration: state.iteration,
          data: {
            nodeExecution: nodeExecutions,
            lifecycleState: meta.lifecycleState,
            state: graphDebugState(state),
          },
        })
      }
      try {
        throwIfAborted(contextAbortSignal(context))
        if (handoff.memoryResponseHandoff === 'pending' && !await validatePendingGraphMemoryHandoff(handoff)) {
          terminalStatus = 'incomplete'
          yield* publishTerminalOutput(handoff)
          break
        }
        throwIfAborted(contextAbortSignal(context))
        const execution = definition.run(state, context)
        let emittedToolCalls = false
        if (isStreamingNodeExecution(execution)) {
          try {
            let observed = observeAuxiliaryLlmRequests(execution.next(), context)
            let observedResult = await observed.next()
            while (!observedResult.done) {
              yield observedResult.value
              observedResult = await observed.next()
            }
            let result = observedResult.value
            while (!result.done) {
              if (result.value.type === 'tool_call') emittedToolCalls = true
              if (result.value.type === 'tool_result') publishedToolResultIds.add(result.value.toolCallId)
              if (result.value.type === 'message') {
                emittedMessageContents.add(result.value.content)
              }
              yield result.value
              observed = observeAuxiliaryLlmRequests(execution.next(), context)
              observedResult = await observed.next()
              while (!observedResult.done) {
                yield observedResult.value
                observedResult = await observed.next()
              }
              result = observedResult.value
            }
            state = result.value
          } finally {
            await execution.return?.(undefined as never).catch(() => {})
          }
        } else {
          const observed = observeAuxiliaryLlmRequests(execution, context)
          let observedResult = await observed.next()
          while (!observedResult.done) {
            yield observedResult.value
            observedResult = await observed.next()
          }
          state = observedResult.value
        }
        updateActiveRun(context, state, nodeName)

        for (const event of takePendingAgentEvents(context)) {
          if (event.type === 'message') emittedMessageContents.add(event.content)
          if (event.type === 'tool_result') publishedToolResultIds.add(event.toolCallId)
          yield event
        }

        const agentState = state as Partial<AgentState>
        const nextRunContractKey = runContractKey(agentState.seedContract)
        if (
          agentState.seedContract
          && nextRunContractKey
          && nextRunContractKey !== lastRunContractKey
        ) {
          lastRunContractKey = nextRunContractKey
          yield {
            type: 'run_contract',
            contract: agentState.seedContract,
          }
        }
        if (
          !emittedToolCalls
          && meta.lifecycleState === 'acting'
          && Array.isArray(agentState.toolCalls)
          && agentState.toolCalls.length > 0
        ) {
          for (const toolCall of agentState.toolCalls) {
            yield { type: 'tool_call', toolCall }
          }
        }
        if (Array.isArray(agentState.toolResults)) {
          for (const result of agentState.toolResults) {
            if (publishedToolResultIds.has(result.toolCallId)) continue
            publishedToolResultIds.add(result.toolCallId)
            yield {
              type: 'tool_result',
              toolCallId: result.toolCallId,
              output: result.output,
              status: result.status,
            }
          }
        }
      } catch (error) {
        for (const event of takePendingAgentEvents(context)) {
          if (event.type === 'message') emittedMessageContents.add(event.content)
          yield event
        }
        yield buildNodeTraceEvent(nodeName, nodeStartedAt)
        if (error instanceof GraphChildHaltError) {
          terminalStatus = 'error'
          terminalError = error.childError.message
        } else if (
          (isGraphExecutionContext(context) && (context.signal?.aborted ?? false))
          || isAbortError(error)
        ) {
          terminalStatus = 'aborted'
          yield { type: 'done', usage: state.totalUsage, stopReason: stopReasonUserAbort() }
        } else {
          terminalStatus = 'error'
          const mappedError = error instanceof IrreducibleContextOverflowError
            ? { code: 'CONTEXT_LENGTH' as const, message: error.message }
            : error instanceof ToolJournalPersistenceError ? error.toApiError() : toProviderApiError(error)
          terminalError = mappedError.message
          yield {
            type: 'error',
            error: mappedError,
          }
        }
        if (context && isGraphExecutionContext(context)) {
          await logAgentRunTrace({
            source: 'graph',
            status: terminalStatus,
            mode: context.graphId,
            graphId: context.graphId,
            sessionId: context.agentContext.sessionId,
            provider: context.agentContext.provider,
            model: context.agentContext.model,
            usage: state.totalUsage,
            output: (state as Partial<AgentState>).output,
            error: terminalError,
            meta: { currentStep: current, iteration: state.iteration },
          })
          if (terminalStatus !== 'aborted' && !(error instanceof ToolJournalPersistenceError)) {
            await context.clearRunCheckpoint?.(context.agentContext.sessionId)
          }
        }
        return
      } finally {
        restoreGraphContext?.()
      }

      if (isGraphExecutionContext(context) && context.modeControl?.pending()) return
      if (state.modeControlContinue) {
        state.modeControlContinue = false
        continue
      }

      const signature = progressSignature(nodeName, state)
      const repeated = (signatureCounts.get(signature) ?? 0) + 1
      signatureCounts.set(signature, repeated)
      if (repeated > noProgressLimit) {
        terminalStatus = 'incomplete'
        state.shouldStop = true
        const agentState = state as Partial<AgentState>
        agentState.budgetExhausted = true
        agentState.stopReason = stopReasonNoProgress({
          layer: 'cycle',
          contract: agentState.seedContract,
        })
        agentState.output =
          (!agentState.workspaceFinalOutputPending && !graphMemoryResponseCheck(agentState) && agentState.output)
          || 'Run stopped: detected a no-progress cycle (the graph kept revisiting the same state without advancing). Partial progress is preserved in the session; resume from the checkpoint to continue.'
        if (context && isGraphExecutionContext(context)) {
          await logAgentDebugTrace({
            event: 'graph.guard',
            source: 'graph',
            sessionId: context.agentContext.sessionId,
            runId: context.agentContext.sessionId,
            mode: context.graphId,
            graphId: context.graphId,
            node: nodeName,
            iteration: state.iteration,
            status: 'blocked',
            data: {
              guard: 'no-progress-cycle',
              signature,
              repeated,
              limit: noProgressLimit,
              state: graphDebugState(state),
            },
          })
        }
        yield buildNodeTraceEvent(nodeName, nodeStartedAt)
        delete agentState.workspaceFinalOutputPending
        yield* publishTerminalOutput(agentState)
        break
      }

      let next: GraphEdgeTarget | null
      try {
        next = this.resolveNextNode(nodeName, state, context)
      } catch (routingError) {
        terminalStatus = 'error'
        terminalError =
          routingError instanceof Error ? routingError.message : String(routingError)
        yield buildNodeTraceEvent(nodeName, nodeStartedAt)
        yield {
          type: 'error',
          error: { code: 'INTERNAL_ERROR', message: terminalError },
        }
        if (context && isGraphExecutionContext(context)) {
          await logAgentRunTrace({
            source: 'graph',
            status: terminalStatus,
            mode: context.graphId,
            graphId: context.graphId,
            sessionId: context.agentContext.sessionId,
            provider: context.agentContext.provider,
            model: context.agentContext.model,
            usage: state.totalUsage,
            error: terminalError,
            meta: { currentStep: current, iteration: state.iteration },
          })
          await context.clearRunCheckpoint?.(context.agentContext.sessionId)
        }
        return
      }
      const routedAgentState = state as Partial<AgentState>
      if (routedAgentState.memoryResponseHandoff === 'invalidated') {
        terminalStatus = 'incomplete'
        yield* publishTerminalOutput(routedAgentState)
        break
      }
      const nextDefinition = next && next !== '__end__' ? this.nodes.get(next) : undefined
      const nextMeta = nextDefinition ? this.resolveNodeMeta(nextDefinition) : undefined
      if (
        routedAgentState.budgetExhausted
        && meta.lifecycleState !== 'done'
        && nextMeta?.lifecycleState === 'done'
      ) {
        terminalHandoffCommitted = true
      }
      if (
        routedAgentState.budgetExhausted
        && !terminalHandoffCommitted
        && continuationCycle < maxContinuationCycles
        && !continuationProgressed()
      ) {
        const output = stopWithoutContinuationProgress(state.maxIterations)
        yield buildNodeTraceEvent(nodeName, nodeStartedAt)
        emittedMessageContents.add(output)
        yield { type: 'message', content: output }
        break
      }
      if (
        routedAgentState.budgetExhausted
        && !terminalHandoffCommitted
        && continuationCycle < maxContinuationCycles
      ) {
        continuationCycle++
        const prompt = buildContinuationPrompt({
          mode: isGraphExecutionContext(context) ? context.graphId : 'graph',
          cycle: continuationCycle,
          maxCycles: maxContinuationCycles,
          contract: routedAgentState.seedContract,
        })
        routedAgentState.messages = [
          ...(routedAgentState.messages ?? []),
          { role: 'system', content: prompt },
        ]
        routedAgentState.budgetExhausted = false
        routedAgentState.internalGraphContinuation = true
        routedAgentState.output = ''
        state.shouldStop = false
        state.iteration = 0
        state.currentStep = ''
        nodeExecutions = 0
        current = this.startNode
        yield {
          type: 'thinking',
          content: `[continuation] Iteration budget reached; continuing automatically (${continuationCycle}/${maxContinuationCycles}).`,
        }
        yield buildNodeTraceEvent(nodeName, nodeStartedAt, this.startNode)
        if (context && isGraphExecutionContext(context)) {
          await context.saveRunCheckpoint?.(
            createGraphRunCheckpoint(state as unknown as AgentState, context, 'observing'),
          )
        }
        continue
      }
      if (meta.lifecycleState === 'done') yield* publishTerminalOutput(routedAgentState)
      if (context && isGraphExecutionContext(context)) {
        await logAgentDebugTrace({
          event: 'graph.node.end',
          source: 'graph',
          sessionId: context.agentContext.sessionId,
          runId: context.agentContext.sessionId,
          mode: context.graphId,
          graphId: context.graphId,
          node: nodeName,
          iteration: state.iteration,
          durationMs: Math.max(0, Date.now() - nodeStartedAt),
          status: 'success',
          data: {
            nextEdge: next,
            state: graphDebugState(state),
          },
        })
      }
      yield buildNodeTraceEvent(nodeName, nodeStartedAt, next)
      if (!next) {
        current = '__end__'
        break
      }
      current = next
    }

    const terminalHandoff = state as Partial<AgentState>
    if (terminalHandoff.memoryResponseHandoff === 'pending' && current === '__end__') {
      yield* publishTerminalOutput(terminalHandoff)
    }
    if (context && isGraphExecutionContext(context)) {
      const terminalStateBoard = buildStateBoard(state as unknown as AgentState, context)
      const terminalStateBoardFingerprint = JSON.stringify(terminalStateBoard)
      if (terminalStateBoardFingerprint !== lastStateBoardFingerprint) {
        lastStateBoardFingerprint = terminalStateBoardFingerprint
        await context.journalStateBoard?.(terminalStateBoard)
      }
    }
    yield {
      type: 'done',
      usage: state.totalUsage,
      stopReason: resolveGraphStopReason(
        state as Partial<AgentState>,
        terminalStatus,
        terminalError,
        contextAbortSignal(context)?.aborted ?? false,
      ),
    }
    if (context && isGraphExecutionContext(context)) {
      const aborted = context.signal?.aborted ?? false
      const agentState = state as Partial<AgentState>
      const finalStatus = aborted
        ? 'aborted'
        : agentState.budgetExhausted
          ? 'incomplete'
          : terminalStatus
      await logAgentRunTrace({
        source: 'graph',
        status: finalStatus,
        mode: context.graphId,
        graphId: context.graphId,
        sessionId: context.agentContext.sessionId,
        provider: context.agentContext.provider,
        model: context.agentContext.model,
        usage: state.totalUsage,
        output: agentState.output,
        error: terminalError,
        meta: {
          currentStep: state.currentStep,
          iteration: state.iteration,
          ...(agentState.completionDiagnostics
            ? { completion: agentState.completionDiagnostics }
            : {}),
        },
      })
      if (finalStatus === 'incomplete') {
        const resumeState = cloneGraphState(state as unknown as AgentState)
        resumeState.currentStep = ''
        resumeState.iteration = 0
        resumeState.shouldStop = false
        resumeState.budgetExhausted = undefined
        resumeState.output = ''
        await context.saveRunCheckpoint?.(
          createGraphRunCheckpoint(resumeState, context, 'observing'),
        )
      } else if (finalStatus === 'success') {
        await context.clearRunCheckpoint?.(context.agentContext.sessionId)
      }
    }
    } finally {
      finishActiveRun(context)
    }
  }
}

export function resolveGraphStopReason(
  state: Partial<AgentState>,
  terminalStatus: string,
  terminalError: string | undefined,
  aborted: boolean,
): RunStopReason {
  if (aborted || terminalStatus === 'aborted') return stopReasonUserAbort()
  if (terminalStatus === 'error') {
    return stopReasonProviderError({ layer: 'graph', summary: terminalError })
  }
  if (state.stopReason && !(
    state.stopReason.kind === 'completed' && state.qualityGateDecision === 'incomplete'
  )) return state.stopReason
  if (state.approvalDenied) return stopReasonApprovalDenied(state.approvalDenied.toolName ?? 'tool')
  if (state.qualityGateDecision === 'incomplete') {
    return {
      ...stopReasonCompletionGate({
        source: 'quality_phase',
        unmet: [state.qualityGateSummary || 'The required quality phase did not establish acceptance.'],
      }),
      nextActions: ['resume', 'retry'],
    }
  }
  const contract = state.seedContract
  const incomplete = isIncompleteOutput(state.output)
  if (state.completionDiagnostics?.gate?.budgetExhausted === true) {
    return stopReasonCompletionGate({ unmet: state.completionDiagnostics.gate.unmet })
  }
  const forced = state.forcedFinalSynthesisReason
  const gateUnmet = (state.completionDiagnostics?.gate?.unmet?.length ?? 0) > 0
  const implementationWithoutChange = state.phaseUsageStart?.phase === 'implementation'
    && contract?.executionIntent?.workspaceMutation !== 'forbidden'
    && !(state.evidenceLedger?.artifactWrites ?? []).some((entry) => entry.status === 'success')
  if (forced && !incomplete && !state.budgetExhausted && !gateUnmet && !implementationWithoutChange) {
    return stopReasonCompleted({ layer: forced })
  }
  if (state.budgetExhausted || forced) {
    switch (forced) {
      case 'stuck-repeat':
        return stopReasonStuckRepeat({ contract })
      case 'inspection-observation-budget':
        return stopReasonObservationBudget({ incomplete, contract, blocker: state.outcomeReviewBlocker })
      case 'recovery-exhausted':
        return stopReasonNoProgress({ layer: 'recovery', contract })
      case 'provider-no-progress':
        return stopReasonNoProgress({ layer: 'provider', contract })
      case 'completion-gate-evidence-closure':
        return stopReasonCompletionGate({
          unmet: state.completionDiagnostics?.gate?.unmet,
        })
      case 'exact-tool-budget':
        return stopReasonBudget('exact_tool', undefined, undefined, contract)
      case 'iteration-budget':
        return stopReasonBudget('iteration', state.maxIterations, state.iteration, contract)
      default:
        break
    }
    if (state.budgetExhausted) {
      return stopReasonBudget('iteration', state.maxIterations, state.iteration, contract)
    }
  }
  if (incomplete) {
    if (state.outcomeReviewBlocker) {
      return stopReasonCompletionGate({ source: 'gate', unmet: [state.outcomeReviewBlocker] })
    }
    const reason = incompleteOutputReason(state.output)
    return stopReasonCompletionGate({ source: 'self_reported', unmet: reason ? [reason] : undefined })
  }
  return stopReasonCompleted()
}

function updateActiveRun<State extends GraphRuntimeState>(
  context: unknown,
  state: State,
  currentNode: string,
): void {
  if (!isGraphExecutionContext(context)) {
    return
  }
  context.activeRuns?.upsert({
    sessionId: context.agentContext.sessionId,
    userMessageId: context.agentContext.userMessageId,
    graphId: context.graphId,
    currentNode,
    iteration: state.iteration,
    maxIterations: state.maxIterations,
    tokensInput: state.totalUsage.inputTokens,
    tokensOutput: state.totalUsage.outputTokens,
  })
  context.activeRuns?.registerLiveState?.(
    context.agentContext.sessionId,
    state as unknown as { steeringNotes?: AgentSteeringNote[] },
  )
}

function finishActiveRun(context: unknown): void {
  if (!isGraphExecutionContext(context)) {
    return
  }
  context.activeRuns?.finish(context.agentContext.sessionId)
}

function progressSignature<State extends GraphRuntimeState>(
  nodeName: string,
  state: State,
): string {
  const s = state as Partial<AgentState>
  return [
    nodeName,
    state.iteration,
    Array.isArray(s.toolCalls) ? s.toolCalls.length : 0,
    Array.isArray(s.toolResults) ? s.toolResults.length : 0,
    Array.isArray(s.messages) ? s.messages.length : 0,
    typeof s.output === 'string' ? s.output.length : 0,
  ].join('|')
}

function graphDebugState<State extends GraphRuntimeState>(state: State): Record<string, unknown> {
  const s = state as Partial<AgentState>
  const ledger = s.evidenceLedger
  return {
    currentStep: state.currentStep,
    iteration: state.iteration,
    maxIterations: state.maxIterations,
    shouldStop: state.shouldStop,
    budgetExhausted: s.budgetExhausted === true,
    messages: s.messages?.length ?? 0,
    pendingToolCalls: s.toolCalls?.length ?? 0,
    toolHistory: s.toolCallHistory?.length ?? 0,
    outputChars: s.output?.length ?? 0,
    phase: s.phaseUsageStart?.phase,
    backtracks: s.backtrackCount ?? 0,
    completionGateBlocks: s.completionGateBlocks ?? 0,
    artifactRevisionDrafts: s.artifactRevisionDrafts ?? 0,
    todos: {
      total: s.todoList?.length ?? 0,
      completed: s.todoList?.filter((item) => item.status === 'completed').length ?? 0,
    },
    evidence: ledger
      ? {
          sourceReads: ledger.sourceReads.length,
          sourceSearches: ledger.sourceSearches.length,
          artifactWrites: ledger.artifactWrites.length,
          artifactReadBacks: ledger.artifactReadBacks.length,
          validationRuns: ledger.validationRuns.length,
        }
      : undefined,
    usage: { ...state.totalUsage },
  }
}

function contextAbortSignal(context: unknown): AbortSignal | undefined {
  if (context && typeof context === 'object' && 'signal' in context) {
    return (context as { signal?: AbortSignal }).signal
  }
  return undefined
}

function isGraphExecutionContext(
  context: unknown,
): context is GraphExecutionContext {
  return typeof context === 'object'
    && context !== null
    && 'agentContext' in context
    && 'graphId' in context
}

function takePendingAgentEvents(context: unknown): AgentEvent[] {
  if (!isGraphExecutionContext(context) || !context.pendingAgentEvents?.length) {
    return []
  }
  return context.pendingAgentEvents.splice(0)
}

export class AgentGraph extends StateGraph<AgentState, GraphExecutionContext> {}
