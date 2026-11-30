import type { RunStopReason } from '@sepilotd/core'
import { stopReasonUserActionRequired } from '../../stop-reason.js'
import type { AgentGraph } from '../engine.js'
import type { AgentState, GraphExecutionContext } from '../types.js'

export function withGraphPrerequisite(
  graph: AgentGraph,
  check: (state: AgentState, context: GraphExecutionContext | undefined, node: string) =>
    Promise<string | RunStopReason | undefined> | string | RunStopReason | undefined,
): AgentGraph {
  const blocked = new WeakSet<AgentState>()
  for (const [name, definition] of graph.getNodes()) {
    const edge = graph.getEdges().get(name)
    const run = definition.run
    graph.addNode(name, { ...definition, run: async function* (state, context) {
      const reason = await check(state, context, name)
      if (reason) {
        blocked.add(state)
        const stop = typeof reason === 'string' ? stopReasonUserActionRequired(reason) : reason
        state.output = stop.summary ?? stop.code
        state.shouldStop = true
        state.toolCalls = []
        state.stopReason = stop
        yield { type: 'message', content: state.output }
        return state
      }
      blocked.delete(state)
      const result = run(state, context)
      if (Symbol.asyncIterator in result) return yield* result
      return await result
    } })
    graph.addConditionalEdge(name, (state, context) => {
      if (blocked.has(state)) return '__end__'
      return edge?.type === 'conditional' ? edge.router(state, context) : edge?.to ?? '__end__'
    }, [...new Set(['__end__', ...(edge?.type === 'conditional' ? edge.targets : edge ? [edge.to] : [])])])
  }
  return graph
}
