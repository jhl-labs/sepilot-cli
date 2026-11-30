import type { AgentEvent } from '@sepilotd/core'

export const INTERRUPTED_TOOL_OUTPUT = 'Interrupted: the run stopped before this tool finished.'

type InterruptedToolResult = Extract<AgentEvent, { type: 'tool_result' }>

export class OpenToolCalls {
  private readonly open = new Set<string>()
  private readonly awaitingApproval = new Set<string>()
  private readonly approvalToolCall = new Map<string, string>()

  observe(event: AgentEvent): void {
    switch (event.type) {
      case 'tool_call':
        this.open.add(event.toolCall.id)
        break
      case 'tool_result':
        this.open.delete(event.toolCallId)
        this.awaitingApproval.delete(event.toolCallId)
        break
      case 'approval_request':
        this.awaitingApproval.add(event.toolCall.id)
        this.approvalToolCall.set(event.requestId, event.toolCall.id)
        break
      case 'approval_response': {
        const toolCallId = this.approvalToolCall.get(event.requestId)
        if (toolCallId) this.awaitingApproval.delete(toolCallId)
        this.approvalToolCall.delete(event.requestId)
        break
      }
      default:
        break
    }
  }

  settle(): InterruptedToolResult[] {
    const results: InterruptedToolResult[] = []
    for (const toolCallId of this.open) {
      if (this.awaitingApproval.has(toolCallId)) continue
      results.push({
        type: 'tool_result',
        toolCallId,
        output: INTERRUPTED_TOOL_OUTPUT,
        status: 'error',
        metadata: { interrupted: true },
      })
      this.open.delete(toolCallId)
    }
    return results
  }
}

export async function* settleOpenToolCalls(events: AsyncIterable<AgentEvent>): AsyncIterable<AgentEvent> {
  const tracker = new OpenToolCalls()
  try {
    for await (const event of events) {
      if (event.type === 'done') yield* tracker.settle()
      tracker.observe(event)
      yield event
    }
  } catch (error) {
    yield* tracker.settle()
    throw error
  }
  yield* tracker.settle()
}
