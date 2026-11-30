import type { ApprovalDecision, ApprovalRequestEvent, SessionEvent } from '@sepilotd/core'
import type { PendingApproval } from './runtime/approvals.js'

type ApprovalResponseEvent = Extract<SessionEvent, { type: 'approval_response' }>

export function buildPendingApprovals(
  sessionId: string,
  events: SessionEvent[],
  liveApprovals: PendingApproval[] = [],
): PendingApproval[] {
  const resolvedRequestIds = new Set<string>()
  const completedToolCallIds = new Set<string>()

  for (const event of events) {
    if (event.type === 'approval_response') {
      resolvedRequestIds.add(event.requestId)
    }

    if (event.type === 'tool_result') {
      completedToolCallIds.add(event.toolCallId)
    }
  }

  const pending = new Map<string, PendingApproval>()

  for (const approval of liveApprovals) {
    if (
      resolvedRequestIds.has(approval.requestId)
      || completedToolCallIds.has(approval.toolCallId)
    ) {
      continue
    }
    pending.set(approval.requestId, approval)
  }

  for (const event of events) {
    if (event.type !== 'approval_request') {
      continue
    }

    const requestId = event.id
    if (
      pending.has(requestId)
      || resolvedRequestIds.has(requestId)
      || completedToolCallIds.has(event.toolCallId)
    ) {
      continue
    }

    pending.set(requestId, {
      requestId,
      sessionId,
      toolCallId: event.toolCallId,
      tool: event.tool,
      input: event.input,
      requestedAt: event.timestamp,
      expiresAt: event.timestamp,
      state: 'stale',
    })
  }

  return [...pending.values()].sort((left, right) =>
    left.requestedAt.localeCompare(right.requestedAt),
  )
}

export function findPendingApproval(
  sessionId: string,
  events: SessionEvent[],
  requestId: string,
): PendingApproval | null {
  return (
    buildPendingApprovals(sessionId, events).find(
      (approval) => approval.requestId === requestId,
    ) ?? null
  )
}

export function findApprovalResolution(
  events: SessionEvent[],
  requestId: string,
): ApprovalResponseEvent | null {
  const wasRequested = events.some(
    (event) => event.type === 'approval_request' && event.id === requestId,
  )
  if (!wasRequested) return null

  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index]
    if (event?.type === 'approval_response' && event.requestId === requestId) {
      return event
    }
  }
  return null
}

export function readRecordedApproval(events: readonly SessionEvent[], requestId: string): {
  request: ApprovalRequestEvent
  decision: ApprovalDecision
  consumed: boolean
} | null {
  const requests = events.filter((event): event is ApprovalRequestEvent =>
    event.type === 'approval_request' && event.id === requestId)
  const responses = events.filter((event): event is ApprovalResponseEvent =>
    event.type === 'approval_response' && event.requestId === requestId)
  const [request] = requests
  const [response] = responses
  if (requests.length !== 1 || responses.length !== 1 || !request || !response) return null
  const responseIndex = events.indexOf(response)
  const requestIndex = events.indexOf(request)
  if (requestIndex >= responseIndex
    || !['approved', 'denied', 'feedback'].includes(response.decision)
    || response.approved !== (response.decision === 'approved')) return null
  const consumed = response.executionCancelled === true
    || events.slice(requestIndex + 1).some(event => event.type === 'tool_result' && event.toolCallId === request.toolCallId)
    || events.slice(responseIndex + 1).some(event => event.type === 'approval_request'
      || (event.type === 'session_end' && event.stopReason?.code !== 'client_disconnected'))
  return {
    request,
    consumed,
    decision: {
      decision: response.decision, approved: response.approved, note: response.note,
      ...(response.decision === 'denied' ? { stop: response.stop !== false } : {}),
    },
  }
}
