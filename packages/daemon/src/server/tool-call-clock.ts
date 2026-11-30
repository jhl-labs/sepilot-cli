const toolCallStartedAt = new Map<string, number>()
const toolCallIdByApprovalRequest = new Map<string, string>()
const MAX_TRACKED_TOOL_CALLS = 10_000

function boundedSet<V>(map: Map<string, V>, key: string, value: V): void {
  if (!map.has(key) && map.size >= MAX_TRACKED_TOOL_CALLS) {
    const oldest = map.keys().next().value
    if (oldest !== undefined) map.delete(oldest)
  }
  map.set(key, value)
}

export function noteToolCallStart(toolCallId: string, at: number): void {
  boundedSet(toolCallStartedAt, toolCallId, at)
}

export function toolCallDuration(toolCallId: string, at: number): number {
  const started = toolCallStartedAt.get(toolCallId)
  toolCallStartedAt.delete(toolCallId)
  return started === undefined ? 0 : Math.max(0, at - started)
}

export function noteApprovalRequest(requestId: string, toolCallId: string): void {
  boundedSet(toolCallIdByApprovalRequest, requestId, toolCallId)
}

export function restartToolClockAfterApproval(
  requestId: string,
  at: number,
  toolCallId: string | undefined = toolCallIdByApprovalRequest.get(requestId),
): void {
  toolCallIdByApprovalRequest.delete(requestId)
  if (toolCallId !== undefined && toolCallStartedAt.has(toolCallId)) toolCallStartedAt.set(toolCallId, at)
}
