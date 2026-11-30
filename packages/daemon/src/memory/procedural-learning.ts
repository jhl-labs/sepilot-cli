import { createHash } from 'node:crypto'
import { z } from 'zod'
import type { ISemanticIndex, SessionEvent } from '@sepilotd/core'
import { attachScopeTags } from './scope.js'
import { looksSensitive } from './sensitive.js'
import { TOOL_RESULT_EXECUTION_OBSERVED_METADATA_KEY } from '../agent/policy-failure.js'

export const procedureCandidateSchema = z.object({
  conditions: z.string().min(10).max(600),
  steps: z.array(z.string().min(3).max(400)).min(1).max(8),
  evidenceEventIds: z.array(z.string()).min(1).max(20),
})

export function isProcedureExecutionResult(event: SessionEvent): event is Extract<SessionEvent, { type: 'tool_result' }> {
  return event.type === 'tool_result' && !event.recovery
    && event.metadata?.[TOOL_RESULT_EXECUTION_OBSERVED_METADATA_KEY] !== false
    && (event.status === 'success' || event.status === 'error')
}

export async function learnProcedure(
  input: unknown, events: SessionEvent[], scopeTags: string[], index: ISemanticIndex,
): Promise<boolean> {
  const parsed = procedureCandidateSchema.safeParse(input)
  const session = scopeTags.find((tag) => tag.startsWith('scope:session:'))
  if (!parsed.success || !session || !index.commitProcedureObservation) return false
  const sessionId = session.slice('scope:session:'.length)
  const candidate = parsed.data
  const wanted = new Set(candidate.evidenceEventIds)
  const calls = new Map<string, { turnStartedAt: number; invokedAt: number }>()
  const results = new Map<string, { startedAt: number; observedAt: number; failed: boolean }>()
  let turnStartedAt: number | undefined
  for (const event of events) {
    if (event.type === 'user_message') turnStartedAt = Date.parse(event.timestamp)
    if (event.type === 'tool_call' && (event.status === 'executing' || event.status === 'approved')) {
      const invokedAt = Date.parse(event.timestamp)
      calls.set(event.id, { turnStartedAt: Math.min(invokedAt, turnStartedAt ?? invokedAt), invokedAt })
    }
    if (!isProcedureExecutionResult(event) || !wanted.has(event.id)) continue
    const call = calls.get(event.toolCallId)
    const observedAt = Date.parse(event.timestamp)
    if (!call || !Number.isFinite(call.turnStartedAt) || !Number.isFinite(observedAt) || observedAt < call.invokedAt) continue
    results.set(event.id, { startedAt: call.turnStartedAt, observedAt, failed: event.status === 'error' })
  }
  if (results.size !== wanted.size) return false
  const content = `Conditions: ${candidate.conditions}\nSteps:\n${candidate.steps.map((step, i) => `${i + 1}. ${step}`).join('\n')}`
  if (looksSensitive(content)) return false
  const owner = scopeTags.filter((tag) => tag.startsWith('scope:') && !tag.startsWith('scope:session:')).sort()
  if (!owner.length) return false
  const id = `procedure-${createHash('sha256').update(JSON.stringify([owner, content.normalize('NFKC').replace(/\s+/g, ' ')])).digest('hex').slice(0, 32)}`
  const proof = [...results.values()]
  return index.commitProcedureObservation({
    id, content, tags: attachScopeTags(['learned-procedure'], owner), sessionId,
    resultIds: [...results.keys()],
    startedAt: new Date(Math.min(...proof.map(result => result.startedAt))).toISOString(),
    observedAt: new Date(Math.max(...proof.map(result => result.observedAt))).toISOString(),
    outcome: proof.some(result => result.failed) ? 'counterexample' : 'success',
  })
}
