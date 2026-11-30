import type { SteeringCancelledEvent } from '@sepilotd/core'
import { raceWithAbort } from '../abort.js'

export interface AgentSteeringNote {
  id: string
  message: string
  kind: 'instruction' | 'question'
  createdAt: number
  consumedAt?: number
  cancelledAt?: number
}

const cancellationHolds = new WeakMap<AgentSteeringNote, Promise<void>>()

export function isSteeringCancellationPending(note: AgentSteeringNote): boolean {
  return cancellationHolds.has(note)
}

export function canDeliverSteeringNote(note: AgentSteeringNote): boolean {
  return note.consumedAt === undefined && note.cancelledAt === undefined && !isSteeringCancellationPending(note)
}

export function steeringCancelledNoteIds(event: SteeringCancelledEvent): readonly string[] {
  return [event.noteId, ...(event.additionalNoteIds ?? [])]
}

export async function commitSteeringCancellation(
  selected: readonly AgentSteeringNote[],
  now: number,
  persist: () => Promise<void>,
): Promise<void> {
  const settled = Promise.withResolvers<void>()
  for (const note of selected) cancellationHolds.set(note, settled.promise)
  try {
    await persist()
    for (const note of selected) note.cancelledAt = now
  } finally {
    for (const note of selected) cancellationHolds.delete(note)
    settled.resolve()
  }
}

export function waitForSteeringCancellation(
  notes: readonly AgentSteeringNote[] = [],
  signal?: AbortSignal,
): Promise<void> | undefined {
  let holds: Set<Promise<void>> | undefined
  for (const note of notes) {
    const hold = cancellationHolds.get(note)
    if (hold) (holds ??= new Set()).add(hold)
  }
  if (!holds) return undefined
  return raceWithAbort(Promise.all(holds), signal).then(() => {}, error => {
    if (!signal?.aborted) throw error
  })
}

export function activeUserInstructions(notes: readonly AgentSteeringNote[] = []): string[] {
  return notes.filter((note) => note.kind === 'instruction'
    && note.cancelledAt === undefined && !isSteeringCancellationPending(note))
    .map((note) => note.message)
}

export const USER_INSTRUCTION_PRECEDENCE =
  'User instructions below remain active throughout execution and verification. Apply them in arrival order; newer instructions amend conflicting earlier goals, plans, and acceptance criteria. Preserve non-conflicting requirements and tool/security policy. Delivery acknowledgement does not retire an instruction.'

export function formatActiveUserInstructions(instructions: readonly string[] = []): string {
  return instructions.length > 0
    ? ['[Active user instructions]', USER_INSTRUCTION_PRECEDENCE, ...instructions.map((message) => `- ${message}`)].join('\n')
    : ''
}

export function hasPendingUserInstruction(notes: readonly AgentSteeringNote[] = []): boolean {
  return notes.some(note => note.kind === 'instruction'
    && note.consumedAt === undefined && note.cancelledAt === undefined)
}

export const STEERING_SUPERSEDED_TOOL = 'STEERING_SUPERSEDED'
export const STEERING_SUPERSEDED_TOOL_OUTPUT =
  'Tool not executed: a newer user instruction superseded the planned call. Plan again using the current instructions.'

export function isSteeringSupersededToolResult(metadata: Record<string, unknown> | undefined): boolean {
  return metadata?.toolResultCode === STEERING_SUPERSEDED_TOOL && metadata?.toolResultExecutionObserved === false
}
