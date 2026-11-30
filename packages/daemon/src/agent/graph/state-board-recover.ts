import type {
  AgentFailedAttempt,
  AgentOpenQuestion,
  AgentStateBoardSnapshot,
  SessionEvent,
} from '@sepilotd/core'
import type { AgentSteeringNote } from './state-board.js'
import { steeringCancelledNoteIds } from '../user-steering.js'

export function recoverStateBoard(
  events: readonly SessionEvent[],
): AgentStateBoardSnapshot | undefined {
  for (let i = events.length - 1; i >= 0; i--) {
    const event = events[i]
    if (event?.type === 'state_board') return event.board
  }
  return undefined
}

export function latestStateBoardAt(events: readonly SessionEvent[]): number | undefined {
  for (let i = events.length - 1; i >= 0; i--) {
    const event = events[i]
    if (event?.type === 'state_board') return event.at
  }
  return undefined
}

export interface RecoverableBoardState {
  failedAttempts?: AgentFailedAttempt[]
  openQuestions?: AgentOpenQuestion[]
}

export function applyRecoveredBoard(
  state: RecoverableBoardState,
  board: AgentStateBoardSnapshot | undefined,
): boolean {
  if (!board) return false
  let restored = false
  if ((state.failedAttempts?.length ?? 0) === 0 && board.failedAttempts.length > 0) {
    state.failedAttempts = board.failedAttempts.map((attempt) => ({ ...attempt }))
    restored = true
  }
  if ((state.openQuestions?.length ?? 0) === 0 && board.openQuestions.length > 0) {
    state.openQuestions = board.openQuestions.map((question) => ({ ...question }))
    restored = true
  }
  return restored
}

export interface RecoverableSteeringState {
  steeringNotes?: AgentSteeringNote[]
}

export function reconcileRecoveredSteeringNotes(
  state: RecoverableSteeringState,
  events: readonly SessionEvent[],
  userMessageId?: string,
): boolean {
  const journal = new Map<string, AgentSteeringNote>()
  const unrelatedNotes = new Set<string>()
  const turnStart = events.findLastIndex((event) => event.type === 'user_message')
  const latestUserMessageId = events[turnStart]?.id
  const turnId = userMessageId ?? latestUserMessageId
  for (const [index, event] of events.entries()) {
    if (event.type === 'steering_ack') {
      if (event.backgroundJobId || (event.userMessageId !== undefined && event.userMessageId !== turnId)) {
        unrelatedNotes.add(event.noteId)
        continue
      }
      if (event.userMessageId === undefined
        && (index < turnStart || (latestUserMessageId !== undefined && turnId !== latestUserMessageId))) continue
      const createdAt = Date.parse(event.timestamp)
      journal.set(event.noteId, {
        id: event.noteId,
        message: event.message,
        kind: event.kind,
        createdAt: Number.isFinite(createdAt) ? createdAt : 0,
      })
      continue
    }
    if (event.type !== 'steering_consumed' && event.type !== 'steering_cancelled') continue
    const terminalAt = Date.parse(event.timestamp)
    const at = Number.isFinite(terminalAt) ? terminalAt : 0
    const ids = event.type === 'steering_cancelled' ? steeringCancelledNoteIds(event) : [event.noteId]
    for (const id of ids) {
      const note = journal.get(id)
      if (!note) continue
      if (event.type === 'steering_consumed') note.consumedAt = at
      else note.cancelledAt = at
    }
  }

  let changed = false
  const existing = (state.steeringNotes ?? []).filter(note => !unrelatedNotes.has(note.id))
  if (existing.length !== (state.steeringNotes?.length ?? 0)) {
    state.steeringNotes = existing
    changed = true
  }
  const existingIds = new Set(existing.map((note) => note.id))
  for (const note of existing) {
    const durable = journal.get(note.id)
    if (!durable) continue
    if (durable.consumedAt !== undefined && note.consumedAt === undefined) {
      note.consumedAt = durable.consumedAt
      changed = true
    }
    if (durable.cancelledAt !== undefined && note.cancelledAt === undefined) {
      note.cancelledAt = durable.cancelledAt
      changed = true
    }
  }

  const recoveredPending = [...journal.values()].filter(
    (note) =>
      !existingIds.has(note.id)
      && !unrelatedNotes.has(note.id)
      && (note.kind === 'instruction' || note.consumedAt === undefined)
      && note.cancelledAt === undefined,
  )
  if (recoveredPending.length > 0) {
    state.steeringNotes = [...existing, ...recoveredPending].slice(-20)
    changed = true
  }
  return changed
}
