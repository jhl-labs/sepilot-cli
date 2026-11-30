import { randomUUID } from 'node:crypto'
import type { FastifyInstance } from 'fastify'
import type { ISessionStore, SteeringAckEvent, SteeringCancelledEvent } from '@sepilotd/core'
import { z } from 'zod'
import '../fastify-types.js'
import { createSteeringNote } from '../../agent/graph/state-board.js'
import { zodRequestValidation } from './utils.js'

interface SessionIdParams {
  id: string
}

const sessionIdParamsSchema = z.object({ id: z.string().min(1) })

const steerRequestSchema = z.object({
  message: z.string().min(1),
  kind: z.enum(['instruction', 'question']).optional(),
})

const cancelSteerRequestSchema = z.union([
  z.object({ selector: z.enum(['latest', 'all']) }),
  z.object({ noteId: z.string().min(1) }),
])

type SteerBody = z.infer<typeof steerRequestSchema>
type CancelSteerBody = z.infer<typeof cancelSteerRequestSchema>

async function recordSteeringEvent(sessions: ISessionStore, sessionId: string, event: SteeringAckEvent | SteeringCancelledEvent): Promise<void> {
  try {
    await sessions.appendEvent(sessionId, event)
  } catch (error) {
    const journal = await sessions.getEvents(sessionId).catch(() => [])
    if (!journal.some(entry => entry.type === event.type
      && entry.id === event.id && entry.noteId === event.noteId)) throw error
  }
}

export function registerSessionSteerRoute(app: FastifyInstance): void {
  const steeringWrites = new Map<string, Promise<unknown>>()
  const serializeSteeringWrite = async <T>(sessionId: string, write: () => Promise<T>): Promise<T> => {
    const previous = steeringWrites.get(sessionId) ?? Promise.resolve()
    const task = previous.catch(() => {}).then(write)
    steeringWrites.set(sessionId, task)
    try { return await task }
    finally { if (steeringWrites.get(sessionId) === task) steeringWrites.delete(sessionId) }
  }
  app.post<{ Params: SessionIdParams; Body: SteerBody }>(
    '/sessions/:id/steer',
    {
      preValidation: zodRequestValidation({
        params: { schema: sessionIdParamsSchema, message: 'Invalid session id' },
        body: { schema: steerRequestSchema, message: 'Invalid steer request body' },
      }),
    },
    async (request, reply) => {
      const runtime = app.runtime
      if (!runtime?.activeRuns) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
        })
      }

      const { id: sessionId } = request.params
      const activeRuns = runtime.activeRuns
      const target = activeRuns.steeringTarget(sessionId)
      if (!target) {
        return reply.status(409).send({
          error: { code: 'NO_ACTIVE_RUN', message: 'Session has no active run' },
        })
      }

      const runChanged = () => reply.status(409).send({
        error: { code: 'STEERING_RUN_CHANGED', message: 'The selected execution changed before the instruction could be queued' },
      })
      return serializeSteeringWrite(sessionId, async () => {
        if (!activeRuns.ownsSteeringTarget(sessionId, target)) return runChanged()
        const userMessageId = target.userMessageId ?? (await runtime.sessions.getEvents(sessionId))
          .findLast(event => event.type === 'user_message' && Date.parse(event.timestamp) <= target.startedAt)?.id
        if (!activeRuns.ownsSteeringTarget(sessionId, target)) return runChanged()
        const note = createSteeringNote(request.body)
        await recordSteeringEvent(runtime.sessions, sessionId, {
          type: 'steering_ack',
          id: randomUUID(),
          timestamp: new Date(note.createdAt).toISOString(),
          userMessageId: userMessageId ?? null,
          noteId: note.id,
          kind: note.kind,
          message: note.message,
        })
        if (!activeRuns.deliverAcceptedSteeringNote(sessionId, target, note)) return runChanged()
        runtime.sessionWatchBroker?.emit({
          type: 'steering_ack',
          sessionId,
          noteId: note.id,
          kind: note.kind,
          message: note.message,
        })
        const pendingSteeringNoteCount = activeRuns.get(sessionId)?.pendingSteeringNoteCount ?? 1
        return reply.status(202).send({
          data: { noteId: note.id, queued: true, pendingSteeringNoteCount },
        })
      })
    },
  )

  app.post<{ Params: SessionIdParams; Body: CancelSteerBody }>(
    '/sessions/:id/steer/cancel',
    {
      preValidation: zodRequestValidation({
        params: { schema: sessionIdParamsSchema, message: 'Invalid session id' },
        body: { schema: cancelSteerRequestSchema, message: 'Invalid steer cancellation request' },
      }),
    },
    async (request, reply) => {
      const runtime = app.runtime
      if (!runtime?.activeRuns) {
        return reply.status(503).send({
          error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
        })
      }

      const { id: sessionId } = request.params
      const activeRuns = runtime.activeRuns
      const target = activeRuns.steeringTarget(sessionId)
      if (!target) {
        return reply.status(409).send({
          error: { code: 'NO_ACTIVE_RUN', message: 'Session has no active run' },
        })
      }

      return serializeSteeringWrite(sessionId, async () => {
        if (!activeRuns.ownsSteeringTarget(sessionId, target)) {
          return reply.status(409).send({
            error: { code: 'STEERING_RUN_CHANGED', message: 'The selected execution changed before the cancellation could start' },
          })
        }
        const result = await activeRuns.cancelPendingSteeringNotes(sessionId, request.body, ([noteId, ...additionalNoteIds], timestamp) =>
          recordSteeringEvent(runtime.sessions, sessionId, {
            type: 'steering_cancelled',
            id: randomUUID(),
            timestamp: new Date(timestamp).toISOString(),
            noteId,
            ...(additionalNoteIds.length > 0 ? { additionalNoteIds } : {}),
          }))
        if (result.status !== 'cancelled') {
          const error = {
            already_consumed: {
              status: 409,
              code: 'STEERING_ALREADY_CONSUMED',
              message: 'The steering note was already applied to the active run',
            },
            already_cancelled: {
              status: 409,
              code: 'STEERING_ALREADY_CANCELLED',
              message: 'The steering note was already cancelled',
            },
            no_pending: {
              status: 409,
              code: 'NO_PENDING_STEERING',
              message: 'The active run has no pending steering notes',
            },
            not_found: {
              status: 404,
              code: 'STEERING_NOTE_NOT_FOUND',
              message: 'The steering note was not found on the active run',
            },
          }[result.status]
          return reply.status(error.status).send({
            error: { code: error.code, message: error.message },
          })
        }

        for (const noteId of result.cancelledNoteIds) {
          runtime.sessionWatchBroker?.emit({
            type: 'steering_cancelled',
            sessionId,
            noteId,
          })
        }

        return reply.status(200).send({ data: result })
      })
    },
  )
}
