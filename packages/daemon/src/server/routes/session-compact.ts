import { randomUUID } from 'node:crypto'
import type { FastifyInstance } from 'fastify'
import '../fastify-types.js'
import {
  zodRequestValidation,
} from './utils.js'
import {
  sessionIdParamsSchema,
  type SessionIdParams,
} from './sessions-schema.js'
import { replaySessionContextSnapshot } from '../../agent/context-loader.js'
import { compactSessionMessages, SHARED_COMPACTION_SUMMARY_POLICY } from '../../agent/session-compaction.js'
import { tokenCalibration } from '../../providers/token-calibration.js'
import { z } from 'zod'

const sessionCompactBodySchema = z.object({
  instructions: z.string().max(10_000).optional(),
}).strict()

type SessionCompactBody = z.infer<typeof sessionCompactBodySchema> | undefined

export function registerSessionCompactRoute(app: FastifyInstance): void {
  const runtime = app.runtime

  app.post<{ Params: SessionIdParams; Body: SessionCompactBody }>('/sessions/:id/compact', {
    preValidation: zodRequestValidation({
      params: {
        schema: sessionIdParamsSchema,
        message: 'Invalid session id',
      },
    }),
  }, async (request, reply) => {
    if (!runtime) {
      return reply.status(503).send({
        error: { code: 'SERVICE_UNAVAILABLE', message: 'Runtime not initialized' },
      })
    }
    const body = sessionCompactBodySchema.safeParse(request.body ?? {})
    if (!body.success) {
      return reply.status(400).send({
        error: { code: 'INVALID_REQUEST', message: 'Invalid compaction request' },
      })
    }
    const params = request.params
    const session = await runtime.sessions.get(params.id)
    if (!session) {
      return reply.status(404).send({
        error: { code: 'NOT_FOUND', message: 'Session not found' },
      })
    }

    const events = await runtime.sessions.getEvents(params.id)
    const { conversation: sessionMessages } = replaySessionContextSnapshot(events)

    if (sessionMessages.length < 4) {
      return reply.status(400).send({
        error: { code: 'INVALID_REQUEST', message: 'Session too short to compact' },
      })
    }

    const sessionProvider = session.provider
      ? runtime.providerRegistry.get(session.provider)
      : undefined
    const provider = sessionProvider ?? runtime.providerRegistry.getDefault()
    const model = (sessionProvider && session.model)
      ? session.model
      : provider?.models.find((candidate) => candidate.id === session.model)?.id
        ?? provider?.models[0]?.id
    const compaction = await compactSessionMessages({
      messages: sessionMessages,
      provider: provider ?? undefined,
      model,
      hooks: runtime.hookRegistry,
      sessionId: params.id,
      charsPerToken: tokenCalibration.charsPerToken(provider?.id, model),
      instructions: body.data.instructions,
    })

    if (!compaction || compaction.removedMessageCount === 0) {
      return reply.status(400).send({
        error: {
          code: 'INVALID_REQUEST',
          message: 'Session does not have enough older context to compact safely',
        },
      })
    }

    await runtime.sessions.appendEvent(params.id, {
      type: 'context_compact',
      id: randomUUID(),
      timestamp: new Date().toISOString(),
      beforeTokens: compaction.originalTokens,
      afterTokens: compaction.compactedTokens,
      summary: compaction.summary,
      summaryPolicy: SHARED_COMPACTION_SUMMARY_POLICY,
      strategy: compaction.strategy,
      removedMessageCount: compaction.removedMessageCount,
      preservedMessageCount: compaction.preservedMessageCount,
      preservedMessages: compaction.preservedMessages,
      throughEventId: events.at(-1)?.id,
    })

    return {
      data: {
        sessionId: params.id,
        originalTokens: compaction.originalTokens,
        compactedTokens: compaction.compactedTokens,
        savedTokens: compaction.savedTokens,
        summary: compaction.summary,
        strategy: compaction.strategy,
        removedMessageCount: compaction.removedMessageCount,
        preservedMessageCount: compaction.preservedMessageCount,
      },
    }
  })
}
