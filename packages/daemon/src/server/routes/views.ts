import type { FastifyInstance, FastifyRequest } from 'fastify'
import { randomUUID } from 'node:crypto'
import { z } from 'zod'
import type { RequestAuthContext } from '../auth.js'
import { liveViewRegistry } from '../../views/live-view-registry.js'
import {
  buildSseResponseHeaders,
  registerSseDisconnectHandler,
  trackSseConnection,
} from '../sse-response.js'

const idSchema = z.object({ id: z.string().min(1).max(100) })
const listSchema = z.object({ sessionId: z.string().min(1).max(200).optional() })
const stillQuerySchema = z.object({
  format: z.enum(['jpeg', 'png']).optional(),
  maxWidth: z.coerce.number().int().min(160).max(1920).optional(),
})
const controlSchema = z.object({ controller: z.enum(['human', 'agent']) }).strict()
const fraction = z.number().min(0).max(1)
const inputSchema = z.discriminatedUnion('type', [
  z.object({
    type: z.literal('click'),
    x: fraction,
    y: fraction,
    button: z.enum(['left', 'right', 'middle']).optional(),
    clickCount: z.number().int().min(1).max(3).optional(),
  }).strict(),
  z.object({ type: z.literal('move'), x: fraction, y: fraction }).strict(),
  z.object({
    type: z.literal('scroll'),
    x: fraction,
    y: fraction,
    deltaY: z.number().min(-5000).max(5000).optional(),
    deltaX: z.number().min(-5000).max(5000).optional(),
  }).strict(),
  z.object({ type: z.literal('key'), keys: z.array(z.string().min(1).max(20)).min(1).max(5) }).strict(),
  z.object({ type: z.literal('text'), text: z.string().min(1).max(10_000) }).strict(),
])

function principal(request: FastifyRequest): RequestAuthContext | undefined {
  return (request as FastifyRequest & { authContext?: RequestAuthContext }).authContext
}

export async function viewsRoutes(app: FastifyInstance) {
  const runtime = () => {
    if (!app.runtime) throw new Error('Runtime not initialized')
    return app.runtime
  }
  const registry = () => liveViewRegistry(runtime().toolRegistry)
  app.addHook('preHandler', async (request, reply) => {
    const auth = principal(request)
    if (!auth) return reply.code(401).send({ error: { message: 'Authentication required' } })
    if (auth.kind !== 'master')
      return reply.code(403).send({ error: { message: 'Live views require desktop authorization' } })
  })

  app.get<{ Querystring: z.infer<typeof listSchema> }>('/views', async (request) => {
    const { sessionId } = listSchema.parse(request.query)
    return registry().list(sessionId)
  })

  app.get<{ Params: { id: string }; Querystring: z.infer<typeof stillQuerySchema> }>('/views/:id/still', async (request, reply) => {
    const { id } = idSchema.parse(request.params)
    const parsed = stillQuerySchema.safeParse(request.query)
    if (!parsed.success) {
      return reply.code(400).send({ error: { message: 'format must be jpeg or png and maxWidth 160..1920' } })
    }
    const query = parsed.data
    const still = await registry().still(
      id,
      query.maxWidth ?? runtime().config.views.stills.maxWidth,
      query.format ?? runtime().config.views.stills.format,
    )
    if (!still) return reply.code(404).send({ error: { message: 'View not found or has no frame yet' } })
    return still
  })

  app.post<{ Params: { id: string } }>('/views/:id/control', async (request, reply) => {
    const { id } = idSchema.parse(request.params)
    const parsedControl = controlSchema.safeParse(request.body)
    if (!parsedControl.success) return reply.code(400).send({ error: { message: 'controller must be "human" or "agent"' } })
    const { controller } = parsedControl.data
    if (!registry().get(id)) return reply.code(404).send({ error: { message: 'View not found' } })
    const view = registry().setController(id, controller)
    if (!view) return reply.code(409).send({ error: { message: 'This view cannot be taken over' } })
    return view
  })

  app.post<{ Params: { id: string } }>('/views/:id/input', async (request, reply) => {
    const { id } = idSchema.parse(request.params)
    const parsedInput = inputSchema.safeParse(request.body)
    if (!parsedInput.success) {
      return reply.code(400).send({ error: { message: `Invalid input: ${parsedInput.error.issues[0]?.message ?? 'malformed'}` } })
    }
    const event = parsedInput.data
    const outcome = await registry().sendInput(id, event)
    if (outcome === 'not_found')
      return reply.code(404).send({ error: { message: 'View not found or not controllable' } })
    if (outcome === 'not_in_control')
      return reply.code(409).send({ error: { message: 'Take control of the view before sending input' } })
    return { ok: true }
  })

  app.get<{ Params: { id: string } }>('/views/:id/frames', async (request, reply) => {
    const { id } = idSchema.parse(request.params)
    const view = registry().get(id)
    if (!view) return reply.code(404).send({ error: { message: 'View not found' } })
    reply.hijack()
    reply.raw.writeHead(
      200,
      buildSseResponseHeaders(request, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
        'X-Request-ID': request.requestId ?? randomUUID(),
      }),
    )
    let closed = false
    let seq = 0
    const send = (event: string, data: unknown) => {
      if (closed) return
      seq += 1
      reply.raw.write(`id: ${seq}\nevent: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
    }
    const heartbeat = setInterval(() => send('heartbeat', { timestamp: new Date().toISOString() }), 15_000)
    heartbeat.unref?.()
    let unsubscribeFrames = () => {}
    let unsubscribeEvents = () => {}
    const close = () => {
      if (closed) return
      closed = true
      unsubscribeFrames()
      unsubscribeEvents()
      clearInterval(heartbeat)
      if (!reply.raw.destroyed && !reply.raw.writableEnded) reply.raw.end()
    }
    try {
      unsubscribeFrames = registry().subscribeFrames(id, (frame) => send('frame', frame))
    } catch {
      close()
      return
    }
    unsubscribeEvents = registry().onEvent((event) => {
      if (event.type === 'changed' && event.view.id === id) send('change', event.view)
      if (event.type === 'detached' && event.viewId === id) close()
    })
    registerSseDisconnectHandler(request, reply, close)
    trackSseConnection(app, request, reply, { label: 'view-frames' })
    send('ready', { view })
    reply.raw.flushHeaders?.()
  })
}
