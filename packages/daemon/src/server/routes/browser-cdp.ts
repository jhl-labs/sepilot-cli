import type { FastifyInstance, FastifyRequest } from 'fastify'
import { randomUUID } from 'node:crypto'
import { z } from 'zod'
import type { RequestAuthContext } from '../auth.js'
import {
  CDP_ENABLE_INSTRUCTION,
  CdpDiscoveryError,
  discoverCdpEndpoint,
  type DiscoverCdpOptions,
} from '../../tools/browser-cdp-discovery.js'
import {
  CdpConnection,
  type CdpConnectFn,
  type CdpTab,
} from '../../tools/browser-cdp-transport.js'
import { join } from 'node:path'
import { remoteBrowserBridge } from '../../tools/browser-remote.js'
import { BrowserShareMemory } from '../../tools/browser-share-memory.js'
import { zodRequestValidation } from './utils.js'

export interface BrowserCdpRouteOptions {
  prefix?: string
  discover?: (options: DiscoverCdpOptions) => Promise<{ wsEndpoint: string; userDataDir: string }>
  connect?: CdpConnectFn
  shareMemory?: BrowserShareMemory
}

const HANDLE_TTL_MS = 2 * 60_000
const connectSchema = z.object({ label: z.string().trim().min(1).max(100).optional() })
const attachSchema = z.object({ id: z.string().uuid(), targetId: z.string().min(1).max(200) })
const idSchema = z.object({ id: z.string().uuid() })
const sessionSchema = z.object({ sessionId: z.string().min(1).max(200) })

interface PendingHandle {
  connection: CdpConnection
  label: string
  tabs: CdpTab[]
  expiresAt: number
}

type StatusReason = 'disabled' | 'not_enabled' | 'unsupported_platform' | 'invalid_endpoint'

function statusReason(error: unknown): StatusReason {
  if (error instanceof CdpDiscoveryError) {
    if (error.code === 'CDP_NOT_ENABLED') return 'not_enabled'
    if (error.code === 'CDP_UNSUPPORTED_PLATFORM') return 'unsupported_platform'
  }
  return 'invalid_endpoint'
}

export async function browserCdpRoutes(app: FastifyInstance, options: BrowserCdpRouteOptions) {
  const discover = options.discover ?? discoverCdpEndpoint
  const handles = new Map<string, PendingHandle>()
  const cdpConfig = () => app.runtime?.config?.browser?.cdp ?? { enabled: true, channel: 'stable' as const }
  const bridge = () => {
    if (!app.runtime?.toolRegistry) throw new Error('Runtime not initialized')
    return remoteBrowserBridge(app.runtime.toolRegistry)
  }
  const expireHandles = () => {
    const now = Date.now()
    for (const [id, handle] of handles) {
      if (handle.expiresAt <= now) {
        handles.delete(id)
        void handle.connection.close()
      }
    }
  }
  let memoryReady: Promise<BrowserShareMemory> | undefined
  const shareMemory = () => {
    memoryReady ??= (async () => {
      const runtime = app.runtime
      const encryption = runtime?.encryption?.isEnabled?.() ? runtime.encryption : undefined
      const memory = options.shareMemory ?? new BrowserShareMemory({
        ...(runtime?.dataDir ? { file: join(runtime.dataDir, 'browser', 'cdp-shares.json') } : {}),
        ...(encryption ? { seal: encryption } : {}),
      })
      await memory.load()
      bridge().onShareEvent((event) => {
        if (event.type === 'assigned') {
          const targetId = event.transport.kind === 'cdp' ? event.transport.tabTargetId?.() : undefined
          const url = event.transport.currentUrl()
          if (targetId && url) memory.remember({ sessionId: event.sessionId, targetId, url, label: event.label })
          else memory.forget(event.sessionId)
        } else if (event.cause === 'user') {
          memory.forget(event.sessionId)
        } else if (event.cause === 'transport') {
          memory.ended(event.sessionId, event.reason === 'Tab closed' ? 'tab_closed' : 'browser_disconnected')
        }
      })
      return memory
    })()
    return memoryReady
  }
  app.addHook('onClose', async () => {
    for (const handle of handles.values()) await handle.connection.close()
    handles.clear()
    if (memoryReady) await (await memoryReady).flush()
  })
  app.addHook('preHandler', async (request, reply) => {
    const auth = (request as FastifyRequest & { authContext?: RequestAuthContext }).authContext
    if (!auth) return reply.code(401).send({ error: { message: 'Browser control requires authentication' } })
    if (auth.kind !== 'master') return reply.code(403).send({ error: { message: 'Desktop authorization required' } })
    if (app.runtime?.toolRegistry) await shareMemory()
  })
  const openHandle = async (label: string) => {
    expireHandles()
    const config = cdpConfig()
    if (!config.enabled) throw new Error('Chrome auto-connect is disabled in config (browser.cdp.enabled)')
    const { wsEndpoint } = await discover({ channel: config.channel, userDataDir: config.userDataDir })
    const connection = await CdpConnection.open(wsEndpoint, options.connect)
    const tabs = await connection.listTabs()
    const id = randomUUID()
    handles.set(id, { connection, label, tabs, expiresAt: Date.now() + HANDLE_TTL_MS })
    setTimeout(expireHandles, HANDLE_TTL_MS + 1000).unref?.()
    return { id, tabs }
  }
  app.setErrorHandler((error, _request, reply) => {
    const detail = error as { statusCode?: number; message?: string }
    reply.code(detail.statusCode ?? 409).send({ error: { message: detail.message ?? 'Browser request failed' } })
  })
  const validate = (schema: z.ZodTypeAny) =>
    zodRequestValidation({ body: { schema, message: 'Invalid browser request' } })

  app.get('/browser/cdp/status', async () => {
    const config = cdpConfig()
    if (!config.enabled) return { available: false, reason: 'disabled' satisfies StatusReason }
    try {
      const { userDataDir } = await discover({ channel: config.channel, userDataDir: config.userDataDir })
      return { available: true, userDataDir }
    } catch (error) {
      return {
        available: false,
        reason: statusReason(error),
        instruction: CDP_ENABLE_INSTRUCTION,
      }
    }
  })

  app.post<{ Body: z.infer<typeof connectSchema> }>(
    '/browser/cdp/connect',
    { preValidation: validate(connectSchema) },
    async (request) => {
      const body = connectSchema.parse(request.body)
      return openHandle(body.label ?? 'Chrome')
    },
  )

  app.get<{ Querystring: z.infer<typeof sessionSchema> }>('/browser/cdp/last', async (request) => {
    const { sessionId } = sessionSchema.parse(request.query)
    if (bridge().list().some((connection) => connection.sessionId === sessionId)) return { share: null }
    const record = (await shareMemory()).restorable(sessionId)
    return {
      share: record
        ? { origin: record.origin, label: record.label, endedAt: record.endedAt, endReason: record.endReason }
        : null,
    }
  })

  app.post<{ Body: z.infer<typeof sessionSchema> }>(
    '/browser/cdp/reconnect',
    { preValidation: validate(sessionSchema) },
    async (request, reply) => {
      const { sessionId } = sessionSchema.parse(request.body)
      if (bridge().list().some((connection) => connection.sessionId === sessionId)) {
        return reply.code(409).send({ error: { message: 'This chat already has a browser' } })
      }
      const record = (await shareMemory()).restorable(sessionId)
      if (!record) return reply.code(404).send({ error: { message: 'No browser share to restore for this chat' } })
      const handle = await openHandle(record.label)
      const sameTab = handle.tabs.find((tab) => tab.targetId === record.targetId)
      const sameOrigin = handle.tabs.filter((tab) => new URL(tab.url).origin === record.origin)
      const target = sameTab ?? (sameOrigin.length === 1 ? sameOrigin[0] : undefined)
      if (!target) return { attached: false, ...handle }
      const pending = handles.get(handle.id)!
      handles.delete(handle.id)
      const transport = await pending.connection.attach(target.targetId)
      const { id } = bridge().connectTransport('master', record.label, transport)
      bridge().control(id, sessionId, 'human')
      return { attached: true, id }
    },
  )

  app.post<{ Body: z.infer<typeof attachSchema> }>(
    '/browser/cdp/attach',
    { preValidation: validate(attachSchema) },
    async (request) => {
      const body = attachSchema.parse(request.body)
      expireHandles()
      const handle = handles.get(body.id)
      if (!handle) throw new Error('Connect handle expired or already used; connect again')
      handles.delete(body.id)
      const transport = await handle.connection.attach(body.targetId)
      return bridge().connectTransport('master', handle.label, transport)
    },
  )

  app.post<{ Body: z.infer<typeof idSchema> }>(
    '/browser/cdp/cancel',
    { preValidation: validate(idSchema) },
    async (request) => {
      const body = idSchema.parse(request.body)
      const handle = handles.get(body.id)
      handles.delete(body.id)
      if (handle) await handle.connection.close()
      return { ok: true }
    },
  )
}
