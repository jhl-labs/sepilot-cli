import { readFileSync, statSync } from 'node:fs'
import { isAbsolute as isAbsolutePath, relative as relativePath, resolve as resolvePath } from 'node:path'
import { randomUUID } from 'node:crypto'
import type { Readable, Writable } from 'node:stream'
import {
  createAcpInitializeResult,
  createAcpTextContent,
  BUILD_AGENT_ID,
  PLAN_AGENT_ID,
  isPlanAgentId,
  extractAcpPromptText,
  getAcpSessionId,
  streamDaemonChatEvents,
  type DaemonChatStreamPayload,
  type DaemonClient,
} from '@sepilotd/api-client'
import { AutoDetectRpcFramer, type JsonRpcMessage } from '@sepilotd/api-client/node'
import { openChatStreamWithConnectTimeout } from '../utils/stream-connect.js'

export interface AcpProxyStreams {
  stdin: Readable
  stdout: Writable
}

export interface AcpProxyDeps {
  client: Pick<DaemonClient, 'chatStream'> & Partial<Pick<DaemonClient, 'respondApproval' | 'session' | 'createSession' | 'setSessionAgent'>>
}

const SESSION_MODES = [
  { id: BUILD_AGENT_ID, name: 'Build', description: 'Read, run and change files, asking before risky steps' },
  { id: PLAN_AGENT_ID, name: 'Plan', description: 'Read-only: explore and propose a plan without changing anything' },
] as const

function modeState(primaryAgentId: string | undefined) {
  return {
    currentModeId: isPlanAgentId(primaryAgentId) ? PLAN_AGENT_ID : BUILD_AGENT_ID,
    availableModes: SESSION_MODES.map((mode) => ({ ...mode })),
  }
}

const PERMISSION_OPTIONS = [
  { optionId: 'allow_once', name: 'Allow once', kind: 'allow_once', approved: true, scope: 'once' },
  { optionId: 'allow_session', name: 'Allow for this session', kind: 'allow_always', approved: true, scope: 'session' },
  { optionId: 'reject_once', name: 'Reject', kind: 'reject_once', approved: false, scope: 'once' },
] as const

export interface AcpProxyHandle {
  closed: Promise<void>
  stop(): void
}

type AcpSessionUpdate = Record<string, unknown>

type AcpToolKind = 'read' | 'edit' | 'delete' | 'move' | 'search' | 'execute' | 'think' | 'fetch' | 'other'

export function acpToolKind(toolName: string): AcpToolKind {
  if (/^(fs\.read|fs\.list|git\.(status|diff|log)|code\.|lsp)/.test(toolName)) return 'read'
  if (/^(fs\.(write|edit|append)|apply_patch|doc\.)/.test(toolName)) return 'edit'
  if (toolName === 'fs.move') return 'move'
  if (/^(fs\.(search|glob)|memory\.search|knowledge\.search|web\.search)/.test(toolName)) return 'search'
  if (/^(terminal\.|process\.|script\.)/.test(toolName)) return 'execute'
  if (/^(webfetch|browser\.)/.test(toolName)) return 'fetch'
  if (/^(todowrite|agent\.|subagent\.)/.test(toolName)) return 'think'
  return 'other'
}

const MAX_DIFF_BASE_BYTES = 256 * 1024

export function acpToolDiff(toolName: string, args: unknown, cwd: string | undefined): Array<Record<string, unknown>> {
  if (!args || typeof args !== 'object') return []
  const record = args as Record<string, unknown>
  const path = typeof record.path === 'string' ? record.path : ''
  if (!path) return []
  if (toolName === 'fs.edit' && typeof record.oldText === 'string' && typeof record.newText === 'string') {
    return [{ type: 'diff', path, oldText: record.oldText, newText: record.newText }]
  }
  if (toolName === 'fs.write' && typeof record.content === 'string') {
    return [{ type: 'diff', path, oldText: readDiffBase(path, cwd), newText: record.content }]
  }
  return []
}

function readDiffBase(path: string, cwd: string | undefined): string | null {
  if (!cwd) return null
  const absolute = resolvePath(cwd, path)
  const rel = relativePath(resolvePath(cwd), absolute)
  if (rel.startsWith('..') || isAbsolutePath(rel)) return null
  try {
    if (statSync(absolute).size > MAX_DIFF_BASE_BYTES) return null
    return readFileSync(absolute, 'utf8')
  } catch {
    return null
  }
}

export function acpToolLocations(args: unknown): Array<{ path: string; line?: number }> {
  if (!args || typeof args !== 'object') return []
  const record = args as Record<string, unknown>
  const paths = [record.path, record.file, record.filePath, record.from, record.to, record.source, record.destination]
    .filter((value): value is string => typeof value === 'string' && value.length > 0)
  const line = typeof record.line === 'number' ? record.line : typeof record.offset === 'number' ? record.offset : undefined
  return [...new Set(paths)].map((path, index) => (index === 0 && line !== undefined ? { path, line } : { path }))
}

function mapDaemonStreamPayload(payload: DaemonChatStreamPayload, cwd?: string): AcpSessionUpdate | null {
  if (!('type' in payload)) return null

  switch (payload.type) {
    case 'text_delta':
      return {
        sessionUpdate: 'agent_message_chunk',
        content: createAcpTextContent(payload.text ?? ''),
      }
    case 'message':
      return {
        sessionUpdate: 'agent_message_chunk',
        content: createAcpTextContent(payload.content ?? ''),
      }
    case 'thinking':
      return {
        sessionUpdate: 'agent_thought_chunk',
        content: createAcpTextContent(payload.content ?? ''),
      }
    case 'tool_call':
      return {
        sessionUpdate: 'tool_call',
        toolCallId: payload.toolCall?.id ?? 'tool',
        title: payload.toolCall?.name || 'tool',
        kind: acpToolKind(payload.toolCall?.name ?? ''),
        status: 'pending',
        content: acpToolDiff(payload.toolCall?.name ?? '', payload.toolCall?.arguments, cwd),
        locations: acpToolLocations(payload.toolCall?.arguments),
        rawInput: payload.toolCall?.arguments ?? {},
      }
    case 'tool_result':
      return {
        sessionUpdate: 'tool_call_update',
        toolCallId: payload.toolCallId,
        status: payload.status === 'success' ? 'completed' : 'failed',
        content: [{
          type: 'content',
          content: createAcpTextContent(payload.output ?? ''),
        }],
        rawOutput: { output: payload.output ?? '', status: payload.status },
      }
    case 'state_board': {
      const todos = (payload as { todos?: Array<{ content: string; status: string; owner?: string; waitingOn?: string[] }> }).todos
      if (!todos) return null
      return {
        sessionUpdate: 'plan',
        entries: todos
          .filter((todo) => todo.status !== 'cancelled')
          .map((todo) => ({
            content: [
              todo.content,
              ...(todo.owner ? [`(owner: ${todo.owner})`] : []),
              ...(todo.waitingOn?.length ? [`(waiting on: ${todo.waitingOn.join(', ')})`] : []),
            ].join(' '),
            priority: 'medium',
            status: todo.status === 'completed' ? 'completed' : todo.status === 'in_progress' ? 'in_progress' : 'pending',
          })),
      }
    }
    case 'error':
      throw new Error(payload.error?.message ?? 'daemon chat stream failed')
    default:
      return null
  }
}

export function runAcpProxy(deps: AcpProxyDeps, streams: AcpProxyStreams): AcpProxyHandle {
  const framer = new AutoDetectRpcFramer()
  const sessions = new Map<string, { cwd?: string }>()
  const active = new Map<string, AbortController>()
  const pendingClientRequests = new Map<string, (message: JsonRpcMessage) => void>()
  let nextClientRequestId = 0
  let stopped = false

  function requestClient(method: string, params: unknown, signal: AbortSignal): Promise<JsonRpcMessage | null> {
    const id = `sepilot-${++nextClientRequestId}`
    return new Promise((resolve) => {
      const finish = (message: JsonRpcMessage | null) => {
        pendingClientRequests.delete(id)
        signal.removeEventListener('abort', onAbort)
        resolve(message)
      }
      const onAbort = () => finish(null)
      if (signal.aborted) return finish(null)
      signal.addEventListener('abort', onAbort, { once: true })
      pendingClientRequests.set(id, finish)
      writeNotification({ jsonrpc: '2.0', id, method, params })
    })
  }

  async function askPermission(sessionId: string, payload: Extract<DaemonChatStreamPayload, { type: 'approval_request' }>, signal: AbortSignal): Promise<void> {
    const respond = deps.client.respondApproval
    if (!respond) return
    const reply = await requestClient('session/request_permission', {
      sessionId,
      toolCall: {
        toolCallId: payload.toolCall?.id ?? payload.requestId,
        title: payload.toolCall?.name ?? 'tool',
        status: 'pending',
        rawInput: payload.toolCall?.arguments ?? {},
      },
      options: PERMISSION_OPTIONS.map(({ optionId, name, kind }) => ({ optionId, name, kind })),
    }, signal)
    if (!reply || signal.aborted) return
    const outcome = (reply.result as { outcome?: { outcome?: string; optionId?: string } } | undefined)?.outcome
    const chosen = outcome?.outcome === 'selected'
      ? PERMISSION_OPTIONS.find((option) => option.optionId === outcome.optionId)
      : undefined
    await respond.call(deps.client, payload.requestId, chosen?.approved ?? false, {
      sessionId,
      scope: chosen?.scope ?? 'once',
    }).catch(() => {})
  }

  function writeNotification(message: JsonRpcMessage): void {
    if (stopped) return
    streams.stdout.write(framer.frame(message))
  }

  function emitSessionUpdate(sessionId: string, update: AcpSessionUpdate): void {
    writeNotification({
      jsonrpc: '2.0',
      method: 'session/update',
      params: { sessionId, update },
    })
  }

  async function replaySessionHistory(sessionId: string): Promise<string | undefined> {
    const detail = await deps.client.session!.call(deps.client, sessionId)
    for (const event of detail.events ?? []) {
      if (event.type === 'user_message' && event.content) {
        emitSessionUpdate(sessionId, { sessionUpdate: 'user_message_chunk', content: createAcpTextContent(event.content) })
      } else if (event.type === 'assistant_message' && event.content) {
        emitSessionUpdate(sessionId, { sessionUpdate: 'agent_message_chunk', content: createAcpTextContent(event.content) })
      }
    }
    return detail.primaryAgentId
  }

  async function sendPromptToDaemon(sessionId: string, content: string): Promise<'end_turn' | 'cancelled'> {
    const known = sessions.get(sessionId)
    const aborter = new AbortController()
    active.set(sessionId, aborter)
    try {
      const response = await openChatStreamWithConnectTimeout(
        deps.client.chatStream(content, known ? sessionId : undefined, known?.cwd ? { cwd: known.cwd } : undefined, { signal: aborter.signal }),
        { abort: (error) => aborter.abort(error) },
      )
      if (!response.ok) {
        throw new Error(`${response.status}: ${await response.text()}`)
      }
      let streamedText = false
      for await (const payload of streamDaemonChatEvents(response)) {
        if ('type' in payload && payload.type === 'text_delta') streamedText = true
        if ('type' in payload && payload.type === 'message' && streamedText) continue
        if ('type' in payload && payload.type === 'approval_request') {
          await askPermission(sessionId, payload, aborter.signal)
          continue
        }
        const update = mapDaemonStreamPayload(payload, known?.cwd)
        if (update) {
          emitSessionUpdate(sessionId, update)
        }
      }
      return 'end_turn'
    } catch (err) {
      if (aborter.signal.aborted) return 'cancelled'
      throw err
    } finally {
      if (active.get(sessionId) === aborter) active.delete(sessionId)
    }
  }

  async function dispatch(msg: JsonRpcMessage): Promise<JsonRpcMessage> {
    const base: JsonRpcMessage = { jsonrpc: '2.0', id: msg.id }
    switch (msg.method) {
      case 'initialize':
        return { ...base, result: createAcpInitializeResult({ loadSession: Boolean(deps.client.session) }) }
      case 'session/new':
      case 'newThread': {
        const rawCwd = (msg.params as { cwd?: unknown } | undefined)?.cwd
        const cwd = typeof rawCwd === 'string' && rawCwd ? rawCwd : undefined
        if (msg.method === 'session/new' && deps.client.createSession) {
          try {
            const created = await deps.client.createSession.call(deps.client, { title: 'Editor session', ...(cwd ? { cwd } : {}) })
            sessions.set(created.id, cwd ? { cwd } : {})
            return {
              ...base,
              result: { sessionId: created.id, ...(deps.client.setSessionAgent ? { modes: modeState(created.primaryAgentId) } : {}) },
            }
          } catch (err) {
            return { ...base, error: { code: -32603, message: `could not create a session: ${err instanceof Error ? err.message : String(err)}` } }
          }
        }
        const threadId = `acp-${randomUUID()}`
        sessions.set(threadId, cwd ? { cwd } : {})
        return msg.method === 'session/new'
          ? { ...base, result: { sessionId: threadId } }
          : { ...base, result: { threadId } }
      }
      case 'session/set_mode': {
        const params = msg.params as { sessionId?: unknown; modeId?: unknown } | undefined
        const sessionId = typeof params?.sessionId === 'string' ? params.sessionId : ''
        const modeId = typeof params?.modeId === 'string' ? params.modeId : ''
        if (!sessionId || !SESSION_MODES.some((mode) => mode.id === modeId)) {
          return { ...base, error: { code: -32602, message: `invalid params: modeId must be one of ${SESSION_MODES.map((mode) => mode.id).join(', ')}` } }
        }
        if (!deps.client.setSessionAgent) {
          return { ...base, error: { code: -32601, message: 'session modes are not available' } }
        }
        try {
          await deps.client.setSessionAgent.call(deps.client, sessionId, modeId)
        } catch (err) {
          return { ...base, error: { code: -32603, message: `could not switch mode: ${err instanceof Error ? err.message : String(err)}` } }
        }
        emitSessionUpdate(sessionId, { sessionUpdate: 'current_mode_update', currentModeId: modeId })
        return { ...base, result: {} }
      }
      case 'session/load':
      case 'session/resume': {
        const sessionId = getAcpSessionId(msg.params)
        if (!sessionId) {
          return { ...base, error: { code: -32602, message: 'invalid params: sessionId required' } }
        }
        const cwd = (msg.params as { cwd?: unknown } | undefined)?.cwd
        sessions.set(sessionId, typeof cwd === 'string' && cwd ? { cwd } : (sessions.get(sessionId) ?? {}))
        if (msg.method === 'session/load' && deps.client.session) {
          try {
            const primaryAgentId = await replaySessionHistory(sessionId)
            return { ...base, result: deps.client.setSessionAgent ? { modes: modeState(primaryAgentId) } : null }
          } catch (err) {
            return { ...base, error: { code: -32002, message: `session not found or unreadable: ${err instanceof Error ? err.message : String(err)}` } }
          }
        }
        return { ...base, result: msg.method === 'session/resume' ? {} : null }
      }
      case 'session/prompt':
      case 'sendMessage': {
        const sessionId = getAcpSessionId(msg.params)
        const content = extractAcpPromptText(msg.params)
        if (!sessionId || !content) {
          return {
            ...base,
            error: {
              code: -32602,
              message: msg.method === 'session/prompt'
                ? 'invalid params: sessionId + prompt required'
                : 'invalid params: threadId + content required',
            },
          }
        }
        try {
          const stopReason = await sendPromptToDaemon(sessionId, content)
          return msg.method === 'session/prompt'
            ? { ...base, result: { stopReason } }
            : { ...base, result: { accepted: true } }
        } catch (err) {
          return { ...base, error: { code: -32000, message: err instanceof Error ? err.message : String(err) } }
        }
      }
      case 'session/cancel':
      case 'cancelThread': {
        const sessionId = getAcpSessionId(msg.params)
        if (msg.method === 'session/cancel' && !sessionId) {
          return { ...base, error: { code: -32602, message: 'invalid params: sessionId required' } }
        }
        if (sessionId) active.get(sessionId)?.abort(new Error('acp-cancel'))
        return { ...base, result: { cancelled: true } }
      }
      default:
        return { ...base, error: { code: -32601, message: `method not found: ${String(msg.method)}` } }
    }
  }

  const onData = (chunk: Buffer): void => {
    if (stopped) return
    const messages = framer.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk))
    for (const msg of messages) {
      if (msg.method === undefined && msg.id !== undefined && pendingClientRequests.has(String(msg.id))) {
        pendingClientRequests.get(String(msg.id))!(msg)
        continue
      }
      const expectsResponse = Object.prototype.hasOwnProperty.call(msg, 'id')
      void dispatch(msg).then((response) => {
        if (stopped || !expectsResponse) return
        streams.stdout.write(framer.frame(response))
      })
    }
  }

  streams.stdin.on('data', onData)

  const closed = new Promise<void>((resolve) => {
    const finish = (): void => {
      stopped = true
      streams.stdin.off('data', onData)
      resolve()
    }
    streams.stdin.once('end', finish)
    streams.stdin.once('close', finish)
  })

  return {
    closed,
    stop() {
      stopped = true
      streams.stdin.off('data', onData)
    },
  }
}
