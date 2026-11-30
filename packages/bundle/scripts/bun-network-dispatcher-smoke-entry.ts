import assert from 'node:assert/strict'
import { EventEmitter, once } from 'node:events'
import { createServer, request as httpRequest, type IncomingMessage } from 'node:http'
import { DEFAULT_NETWORK_CONFIG } from '../../daemon/src/config/schema.ts'
import {
  closeProviderHttpDispatcher,
  configureProviderNetworkBlocked,
} from '../../daemon/src/providers/http-timeout.ts'

const EXPECTED_REASON = 'BUN_COMPILED_DISPATCHER_SMOKE'

function errorChainContainsBlockedReason(error: unknown): boolean {
  const visited = new Set<unknown>()
  let current = error
  while (current && !visited.has(current)) {
    visited.add(current)
    if (
      current instanceof Error
      && (
        current.message.includes(EXPECTED_REASON)
        || (current as Error & { code?: unknown }).code === 'NETWORK_EGRESS_BLOCKED'
      )
    ) {
      return true
    }
    current = typeof current === 'object' && current !== null && 'cause' in current
      ? (current as { cause?: unknown }).cause
      : undefined
  }
  return false
}

function describeErrorChain(error: unknown): string {
  const parts: string[] = []
  const visited = new Set<unknown>()
  let current = error
  while (current && !visited.has(current)) {
    visited.add(current)
    if (current instanceof Error) {
      parts.push(
        `${current.name}:${(current as Error & { code?: unknown }).code ?? ''}:${current.message}`,
      )
    } else {
      parts.push(String(current))
    }
    current = typeof current === 'object' && current !== null && 'cause' in current
      ? (current as { cause?: unknown }).cause
      : undefined
  }
  return parts.join(' <- ')
}

configureProviderNetworkBlocked(DEFAULT_NETWORK_CONFIG, EXPECTED_REASON)

let blockedByConfiguredDispatcher = false
let fetchError: unknown
try {
  await globalThis.fetch('http://127.0.0.1:65534/bun-dispatcher-smoke')
} catch (error) {
  fetchError = error
  blockedByConfiguredDispatcher = errorChainContainsBlockedReason(error)
} finally {
  await closeProviderHttpDispatcher()
}

if (!blockedByConfiguredDispatcher) {
  throw new Error(
    'Bun compiled fetch bypassed the npm Undici dispatcher; release network policy is unsafe. '
      + `Observed: ${describeErrorChain(fetchError)}`,
  )
}

process.stdout.write('BUN_NETWORK_DISPATCHER_OK\n')

const POST_BODY = '{"message":"probe"}'
const SSE_FRAME = 'event: ready\ndata: {}\n\n'

async function readPostEvent(port: number, disconnect: boolean, signal: AbortSignal): Promise<void> {
  const request = httpRequest({
    hostname: '127.0.0.1', port, method: 'POST', agent: false, signal,
    headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(POST_BODY) },
  })
  request.on('error', () => {})
  try {
    const responding = once(request, 'response', { signal })
    request.end(POST_BODY)
    const [response] = await responding as [IncomingMessage]
    assert.equal(response.statusCode, 200)
    response.setEncoding('utf8')
    let body = ''
    for await (const chunk of response) {
      body += chunk
      if (disconnect && body === SSE_FRAME) return
    }
    assert.equal(disconnect, false, 'stream ended before the client disconnected')
    assert.equal(body, SSE_FRAME)
  } finally {
    request.destroy()
  }
}

async function verifyPostStreamClose(disconnect: boolean): Promise<void> {
  const events = new EventEmitter()
  const server = createServer((request, response) => {
    let body = ''
    request.setEncoding('utf8')
    request.on('data', chunk => { body += chunk })
    request.once('end', () => {
      if (request.method !== 'POST' || body !== POST_BODY) {
        response.writeHead(400).end()
        return
      }
      response.once('close', () => events.emit('close', !response.writableEnded && !response.writableFinished))
      response.writeHead(200, { 'Content-Type': 'text/event-stream' })
      if (disconnect) response.write(SSE_FRAME)
      else response.end(SSE_FRAME)
    })
  })
  const signal = AbortSignal.timeout(5000)
  const scenario = disconnect ? 'client disconnected' : 'response completed'
  try {
    const listening = once(server, 'listening', { signal })
    server.listen(0, '127.0.0.1')
    await listening
    const address = server.address()
    assert.ok(address && typeof address !== 'string')
    const [[closedBeforeEnd]] = await Promise.all([
      once(events, 'close', { signal }),
      readPostEvent(address.port, disconnect, signal),
    ])
    assert.equal(closedBeforeEnd, disconnect)
  } catch (error) {
    throw new Error(`Bun compiled POST SSE did not report the correct response close when the ${scenario}`, { cause: error })
  } finally {
    server.close()
    server.closeAllConnections()
  }
}

await verifyPostStreamClose(true)
await verifyPostStreamClose(false)
process.stdout.write('BUN_POST_SSE_DISCONNECT_OK\n')
