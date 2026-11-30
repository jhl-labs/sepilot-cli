import { lookup as dnsLookup } from 'node:dns/promises'
import { existsSync, unlinkSync } from 'node:fs'
import { createConnection, createServer, isIP, type Server, type Socket } from 'node:net'

export type AppNetworkPolicy =
  | { mode: 'on' }
  | { mode: 'off' }
  | { mode: 'allow'; rules: EgressRule[] }

export interface EgressRule {
  host: string
  port?: number
}

const DEFAULT_PORTS = new Set([80, 443])
const MAX_HEADER_BYTES = 16 * 1024
const CONNECT_TIMEOUT_MS = 15_000

function parseRule(raw: string): EgressRule | null {
  let text = raw.trim().toLowerCase()
  if (!text) return null
  let port: number | undefined
  const bracketed = /^\[([0-9a-f:.]+)\](?::(\d+))?$/.exec(text)
  if (bracketed) {
    text = bracketed[1]!
    if (bracketed[2]) port = Number(bracketed[2])
  } else if (isIP(text) !== 6) {
    const withPort = /^(.+):(\d+)$/.exec(text)
    if (withPort) {
      text = withPort[1]!
      port = Number(withPort[2])
    }
  }
  if (port !== undefined && (!Number.isInteger(port) || port < 1 || port > 65_535)) return null
  if (isIP(text)) return { host: text, ...(port ? { port } : {}) }
  const wildcard = text.startsWith('*.')
  const name = wildcard ? text.slice(2) : text
  if (!/^[a-z0-9-]+(\.[a-z0-9-]+)+$/.test(name)) return null
  return { host: wildcard ? `*.${name}` : name, ...(port ? { port } : {}) }
}

export function parseAppNetworkPolicy(value: string | undefined): AppNetworkPolicy {
  const text = value?.trim() ?? ''
  const allow = /^allow\s*:(.*)$/is.exec(text)
  if (allow) {
    const rules = allow[1]!.split(',').map(parseRule).filter((rule): rule is EgressRule => rule !== null)
    return rules.length > 0 ? { mode: 'allow', rules } : { mode: 'off' }
  }
  const normalized = text.toLowerCase()
  return normalized === 'off' || normalized === 'none' || normalized === 'false' || normalized === '0'
    ? { mode: 'off' }
    : { mode: 'on' }
}

export function matchEgressRule(rules: readonly EgressRule[], host: string, port: number): EgressRule | null {
  const name = host.trim().toLowerCase().replace(/\.$/, '').replace(/^\[(.*)\]$/, '$1')
  for (const rule of rules) {
    if (rule.port !== undefined ? rule.port !== port : !DEFAULT_PORTS.has(port)) continue
    if (rule.host.startsWith('*.')) {
      const suffix = rule.host.slice(1)
      if (name.endsWith(suffix) && name.length > suffix.length) return rule
    } else if (name === rule.host) {
      return rule
    }
  }
  return null
}

function ipv4Parts(ip: string): number[] | null {
  const parts = ip.split('.').map(Number)
  return parts.length === 4 && parts.every((part) => Number.isInteger(part) && part >= 0 && part <= 255) ? parts : null
}

export function isPublicAddress(ip: string): boolean {
  const mapped = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/i.exec(ip)
  const v4 = ipv4Parts(mapped ? mapped[1]! : ip)
  if (v4) {
    const [a, b] = v4 as [number, number, number, number]
    if (a === 0 || a === 10 || a === 127 || a >= 224) return false
    if (a === 100 && b >= 64 && b <= 127) return false
    if (a === 169 && b === 254) return false
    if (a === 172 && b >= 16 && b <= 31) return false
    if (a === 192 && b === 168) return false
    if (a === 192 && b === 0 && v4[2] === 0) return false
    if (a === 198 && (b === 18 || b === 19)) return false
    return true
  }
  if (isIP(ip) !== 6) return false
  const lower = ip.toLowerCase()
  if (lower === '::' || lower === '::1') return false
  if (/^f[cd]/.test(lower)) return false
  if (/^fe[89ab]/.test(lower)) return false
  if (/^ff/.test(lower)) return false
  return true
}

export type EgressLookup = (host: string) => Promise<string[]>

const defaultLookup: EgressLookup = async (host) =>
  (await dnsLookup(host, { all: true, verbatim: true })).map((entry) => entry.address)

export async function resolveEgress(
  rules: readonly EgressRule[],
  host: string,
  port: number,
  lookup: EgressLookup = defaultLookup,
): Promise<{ ok: true; address: string } | { ok: false; reason: string }> {
  const rule = matchEgressRule(rules, host, port)
  if (!rule) return { ok: false, reason: `${host}:${port} is not on the allow list` }
  if (isIP(rule.host)) return { ok: true, address: rule.host }
  let addresses: string[]
  try {
    addresses = await lookup(host)
  } catch {
    return { ok: false, reason: `${host} could not be resolved` }
  }
  const address = addresses.find(isPublicAddress)
  return address
    ? { ok: true, address }
    : { ok: false, reason: `${host} resolves only to non-public addresses` }
}

function reply(socket: Socket, status: string, message: string): void {
  socket.end(`HTTP/1.1 ${status}\r\nContent-Type: text/plain\r\nConnection: close\r\nContent-Length: ${Buffer.byteLength(message)}\r\n\r\n${message}`)
}

function targetOf(method: string, uri: string): { host: string; port: number } | null {
  if (method === 'CONNECT') {
    const match = /^(\[[^\]]+\]|[^:]+):(\d+)$/.exec(uri)
    return match ? { host: match[1]!.replace(/^\[(.*)\]$/, '$1'), port: Number(match[2]) } : null
  }
  try {
    const url = new URL(uri)
    if (url.protocol !== 'http:') return null
    return { host: url.hostname.replace(/^\[(.*)\]$/, '$1'), port: url.port ? Number(url.port) : 80 }
  } catch {
    return null
  }
}

export interface EgressProxy {
  readonly socketPath: string
  close(): void
}

export async function startEgressProxy(
  socketPath: string,
  rules: readonly EgressRule[],
  options: { lookup?: EgressLookup; onDecision?: (host: string, port: number, allowed: boolean, reason?: string) => void } = {},
): Promise<EgressProxy> {
  const sockets = new Set<Socket>()
  const server: Server = createServer((client) => {
    sockets.add(client)
    client.on('close', () => sockets.delete(client))
    client.on('error', () => client.destroy())
    let head = Buffer.alloc(0)
    const onData = (chunk: Buffer): void => {
      head = Buffer.concat([head, chunk])
      const end = head.indexOf('\r\n\r\n')
      if (end < 0) {
        if (head.length > MAX_HEADER_BYTES) reply(client, '431 Request Header Fields Too Large', 'Request head too large')
        return
      }
      client.off('data', onData)
      client.pause()
      const [method = '', uri = ''] = head.subarray(0, head.indexOf('\r\n')).toString('latin1').split(' ')
      const target = targetOf(method.toUpperCase(), uri)
      if (!target) {
        reply(client, '400 Bad Request', 'Only CONNECT and absolute http:// requests are proxied')
        return
      }
      void resolveEgress(rules, target.host, target.port, options.lookup).then((decision) => {
        options.onDecision?.(target.host, target.port, decision.ok, decision.ok ? undefined : decision.reason)
        if (!decision.ok) {
          reply(client, '403 Forbidden', `Blocked by the agent computer's network allow list: ${decision.reason}`)
          return
        }
        const upstream = createConnection({ host: decision.address, port: target.port })
        sockets.add(upstream)
        upstream.setTimeout(CONNECT_TIMEOUT_MS, () => upstream.destroy(new Error('connect timeout')))
        upstream.once('connect', () => {
          upstream.setTimeout(0)
          if (method.toUpperCase() === 'CONNECT') {
            client.write('HTTP/1.1 200 Connection Established\r\n\r\n')
            const rest = head.subarray(end + 4)
            if (rest.length) upstream.write(rest)
          } else {
            upstream.write(head)
          }
          client.pipe(upstream)
          upstream.pipe(client)
          client.resume()
        })
        upstream.on('error', () => {
          if (!client.destroyed) reply(client, '502 Bad Gateway', `Could not reach ${target.host}:${target.port}`)
        })
        upstream.on('close', () => {
          sockets.delete(upstream)
          client.end()
        })
        client.on('close', () => upstream.destroy())
      })
    }
    client.on('data', onData)
  })
  if (existsSync(socketPath)) unlinkSync(socketPath)
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject)
    server.listen(socketPath, () => {
      server.off('error', reject)
      resolve()
    })
  })
  server.unref()
  return {
    socketPath,
    close() {
      for (const socket of sockets) socket.destroy()
      server.close()
      try {
        unlinkSync(socketPath)
      } catch {
      }
    },
  }
}

export const SANDBOX_PROXY_PORT = 3128

export const SANDBOX_PROXY_FORWARDER = [
  'import socket, sys, threading',
  'path = sys.argv[1]',
  'listener = socket.socket()',
  'listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)',
  `listener.bind(("127.0.0.1", ${SANDBOX_PROXY_PORT}))`,
  'listener.listen(64)',
  'def pump(source, sink):',
  '    try:',
  '        while True:',
  '            data = source.recv(65536)',
  '            if not data:',
  '                break',
  '            sink.sendall(data)',
  '    except OSError:',
  '        pass',
  '    for end in (source, sink):',
  '        try:',
  '            end.shutdown(socket.SHUT_RDWR)',
  '        except OSError:',
  '            pass',
  'def serve(client):',
  '    upstream = socket.socket(socket.AF_UNIX)',
  '    try:',
  '        upstream.connect(path)',
  '    except OSError:',
  '        client.close()',
  '        return',
  '    threading.Thread(target=pump, args=(client, upstream), daemon=True).start()',
  '    pump(upstream, client)',
  'while True:',
  '    connection, _ = listener.accept()',
  '    threading.Thread(target=serve, args=(connection,), daemon=True).start()',
].join('\n')
