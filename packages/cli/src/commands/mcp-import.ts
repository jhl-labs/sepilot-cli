export type McpImportTransport = 'stdio' | 'http' | 'sse'

export type McpImportServer =
  | { name: string; transport: 'stdio'; command: string; args: string[]; env: Record<string, string> }
  | { name: string; transport: 'http' | 'sse'; url: string; headers: Record<string, string> }

export interface McpImportPlan {
  servers: McpImportServer[]
  skipped: Array<{ name: string; reason: string }>
}

const SERVER_NAME = /^[a-z0-9][a-z0-9-_.]*$/i
const ENV_REFERENCE = /\$\{[^}]*\}/

function stringRecord(value: unknown): Record<string, string> | null {
  if (value === undefined) return {}
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const entries = Object.entries(value as Record<string, unknown>)
  if (entries.some(([, item]) => typeof item !== 'string')) return null
  return Object.fromEntries(entries) as Record<string, string>
}

function hasEnvReference(values: readonly string[]): boolean {
  return values.some((value) => ENV_REFERENCE.test(value))
}

export function planMcpImport(text: string): McpImportPlan {
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new Error('MCP import file is not valid JSON.')
  }
  const servers = parsed && typeof parsed === 'object' && !Array.isArray(parsed)
    ? (parsed as { mcpServers?: unknown }).mcpServers
    : undefined
  if (!servers || typeof servers !== 'object' || Array.isArray(servers)) {
    throw new Error('MCP import file has no "mcpServers" object.')
  }

  const plan: McpImportPlan = { servers: [], skipped: [] }
  for (const [name, raw] of Object.entries(servers as Record<string, unknown>)) {
    const skip = (reason: string) => plan.skipped.push({ name, reason })
    if (!SERVER_NAME.test(name)) { skip('invalid server name'); continue }
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) { skip('server entry is not an object'); continue }
    const entry = raw as Record<string, unknown>
    const type = typeof entry.type === 'string' ? entry.type : undefined
    const transport: McpImportTransport | undefined = type === 'http' || type === 'streamable-http'
      ? 'http'
      : type === 'sse'
        ? 'sse'
        : type === undefined || type === 'stdio'
          ? (typeof entry.url === 'string' && typeof entry.command !== 'string' ? 'http' : 'stdio')
          : undefined
    if (!transport) { skip(`unsupported transport "${type}"`); continue }

    if (transport === 'stdio') {
      const command = typeof entry.command === 'string' ? entry.command.trim() : ''
      const args = Array.isArray(entry.args) && entry.args.every((arg) => typeof arg === 'string')
        ? entry.args as string[]
        : entry.args === undefined ? [] : null
      const env = stringRecord(entry.env)
      if (!command) { skip('stdio server has no command'); continue }
      if (!args) { skip('args must be an array of strings'); continue }
      if (!env) { skip('env must map names to strings'); continue }
      if (hasEnvReference([command, ...args, ...Object.values(env)])) {
        skip('uses ${VAR} references; store the value as a daemon secret and use {secret.NAME}')
        continue
      }
      plan.servers.push({ name, transport, command, args, env })
      continue
    }

    const url = typeof entry.url === 'string' ? entry.url.trim() : ''
    const headers = stringRecord(entry.headers)
    if (!url) { skip(`${transport} server has no url`); continue }
    if (!headers) { skip('headers must map names to strings'); continue }
    if (hasEnvReference([url, ...Object.values(headers)])) {
      skip('uses ${VAR} references; store the value as a daemon secret and use {secret.NAME}')
      continue
    }
    plan.servers.push({ name, transport, url, headers })
  }
  return plan
}

export function describeMcpImportServer(server: McpImportServer): string {
  if (server.transport === 'stdio') {
    const envKeys = Object.keys(server.env)
    return `${server.name} (stdio): ${[server.command, ...server.args].join(' ')}`
      + (envKeys.length > 0 ? ` [env: ${envKeys.join(', ')}]` : '')
  }
  const headerKeys = Object.keys(server.headers)
  return `${server.name} (${server.transport}): ${server.url}`
    + (headerKeys.length > 0 ? ` [headers: ${headerKeys.join(', ')}]` : '')
}
