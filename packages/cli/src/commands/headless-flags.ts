import type { DaemonSessionMeta, DaemonToolCatalogEntry } from '@sepilotd/api-client'

export function parseToolList(value: string | readonly string[] | undefined): string[] {
  const raw = Array.isArray(value) ? value : value === undefined ? [] : [value]
  return [...new Set(raw.flatMap((entry) => entry.split(/[\s,]+/)).map((entry) => entry.trim()).filter(Boolean))]
}

export function toolMatchesPattern(name: string, pattern: string): boolean {
  if (pattern === '*') return true
  if (pattern.endsWith('*')) return name.startsWith(pattern.slice(0, -1))
  return name === pattern
}

export class HeadlessToolFilterError extends Error {}

export interface HeadlessToolSelection {
  toolNames?: string[]
  deniedToolNames?: string[]
}

export function resolveHeadlessToolNames(input: {
  allowed: readonly string[]
  disallowed: readonly string[]
  catalog: readonly DaemonToolCatalogEntry[]
}): HeadlessToolSelection | undefined {
  if (input.allowed.length === 0 && input.disallowed.length === 0) return undefined
  const enabled = input.catalog.filter((tool) => tool.enabled).map((tool) => tool.name)
  if (input.allowed.length === 0) {
    const denied = new Set<string>()
    for (const pattern of input.disallowed) {
      if (!pattern.endsWith('*')) {
        denied.add(pattern)
        continue
      }
      for (const name of enabled) if (toolMatchesPattern(name, pattern)) denied.add(name)
    }
    return { deniedToolNames: [...denied] }
  }
  let selected: string[]
  if (input.allowed.length > 0) {
    selected = []
    for (const pattern of input.allowed) {
      if (!pattern.endsWith('*')) {
        selected.push(pattern)
        continue
      }
      const matches = enabled.filter((name) => toolMatchesPattern(name, pattern))
      if (matches.length === 0) throw new HeadlessToolFilterError(`--allowed-tools pattern '${pattern}' matches no enabled tool`)
      selected.push(...matches)
    }
  } else {
    selected = enabled
  }
  const remaining = [...new Set(selected)].filter(
    (name) => !input.disallowed.some((pattern) => toolMatchesPattern(name, pattern)),
  )
  return { toolNames: remaining }
}

export function pickContinueSession(
  sessions: readonly DaemonSessionMeta[],
  cwd: string,
): DaemonSessionMeta | undefined {
  return sessions
    .filter((session) => session.cwd === cwd)
    .sort((left, right) => Date.parse(right.updatedAt) - Date.parse(left.updatedAt))[0]
}

export type HeadlessPermissionMode = 'default' | 'plan' | 'acceptEdits'

export function parsePermissionMode(value: string | undefined): HeadlessPermissionMode | undefined {
  if (value === undefined) return undefined
  if (value === 'default' || value === 'plan' || value === 'acceptEdits') return value
  if (value === 'bypassPermissions') {
    throw new Error('--permission-mode bypassPermissions is not supported. Use --autonomy autonomous to run without approvals.')
  }
  throw new Error(`Unsupported --permission-mode: ${value}. Use default, plan or acceptEdits.`)
}
