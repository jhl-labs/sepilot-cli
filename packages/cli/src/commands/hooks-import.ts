import { stringify } from 'yaml'

export interface ConvertedCommandHook {
  enabled: false
  event: string
  toolMatcher?: string
  command: string
  timeoutMs?: number
}

export interface HookImportPlan {
  hooks: ConvertedCommandHook[]
  skipped: Array<{ source: string; reason: string }>
}

const EVENT_MAP: Record<string, string> = {
  PreToolUse: 'pre:tool:execute',
  PostToolUse: 'post:tool:execute',
  UserPromptSubmit: 'pre:user:prompt',
  PreCompact: 'pre:context:compact',
  SubagentStop: 'post:subagent:stop',
  Stop: 'post:agent:run',
}

const TOOL_MAP: Record<string, string> = {
  Bash: 'terminal\\.run',
  Read: 'fs\\.read',
  Write: 'fs\\.write',
  Edit: 'fs\\.(edit|write)|apply_patch',
  MultiEdit: 'fs\\.(edit|write)|apply_patch',
  Glob: 'fs\\.glob',
  Grep: 'fs\\.search',
  WebFetch: 'webfetch',
  WebSearch: 'web\\.search',
  Task: 'subagent\\..*',
  TodoWrite: 'todowrite',
  LS: 'fs\\.list',
}

const escapeRegex = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

function translateMcpMatcher(name: string): string | undefined {
  const match = /^mcp__([A-Za-z0-9_-]+?)(?:__(.+))?$/.exec(name)
  if (!match) return undefined
  const server = escapeRegex(match[1]!)
  const tool = match[2]
  if (!tool || tool === '*' || tool === '.*') return `mcp\\.${server}\\..*`
  if (!/^[A-Za-z0-9_.-]+$/.test(tool)) return undefined
  return `mcp\\.${server}\\.${escapeRegex(tool)}`
}

function translateToolName(name: string): string | undefined {
  return TOOL_MAP[name] ?? translateMcpMatcher(name)
}

const TOOL_EVENTS = new Set(['PreToolUse', 'PostToolUse'])
const MAX_TIMEOUT_MS = 60_000

function translateMatcher(matcher: string): { regex?: string; unknown?: string[] } {
  const trimmed = matcher.trim()
  if (!trimmed || trimmed === '*') return {}
  const names = trimmed.split('|').map((name) => name.trim()).filter(Boolean)
  const unknown = names.filter((name) => !translateToolName(name))
  if (unknown.length > 0) return { unknown }
  return { regex: `^(${names.map((name) => translateToolName(name)).join('|')})$` }
}

export function planClaudeHookImport(text: string): HookImportPlan {
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new Error('Claude settings file is not valid JSON.')
  }
  const hooks = parsed && typeof parsed === 'object' && !Array.isArray(parsed)
    ? (parsed as { hooks?: unknown }).hooks
    : undefined
  if (!hooks || typeof hooks !== 'object' || Array.isArray(hooks)) {
    throw new Error('Claude settings file has no "hooks" object.')
  }

  const plan: HookImportPlan = { hooks: [], skipped: [] }
  for (const [claudeEvent, groups] of Object.entries(hooks as Record<string, unknown>)) {
    const event = EVENT_MAP[claudeEvent]
    if (!event) {
      plan.skipped.push({ source: claudeEvent, reason: 'no matching sepilot hook event' })
      continue
    }
    if (!Array.isArray(groups)) {
      plan.skipped.push({ source: claudeEvent, reason: 'expected an array of matcher groups' })
      continue
    }
    groups.forEach((group, groupIndex) => {
      const source = `${claudeEvent}[${groupIndex}]`
      if (!group || typeof group !== 'object') {
        plan.skipped.push({ source, reason: 'matcher group is not an object' })
        return
      }
      const { matcher, hooks: entries } = group as { matcher?: unknown; hooks?: unknown }
      const translated = TOOL_EVENTS.has(claudeEvent) && typeof matcher === 'string'
        ? translateMatcher(matcher)
        : {}
      if (translated.unknown) {
        plan.skipped.push({ source, reason: `no sepilot tool for matcher ${translated.unknown.join(', ')}` })
        return
      }
      if (!Array.isArray(entries)) {
        plan.skipped.push({ source, reason: 'matcher group has no hooks array' })
        return
      }
      for (const entry of entries) {
        const { type, command, timeout } = (entry ?? {}) as { type?: unknown; command?: unknown; timeout?: unknown }
        if (type !== 'command' || typeof command !== 'string' || !command.trim()) {
          plan.skipped.push({ source, reason: 'only command hooks with a command string are supported' })
          continue
        }
        plan.hooks.push({
          enabled: false,
          event,
          ...(translated.regex ? { toolMatcher: translated.regex } : {}),
          command: command.trim(),
          ...(typeof timeout === 'number' && timeout > 0
            ? { timeoutMs: Math.min(MAX_TIMEOUT_MS, Math.max(100, Math.round(timeout * 1000))) }
            : {}),
        })
      }
    })
  }
  return plan
}

export function renderCommandHooksYaml(hooks: readonly ConvertedCommandHook[]): string {
  return stringify({ hooks: { commandHooks: hooks } })
}
