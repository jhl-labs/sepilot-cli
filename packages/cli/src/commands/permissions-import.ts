import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { stringify as stringifyYaml } from 'yaml'
import { output } from '../output/formatter.js'

export interface PolicyRuleFragment {
  mode?: 'autonomous' | 'supervised' | 'ask' | 'blocked'
  allow_patterns?: string[]
  deny_patterns?: string[]
  deny_paths?: string[]
  allow_hosts?: string[]
  deny_urls?: string[]
}

export interface PermissionImportPlan {
  tools: Record<string, PolicyRuleFragment>
  skipped: Array<{ rule: string; reason: string }>
}

const READ_ONLY_TOOLS: Record<string, string[]> = {
  Read: ['fs.read'],
  Glob: ['fs.glob'],
  Grep: ['fs.search'],
  LS: ['fs.list'],
  WebSearch: ['web.search'],
}

const TOOL_NAMES: Record<string, string[]> = {
  ...READ_ONLY_TOOLS,
  Bash: ['terminal.run'],
  Edit: ['fs.edit', 'fs.write', 'apply_patch'],
  MultiEdit: ['fs.edit', 'fs.write', 'apply_patch'],
  Write: ['fs.write'],
  WebFetch: ['webfetch'],
  TodoWrite: ['todowrite'],
}

type RuleKind = 'allow' | 'deny' | 'ask'

function parseRule(rule: string): { tool: string; spec?: string } | null {
  const match = /^\s*([A-Za-z0-9_]+)\s*(?:\((.*)\))?\s*$/.exec(rule)
  if (!match) return null
  return { tool: match[1]!, ...(match[2] !== undefined ? { spec: match[2].trim() } : {}) }
}

function commandGlob(spec: string): string {
  return spec.endsWith(':*') ? `${spec.slice(0, -2)}*` : spec
}

function pathGlob(spec: string): string {
  return spec.replace(/^\.\//, '')
}

function mcpToolName(tool: string): string | undefined {
  const match = /^mcp__([A-Za-z0-9_-]+?)__([A-Za-z0-9_.-]+)$/.exec(tool)
  return match ? `mcp.${match[1]}.${match[2]}` : undefined
}

export function planClaudePermissionImport(text: string): PermissionImportPlan {
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new Error('settings file is not valid JSON')
  }
  const permissions = (parsed as { permissions?: unknown } | null)?.permissions
  if (!permissions || typeof permissions !== 'object') throw new Error('settings file has no "permissions" object')

  const plan: PermissionImportPlan = { tools: {}, skipped: [] }
  const rule = (name: string) => (plan.tools[name] ??= {})
  const add = (name: string, key: 'allow_patterns' | 'deny_patterns' | 'deny_paths' | 'allow_hosts' | 'deny_urls', value: string) => {
    const list = (rule(name)[key] ??= [])
    if (!list.includes(value)) list.push(value)
  }
  const setMode = (name: string, mode: 'autonomous' | 'ask' | 'blocked') => {
    const current = rule(name).mode
    const order = { autonomous: 0, supervised: 1, ask: 2, blocked: 3 }
    if (!current || order[mode] > order[current]) rule(name).mode = mode
  }

  for (const kind of ['deny', 'ask', 'allow'] as const satisfies readonly RuleKind[]) {
    const entries = (permissions as Record<string, unknown>)[kind]
    if (entries === undefined) continue
    if (!Array.isArray(entries)) {
      plan.skipped.push({ rule: kind, reason: 'expected a list of rules' })
      continue
    }
    for (const entry of entries) {
      const text = typeof entry === 'string' ? entry : ''
      const parsedRule = text ? parseRule(text) : null
      const skip = (reason: string) => plan.skipped.push({ rule: `${kind}: ${text || JSON.stringify(entry)}`, reason })
      if (!parsedRule) {
        skip('not a Tool or Tool(spec) rule')
        continue
      }
      const mcp = mcpToolName(parsedRule.tool)
      const names = mcp ? [mcp] : TOOL_NAMES[parsedRule.tool]
      if (!names) {
        skip(`no sepilot tool for ${parsedRule.tool}`)
        continue
      }
      const spec = parsedRule.spec
      if (spec === undefined || spec === '' || spec === '*') {
        if (kind === 'deny') names.forEach((name) => setMode(name, 'blocked'))
        else if (kind === 'ask') names.forEach((name) => setMode(name, 'ask'))
        else if (mcp || READ_ONLY_TOOLS[parsedRule.tool]) names.forEach((name) => setMode(name, 'autonomous'))
        else skip(`would let ${parsedRule.tool} run anything without asking; set its mode in policies.yaml yourself if you mean it`)
        continue
      }
      if (parsedRule.tool === 'Bash') {
        if (kind === 'allow') add('terminal.run', 'allow_patterns', commandGlob(spec))
        else if (kind === 'deny') add('terminal.run', 'deny_patterns', commandGlob(spec))
        else skip('sepilot cannot ask for some commands only; the tool\'s mode decides')
        continue
      }
      if (parsedRule.tool === 'WebFetch' && spec.startsWith('domain:')) {
        const host = spec.slice('domain:'.length).trim()
        if (kind === 'allow') add('webfetch', 'allow_hosts', host)
        else if (kind === 'deny') add('webfetch', 'deny_urls', `*://${host}/*`)
        else skip('sepilot cannot ask for some hosts only; the tool\'s mode decides')
        continue
      }
      if (['Read', 'Edit', 'MultiEdit', 'Write'].includes(parsedRule.tool) && kind === 'deny') {
        names.forEach((name) => add(name, 'deny_paths', pathGlob(spec)))
        continue
      }
      skip(kind === 'deny'
        ? `scoped deny for ${parsedRule.tool} has no sepilot equivalent`
        : `scoped ${kind} for ${parsedRule.tool} has no sepilot equivalent; sepilot asks by default`)
    }
  }
  for (const fragment of Object.values(plan.tools)) fragment.mode ??= 'supervised'
  return plan
}

export function renderPolicyToolsYaml(tools: PermissionImportPlan['tools']): string {
  return stringifyYaml({ tools })
}

export async function permissionsImportClaudeCommand(file: string | undefined): Promise<void> {
  const path = resolve(file ?? '.claude/settings.json')
  const plan = planClaudePermissionImport(await readFile(path, 'utf-8'))
  const yaml = Object.keys(plan.tools).length > 0 ? renderPolicyToolsYaml(plan.tools) : ''
  output({ file: path, tools: plan.tools, skipped: plan.skipped, yaml }, (result) => {
    const lines = [`Converted permission rules for ${Object.keys(result.tools).length} tool(s) from ${result.file}. Nothing was written.`]
    if (result.yaml) {
      lines.push(
        'Review and merge into the tools: section of your daemon policies.yaml (sepilot policy shows the active one):',
        '',
        result.yaml.trimEnd(),
        '',
        'allow_patterns run without a prompt under prompting autonomies; deny_patterns and deny_paths always block.',
      )
    }
    if (result.skipped.length > 0) {
      lines.push('Skipped:', ...result.skipped.map((entry) => `  ${entry.rule}: ${entry.reason}`))
    }
    return lines.join('\n')
  })
}
