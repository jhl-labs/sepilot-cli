import { readFile, readdir, stat } from 'node:fs/promises'
import { basename, join } from 'node:path'
import type { DaemonUserAgentInput, DaemonUserCommandInput } from '@sepilotd/api-client'
import { parse as parseYaml, stringify as stringifyYaml } from 'yaml'

export interface PluginImportNote {
  source: string
  message: string
}

export interface ClaudePluginImportPlan {
  pluginName: string
  commands: DaemonUserCommandInput[]
  agents: DaemonUserAgentInput[]
  dropped: PluginImportNote[]
  skipped: PluginImportNote[]
  related: PluginImportNote[]
  restrictedAgents: RestrictedAgentFile[]
}

export interface RestrictedAgentFile {
  source: string
  id: string
  fileName: string
  restrictions: string[]
  content: string
}

const ITEM_ID = /^[a-z0-9][a-z0-9-_.]*$/i
const FRONTMATTER = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/
const DROPPED_KEYS: Record<'commands' | 'agents', readonly string[]> = {
  commands: ['model', 'allowed-tools', 'argument-hint'],
  agents: ['model', 'color'],
}
const RESTRICTING_AGENT_KEYS = [
  'tools',
  'allowed_tools',
  'disallowedTools',
  'denied_tools',
  'hooks',
  'permissionMode',
  'permissions',
  'mcpServers',
  'sandbox',
  'isolation',
] as const

async function exists(path: string): Promise<boolean> {
  try {
    await stat(path)
    return true
  } catch {
    return false
  }
}

async function markdownFiles(dir: string): Promise<{ files: string[]; nested: string[] }> {
  let entries
  try {
    entries = await readdir(dir, { withFileTypes: true })
  } catch {
    return { files: [], nested: [] }
  }
  const sorted = entries.sort((a, b) => a.name.localeCompare(b.name))
  return {
    files: sorted.filter((entry) => entry.isFile() && entry.name.endsWith('.md')).map((entry) => join(dir, entry.name)),
    nested: sorted.filter((entry) => entry.isDirectory()).map((entry) => join(dir, entry.name)),
  }
}

export function splitFrontmatter(content: string): { frontmatter: Record<string, unknown>; body: string } {
  const match = FRONTMATTER.exec(content)
  if (!match) return { frontmatter: {}, body: content.trim() }
  const parsed: unknown = parseYaml(match[1] ?? '')
  const frontmatter = parsed && typeof parsed === 'object' && !Array.isArray(parsed)
    ? parsed as Record<string, unknown>
    : {}
  return { frontmatter, body: (match[2] ?? '').trim() }
}

function restrictedAgentFile(
  source: string,
  id: string,
  restrictions: readonly string[],
  parsed: { frontmatter: Record<string, unknown>; body: string },
): RestrictedAgentFile {
  const frontmatter: Record<string, unknown> = { ...parsed.frontmatter, name: id }
  for (const key of DROPPED_KEYS.agents) delete frontmatter[key]
  return {
    source,
    id,
    fileName: `${id}.md`,
    restrictions: [...restrictions],
    content: `---\n${stringifyYaml(frontmatter)}---\n\n${parsed.body}\n`,
  }
}

async function readPluginName(root: string): Promise<string> {
  try {
    const manifest = JSON.parse(await readFile(join(root, '.claude-plugin', 'plugin.json'), 'utf-8')) as { name?: unknown }
    if (typeof manifest.name === 'string' && manifest.name.trim()) return manifest.name.trim()
  } catch {
  }
  return basename(root)
}

export async function planClaudePluginImport(
  root: string,
  options: { prefix?: string } = {},
): Promise<ClaudePluginImportPlan> {
  const plan: ClaudePluginImportPlan = {
    pluginName: await readPluginName(root),
    commands: [],
    agents: [],
    dropped: [],
    skipped: [],
    related: [],
    restrictedAgents: [],
  }
  const prefix = options.prefix ? `${options.prefix}-` : ''

  const readItem = async (kind: 'commands' | 'agents', file: string) => {
    const source = `${kind}/${basename(file)}`
    let parsed
    try {
      parsed = splitFrontmatter(await readFile(file, 'utf-8'))
    } catch {
      plan.skipped.push({ source, message: 'frontmatter is not valid YAML' })
      return null
    }
    const name = kind === 'agents' && typeof parsed.frontmatter.name === 'string'
      ? parsed.frontmatter.name.trim()
      : basename(file, '.md')
    const id = `${prefix}${name}`
    if (!ITEM_ID.test(id)) {
      plan.skipped.push({ source, message: `"${id}" is not a valid id` })
      return null
    }
    if (!parsed.body) {
      plan.skipped.push({ source, message: 'body is empty' })
      return null
    }
    const dropped = DROPPED_KEYS[kind].filter((key) => parsed.frontmatter[key] !== undefined)
    if (dropped.length > 0) {
      plan.dropped.push({ source, message: `not carried over: ${dropped.join(', ')}` })
    }
    if (kind === 'agents') {
      const restricting = RESTRICTING_AGENT_KEYS.filter((key) => parsed.frontmatter[key] !== undefined)
      if (restricting.length > 0) {
        plan.restrictedAgents.push(restrictedAgentFile(source, id, restricting, parsed))
        return null
      }
    }
    const description = typeof parsed.frontmatter.description === 'string' && parsed.frontmatter.description.trim()
      ? parsed.frontmatter.description.trim()
      : `${plan.pluginName} ${kind === 'agents' ? 'agent' : 'command'} ${name}`
    return { id, description, body: parsed.body }
  }

  for (const kind of ['commands', 'agents'] as const) {
    const { files, nested } = await markdownFiles(join(root, kind))
    for (const dir of nested) {
      plan.skipped.push({ source: `${kind}/${basename(dir)}/`, message: 'nested folders are not imported' })
    }
    for (const file of files) {
      const item = await readItem(kind, file)
      if (!item) continue
      if (kind === 'commands') {
        plan.commands.push({ id: item.id, description: item.description, args: 'optional', body: item.body })
      } else {
        plan.agents.push({ id: item.id, description: item.description, systemPrompt: item.body })
      }
    }
  }

  if (await exists(join(root, 'hooks', 'hooks.json'))) {
    plan.related.push({ source: 'hooks/hooks.json', message: `sepilot hooks import-claude ${join(root, 'hooks', 'hooks.json')}` })
  }
  if (await exists(join(root, '.mcp.json'))) {
    plan.related.push({ source: '.mcp.json', message: `sepilot mcp import ${join(root, '.mcp.json')}` })
  }
  if (await exists(join(root, 'skills'))) {
    plan.related.push({ source: 'skills/', message: 'install the skills through a skill marketplace (sepilot marketplace)' })
  }
  return plan
}
