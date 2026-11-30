import { mkdir, stat, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { DaemonClient } from '../client/http.js'
import { output } from '../output/formatter.js'
import { planClaudePluginImport, type PluginImportNote, type RestrictedAgentFile } from './claude-plugin-import.js'

export interface PluginsImportClaudeOptions {
  url?: string
  prefix?: string
  replace?: boolean
  dryRun?: boolean
  restrictedAgentsTo?: string
}

async function fileExists(path: string): Promise<boolean> {
  try {
    await stat(path)
    return true
  } catch {
    return false
  }
}

async function placeRestrictedAgents(
  agents: readonly RestrictedAgentFile[],
  options: PluginsImportClaudeOptions,
  skipped: PluginImportNote[],
): Promise<Array<{ id: string; path: string; restrictions: string[] }>> {
  if (!options.restrictedAgentsTo) {
    for (const agent of agents) {
      skipped.push({
        source: agent.source,
        message: `declares ${agent.restrictions.join(', ')}, which the user agent API cannot enforce; `
          + 'rerun with --restricted-agents-to .claude/agents to keep it as a restricted custom agent',
      })
    }
    return []
  }
  const dir = resolve(options.restrictedAgentsTo)
  const placed = []
  for (const agent of agents) {
    const path = join(dir, agent.fileName)
    if (!options.replace && await fileExists(path)) {
      skipped.push({ source: agent.source, message: `${path} already exists (use --replace or --prefix)` })
      continue
    }
    if (!options.dryRun) {
      await mkdir(dir, { recursive: true })
      await writeFile(path, agent.content, 'utf-8')
    }
    placed.push({ id: agent.id, path, restrictions: agent.restrictions })
  }
  return placed
}

function noteLines(title: string, notes: readonly PluginImportNote[]): string[] {
  return notes.length > 0 ? [title, ...notes.map((note) => `  ${note.source}: ${note.message}`)] : []
}

export async function pluginsImportClaudeCommand(
  dir: string,
  options: PluginsImportClaudeOptions,
): Promise<void> {
  const root = resolve(dir)
  const plan = await planClaudePluginImport(root, { prefix: options.prefix })
  const skipped = [...plan.skipped]
  let commands = plan.commands
  let agents = plan.agents

  if (!options.dryRun) {
    const client = new DaemonClient(options.url)
    if (!options.replace) {
      const [existingCommands, existingAgents] = await Promise.all([client.userCommands(), client.agents()])
      const commandIds = new Set(existingCommands.map((item) => item.id))
      const agentIds = new Set(existingAgents.map((item) => item.id))
      const keep = <T extends { id: string }>(items: T[], ids: Set<string>, kind: string) => items.filter((item) => {
        if (!ids.has(item.id)) return true
        skipped.push({ source: `${kind}/${item.id}`, message: 'already exists (use --replace or --prefix)' })
        return false
      })
      commands = keep(commands, commandIds, 'commands')
      agents = keep(agents, agentIds, 'agents')
    }
    for (const command of commands) await client.createUserCommand(command)
    for (const agent of agents) await client.createUserAgent(agent)
  }

  const restrictedAgents = await placeRestrictedAgents(plan.restrictedAgents, options, skipped)

  const result = {
    plugin: plan.pluginName,
    dir: root,
    dryRun: options.dryRun === true,
    commands: commands.map((item) => item.id),
    agents: agents.map((item) => item.id),
    restrictedAgents,
    dropped: plan.dropped,
    skipped,
    related: plan.related,
  }
  output(result, (data) => [
    `${data.dryRun ? 'Would import' : 'Imported'} from Claude plugin ${data.plugin}: `
      + `${data.commands.length} command(s), ${data.agents.length} agent(s).`,
    ...(data.commands.length > 0 ? [`  commands: ${data.commands.map((id) => `/${id}`).join(', ')}`] : []),
    ...(data.agents.length > 0 ? [`  agents: ${data.agents.join(', ')}`] : []),
    ...(data.restrictedAgents.length > 0
      ? [
          `${data.dryRun ? 'Would write' : 'Wrote'} ${data.restrictedAgents.length} restricted agent(s) as custom agents `
            + '(the daemon enforces their settings; unknown tool names make the agent unusable rather than unrestricted):',
          ...data.restrictedAgents.map((agent) => `  ${agent.id} -> ${agent.path} [${agent.restrictions.join(', ')}]`),
        ]
      : []),
    ...noteLines('Dropped frontmatter:', data.dropped),
    ...noteLines('Skipped:', data.skipped),
    ...noteLines('Not imported here (run explicitly after review):', data.related),
  ].join('\n'))
}
