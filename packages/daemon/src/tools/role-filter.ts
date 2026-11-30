import { ToolRegistry } from './registry.js'
import type { ToolDefinitionRuntime } from './registry.js'
import {
  explicitCanonicalToolNames,
  inputPositiveCapabilityScope,
} from '../agent/task-contract.js'
import { resolveClosedExactToolNames } from '../agent/tool-call-budget.js'
import { isVisibleUrlOpenRequest } from '../agent/desktop-control-intent.js'
import type { Message } from '@sepilotd/core'

type DeviceRole = 'desktop' | 'server' | 'edge'

export type DirectApiMemoryToolset = 'lean' | 'full' | 'none'

export const TOOL_EXPOSURE_GROUPS = [
  'files',
  'code',
  'web',
  'browser',
  'process',
  'apps',
  'office',
  'computer',
  'documents',
  'media',
  'image',
  'services',
  'memory-advanced',
  'scheduler-advanced',
  'swarm',
  'delegation',
  'integrations',
] as const

export type ToolExposureGroup = (typeof TOOL_EXPOSURE_GROUPS)[number]

export const TOOL_EXPOSURE_GROUP_DESCRIPTIONS: Record<ToolExposureGroup, string> = {
  files: 'Read, search, and modify workspace files or run terminal commands.',
  code: 'Inspect source code, Git history, diagnostics, notebooks, and language servers.',
  web: 'Search or fetch current information from the web.',
  browser: 'Navigate and interact with web pages in a browser.',
  process: 'Start, inspect, wait for, or stop operating-system processes.',
  apps: 'Read or update personal calendars, todos, notes, boards, briefings, and custom Desktop app data.',
  office: 'Inspect or edit live Office documents and presentations.',
  computer: 'Control desktop windows, mouse, keyboard, and screenshots.',
  documents: 'Edit an active writing document with doc.* tools.',
  media: 'Inspect, transcribe, extract, or synthesize audio and media.',
  image: 'Generate or manage generated images.',
  services: 'Inspect host resources and service health, or manage long-running services.',
  'memory-advanced': 'Audit, graph, document, tag, merge, import, or maintain memory.',
  'scheduler-advanced': 'Inspect runs, pause, resume, or manually trigger scheduled jobs.',
  swarm: 'Coordinate agents inside an active swarm run.',
  delegation: 'Delegate work to subagents, devices, ACP, or A2A agents.',
  integrations: 'Use MCP or plugin-provided external integrations.',
}

function registerPreservingSource(
  target: ToolRegistry,
  source: ToolRegistry,
  tool: ToolDefinitionRuntime,
): void {
  const registrationSource = source.registrationSource(tool.name)
  target.register(tool, registrationSource ? { source: registrationSource } : undefined)
}

const LEAN_MEMORY_TOOLS = new Set<string>([
  'memory.remember',
  'memory.update',
  'memory.list',
  'memory.search',
  'memory.graph.search',
  'memory.graph.neighbors',
  'memory.graph.page',
  'memory.forget',
])

export function isLeanMemoryTool(name: string): boolean {
  return LEAN_MEMORY_TOOLS.has(name)
}

const DEFAULT_PERSONAL_TOOL_NAMES = new Set([
  'agent.tools',
  'agent.transfer',
  'question',
  'skill',
  'todowrite',
  'assistant.status',
  'self.info',
  'system.info',
  'usage.report',
  'schedule_create',
  'schedule_list',
  'schedule_update',
  'schedule_cancel',
  'schedule_get',
  'schedule_runs',
  'schedule_pause',
  'schedule_resume',
  'schedule_run_now',
  'monitor.evaluate',
  'monitor.report',
  'monitor.watch',
  'monitor.watches',
  'session.schedule_wakeup',
  'knowledge.search',
  'knowledge.save',
  'knowledge.read',
  'knowledge.edit',
  'knowledge.review',
  'apps.list',
  'apps.read',
  'apps.search',
  'apps.mutate',
  'apps.write',
  ...LEAN_MEMORY_TOOLS,
])

const CLI_REACT_GROUPS: readonly ToolExposureGroup[] = ['files', 'code', 'process', 'web']
const CLI_REACT_TOOL_NAMES = new Set([
  'question', 'skill', 'todowrite', 'system.info',
  'memory.search', 'memory.list', 'knowledge.search', 'knowledge.read',
  'subagent.dispatch', 'subagent.job',
])

export function toolExposureGroupForTool(name: string): ToolExposureGroup | null {
  if (
    name === 'terminal.run'
    || name === 'tool.output.read'
    || name === 'apply_patch'
    || name === 'workspace.prepare'
    || name.startsWith('fs.')
  ) return 'files'
  if (
    name.startsWith('git.')
    || name.startsWith('code.')
    || name === 'lsp'
    || name.startsWith('notebook.')
  ) return 'code'
  if (name === 'web.search' || name === 'webfetch' || name === 'market.quote') return 'web'
  if (name.startsWith('browser.')) return 'browser'
  if (name.startsWith('process.')) return 'process'
  if (name.startsWith('apps.')) return 'apps'
  if (name.startsWith('office.')) return 'office'
  if (name.startsWith('computer.')) return 'computer'
  if (name.startsWith('doc.')) return 'documents'
  if (name.startsWith('media.')) return 'media'
  if (name.startsWith('image_gen.')) return 'image'
  if (name === 'system.info' || name.startsWith('service.')) return 'services'
  if (name.startsWith('memory.')) return 'memory-advanced'
  if (name.startsWith('schedule_')) return 'scheduler-advanced'
  if (name.startsWith('monitor.')) return 'scheduler-advanced'
  if (name.startsWith('swarm.')) return 'swarm'
  if (
    name.startsWith('subagent.')
    || name === 'device.delegate'
    || name === 'external_acp.run'
    || name === 'external_cli.run'
    || name.startsWith('a2a.')
  ) return 'delegation'
  if (
    name.startsWith('mcp.')
    || name.startsWith('plugin.')
    || name.startsWith('gitea.')
    || name.startsWith('jpad.')
    || name.startsWith('notification.')
    || name.startsWith('event.')
  ) return 'integrations'
  return null
}

function explicitlyNamedObserveIntegrationTools(
  source: ToolRegistry,
  requestInput: string,
): ReadonlySet<string> {
  const requestTokens = new Set(
    [...inputPositiveCapabilityScope(requestInput).matchAll(/[a-z][a-z0-9_-]*/giu)]
      .map((match) => match[0].toLowerCase()),
  )
  if (requestTokens.size === 0) return new Set()

  const names = new Set<string>()
  for (const tool of source.list()) {
    if (toolExposureGroupForTool(tool.name) !== 'integrations') continue
    const namespace = tool.name.split('.', 1)[0]?.toLowerCase()
    if (!namespace || !requestTokens.has(namespace)) continue
    if (source.securityDescriptor(tool.name).effect !== 'observe') continue
    names.add(tool.name)
  }
  return names
}

const MODE_EXPOSURE_GROUPS: Record<string, readonly ToolExposureGroup[]> = {
  coder: ['files', 'code', 'web', 'browser', 'process', 'services'],
  'deep-coder': ['files', 'code', 'web', 'browser', 'process', 'services'],
  researcher: ['web', 'browser'],
  'deep-web-research': ['web', 'browser'],
  'computer-use': ['computer', 'office', 'media'],
  writing: ['documents'],
}

const VISIBLE_OPEN_URL_TOOL_NAME = 'computer.open_url'

export interface ContextualToolExposureOptions {
  surface?: string | null
  semanticRouting?: boolean
  selectedGroups?: readonly ToolExposureGroup[]
  botToolGroups?: readonly ToolExposureGroup[]
  routedMode?: string
  routingConfidence?: 'high' | 'medium' | 'low'
  routingFallback?: boolean
  activeRemoteBrowser?: boolean
  previousMessages?: readonly Message[]
  activeWritingDocument?: boolean
  swarmSession?: boolean
  declaredSkillToolNames?: ReadonlySet<string>
  supplementalToolNames?: ReadonlySet<string>
  requestInput?: string
  explicitToolNames?: readonly string[]
  personaAllowedTools?: readonly string[]
  personaDeniedTools?: readonly string[]
}

export function withContextualToolExposure(
  source: ToolRegistry,
  options: ContextualToolExposureOptions,
): ToolRegistry {
  const denied = new Set(options.personaDeniedTools ?? [])
  const declaredExactAllowlist = options.explicitToolNames
    ?? (options.declaredSkillToolNames && options.declaredSkillToolNames.size > 0
      ? [...options.declaredSkillToolNames]
      : options.personaAllowedTools)
  const structuralClosedAllowlist = !options.semanticRouting && options.requestInput
    ? resolveClosedExactToolNames(options.requestInput, source.list())
    : null
  const exactAllowlist = structuralClosedAllowlist
    ? declaredExactAllowlist === undefined
      ? structuralClosedAllowlist
      : structuralClosedAllowlist.filter((name) => declaredExactAllowlist.includes(name))
    : declaredExactAllowlist

  if (exactAllowlist !== undefined) {
    const botSurface = options.botToolGroups === undefined || options.explicitToolNames === undefined
      ? undefined
      : contextualToolExposureNames(source, options)
    return withOptionalToolNameAllowlist(
      source,
      exactAllowlist.filter((name) => (!botSurface || botSurface.has(name)) && !denied.has(name)),
    )
  }

  const allowed = contextualToolExposureNames(source, options)
  for (const name of denied) allowed.delete(name)
  return withToolNameAllowlist(source, allowed)
}

function contextualToolExposureNames(
  source: ToolRegistry,
  options: ContextualToolExposureOptions,
): Set<string> {
  const cliReact = options.surface === 'cli' && options.semanticRouting === true && options.routedMode === 'react'
  const workspaceReact = options.semanticRouting === true && options.routedMode === 'react'
    && ['cli', 'desktop', 'web'].includes(options.surface ?? '')
  const botScoped = options.botToolGroups !== undefined
  const groups = new Set<ToolExposureGroup>(botScoped ? options.botToolGroups : (options.selectedGroups ?? []))
  const trustedSelection = options.routingConfidence === 'high' && !options.routingFallback && options.selectedGroups !== undefined
  if (workspaceReact && !botScoped && !trustedSelection) for (const group of CLI_REACT_GROUPS) groups.add(group)
  if (options.routedMode) {
    for (const group of MODE_EXPOSURE_GROUPS[options.routedMode] ?? []) groups.add(group)
  }
  if (options.routingFallback && !workspaceReact && !botScoped) {
    for (const group of MODE_EXPOSURE_GROUPS.coder ?? []) groups.add(group)
  }
  if (options.activeWritingDocument) groups.add('documents')
  if (options.swarmSession) groups.add('swarm')

  const allowed = new Set(botScoped ? BOT_CORE_TOOL_NAMES : cliReact ? CLI_REACT_TOOL_NAMES : DEFAULT_PERSONAL_TOOL_NAMES)
  if (options.routedMode === 'coder' || options.routedMode === 'deep-coder') {
    allowed.add('subagent.dispatch')
    allowed.add('subagent.job')
  }
  for (const tool of source.list()) {
    const group = toolExposureGroupForTool(tool.name)
    if ((!group && !options.semanticRouting) || (group && groups.has(group))) allowed.add(tool.name)
  }
  if (options.activeRemoteBrowser) {
    allowed.add('browser.remote_snapshot')
    allowed.add('browser.remote_action')
  }
  const seenResults = new Set<string>()
  for (const message of [...(options.previousMessages ?? [])].reverse()) {
    if (message.role !== 'tool' || !message.name || seenResults.has(message.name)) continue
    seenResults.add(message.name)
    if (typeof message.metadata?.userActionRequiredCode !== 'string' || !message.metadata.userActionRequiredCode.trim()) continue
    if (!source.get(message.name) || source.securityDescriptor(message.name).effect !== 'observe') continue
    const group = toolExposureGroupForTool(message.name)
    if (botScoped && (!group || !options.botToolGroups?.includes(group))) continue
    allowed.add(message.name)
  }
  for (const name of options.supplementalToolNames ?? []) allowed.add(name)
  if (!options.semanticRouting) for (const name of explicitCanonicalToolNames(
    options.requestInput ?? '',
    source.list().map((tool) => tool.name),
  )) {
    allowed.add(name)
  }
  if (!options.semanticRouting) for (const name of explicitlyNamedObserveIntegrationTools(
    source,
    options.requestInput ?? '',
  )) {
    allowed.add(name)
  }
  if (!options.semanticRouting && options.requestInput && isVisibleUrlOpenRequest(options.requestInput)) {
    if (source.get(VISIBLE_OPEN_URL_TOOL_NAME)) allowed.add(VISIBLE_OPEN_URL_TOOL_NAME)
  }
  return allowed
}

export function withAuthorizedToolExposure(
  source: ToolRegistry,
  options: Pick<ContextualToolExposureOptions, 'explicitToolNames' | 'declaredSkillToolNames' | 'personaAllowedTools' | 'personaDeniedTools'>,
): ToolRegistry {
  const ceilings = [options.explicitToolNames, options.personaAllowedTools,
    options.declaredSkillToolNames?.size ? [...options.declaredSkillToolNames] : undefined,
  ].filter((names): names is readonly string[] => names !== undefined)
  const denied = new Set(options.personaDeniedTools ?? [])
  return withToolNameAllowlist(source, new Set(source.list()
    .filter((tool) => !denied.has(tool.name) && ceilings.every((names) => names.includes(tool.name)))
    .map((tool) => tool.name)))
}

export function withTurnToolAuthority(
  source: ToolRegistry,
  options: Pick<ContextualToolExposureOptions, 'explicitToolNames' | 'declaredSkillToolNames' | 'personaAllowedTools' | 'personaDeniedTools'>,
): { delegation: ToolRegistry; own: ToolRegistry } {
  const { personaDeniedTools, ...authority } = options
  const delegation = withAuthorizedToolExposure(source, authority)
  const own = personaDeniedTools?.length
    ? withAuthorizedToolExposure(delegation, { personaDeniedTools })
    : delegation
  return { delegation, own }
}

const BOT_CORE_TOOL_NAMES = new Set([
  'question', 'skill', 'todowrite', 'memory.search', 'memory.list', 'knowledge.search', 'knowledge.read',
  'self.info',
])

export function isDefaultPersonalTool(name: string): boolean {
  return DEFAULT_PERSONAL_TOOL_NAMES.has(name)
}

export function withDirectApiMemoryToolset(
  source: ToolRegistry,
  toolset: DirectApiMemoryToolset,
): ToolRegistry {
  if (toolset === 'full') return source
  const filtered = new ToolRegistry()
  for (const tool of source.list()) {
    if (tool.name.startsWith('memory.')) {
      if (toolset === 'none') continue
      if (!LEAN_MEMORY_TOOLS.has(tool.name)) continue
    }
    registerPreservingSource(filtered, source, tool)
  }
  return filtered
}

export function withSwarmToolsForSession(
  source: ToolRegistry,
  sessionId: string | undefined,
): ToolRegistry {
  if (sessionId?.startsWith('swarm_')) return source
  const filtered = new ToolRegistry()
  for (const tool of source.list()) {
    if (tool.name.startsWith('swarm.')) continue
    registerPreservingSource(filtered, source, tool)
  }
  return filtered
}

export function withWritingDocTools(
  source: ToolRegistry,
  activeDocId: string | null | undefined,
): ToolRegistry {
  if (activeDocId) return source
  const filtered = new ToolRegistry()
  for (const tool of source.list()) {
    if (tool.name.startsWith('doc.')) continue
    registerPreservingSource(filtered, source, tool)
  }
  return filtered
}

export function withToolNameAllowlist(
  source: ToolRegistry,
  allowedToolNames: ReadonlySet<string>,
): ToolRegistry {
  const filtered = new ToolRegistry()
  for (const tool of source.list()) {
    if (allowedToolNames.has(tool.name)) {
      registerPreservingSource(filtered, source, tool)
    }
  }
  return filtered
}

export function withOptionalToolNameAllowlist(
  source: ToolRegistry,
  allowedToolNames?: readonly string[],
): ToolRegistry {
  if (allowedToolNames === undefined) return source
  const allowed = new Set(allowedToolNames)
  const filtered = new ToolRegistry()
  for (const tool of source.list()) {
    if (allowed.has(tool.name)) {
      registerPreservingSource(filtered, source, tool)
    }
  }
  return filtered
}

const ROLE_TOOLS: Record<DeviceRole, string[] | '*'> = {
  desktop: '*',
  server: ['terminal.run', 'fs.read', 'fs.list', 'fs.write', 'fs.append', 'todowrite', 'assistant.status', 'gitea.*', 'web.search', 'webfetch', 'market.quote', 'monitor.*', 'browser.navigate', 'browser.extract', 'browser.screenshot', 'browser.click', 'browser.evaluate', 'device.delegate', 'pages.*', 'mcp.*'],
  edge: ['terminal.run', 'fs.read', 'fs.list', 'fs.write', 'fs.append', 'todowrite'],
}

const ROLE_BLOCKED: Record<DeviceRole, string[]> = {
  desktop: [],
  server: [],
  edge: ['browser.navigate', 'browser.screenshot', 'browser.extract', 'browser.click', 'browser.evaluate', 'device.delegate'],
}

export function filterToolsByRole(registry: ToolRegistry, role: DeviceRole): ToolDefinitionRuntime[] {
  const allowed = ROLE_TOOLS[role]
  const blocked = new Set(ROLE_BLOCKED[role])

  return registry.list().filter(tool => {
    if (blocked.has(tool.name)) return false
    if (allowed === '*') return true
    return allowed.some(pattern => {
      if (pattern.endsWith('.*')) {
        return tool.name.startsWith(pattern.slice(0, -1))
      }
      return tool.name === pattern
    })
  })
}

export function applyRoleFilter(_registry: ToolRegistry, _role: DeviceRole): void {
}

export function withToolNameDenylist(source: ToolRegistry, denied: readonly string[] | undefined): ToolRegistry {
  if (!denied || denied.length === 0) return source
  const blocked = new Set(denied)
  return withToolNameAllowlist(source, new Set(source.list().map((tool) => tool.name).filter((name) => !blocked.has(name))))
}
