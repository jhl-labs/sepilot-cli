import type { ToolExecRequest, ToolSecurityDescriptor } from '@sepilotd/core'

const descriptors = new Map<string, ToolSecurityDescriptor>()

function register(
  effect: ToolSecurityDescriptor['effect'],
  rationale: string,
  names: readonly string[],
  options: Pick<ToolSecurityDescriptor, 'mutationResultBoundary' | 'reach' | 'egressGuard' | 'writesArtifact' | 'executionCapabilities'> = {},
): void {
  for (const name of names) {
    if (descriptors.has(name)) {
      throw new Error(`Duplicate built-in tool security descriptor: ${name}`)
    }
    descriptors.set(name, { effect, rationale, ...options })
  }
}

register(
  'observe',
  'Reads files, git history or code analysis inside the user workspace',
  [
    'fs.read',
    'fs.list',
    'fs.glob',
    'fs.search',
    'git.status',
    'git.diff',
    'git.log',
    'code.diagnostics',
    'code.symbols',
    'code.dependencies',
    'notebook.inspect',
    'media.inspect',
    'media.extract_text',
    'pages.scan',
  ],
  { reach: 'workspace' },
)

register(
  'observe',
  'Fetches network content only from hosts permitted by the egress allowlist',
  [
    'webfetch',
    'browser.navigate',
    'browser.extract',
  ],
  { reach: 'network', egressGuard: 'allowlist' },
)

register(
  'observe',
  'Fetches an allowlist-checked page and saves a PNG at a caller-chosen path as validation evidence',
  ['browser.screenshot'],
  { reach: 'network', egressGuard: 'allowlist', writesArtifact: true },
)

register(
  'observe',
  'Queries fixed or configured network endpoints without per-request allowlist checks',
  [
    'web.search',
    'market.quote',
    'skillhub.search',
    'jpad.workspaces',
    'jpad.pages.list',
    'jpad.pages.get',
    'gitea.actions.runs.inspect',
  ],
  { reach: 'network' },
)

register(
  'observe',
  'Reads host-private state such as memory, knowledge, processes, desktop or app data',
  [
    'lsp',
    'tool.output.read',
    'browser.remote_snapshot',
    'computer.list_windows',
    'computer.list_elements',
    'computer.observe',
    'computer.wait',
    'computer.status',
    'assistant.status',
    'system.info',
    'self.info',
    'usage.report',
    'process.list',
    'process.sessions',
    'process.read',
    'process.follow',
    'process.wait',
    'service.list',
    'service.status',
    'service.logs',
    'service.native.status',
    'service.native.logs',
    'skill',
    'doc.get',
    'doc.outline',
    'apps.list',
    'apps.read',
    'apps.search',
    'office.list_open_documents',
    'office.read_active',
    'office.read_selection',
    'office.preview_edit',
    'office.read_slide',
    'office.capture_slide',
    'media.transcribe',
    'image_gen.providers',
    'image_gen.job',
    'image_gen.file',
    'pages.status',
    'schedule_list',
    'schedule_get',
    'schedule_runs',
    'knowledge.search',
    'knowledge.read',
    'memory.list',
    'memory.search',
    'memory.graph.search',
    'memory.graph.neighbors',
    'memory.graph.page',
    'memory.graph.audit',
    'memory.daily.read',
    'memory.journal.inspect',
    'memory.daily.list',
    'memory.daily.search',
    'memory.documents.search',
    'memory.documents.list',
    'memory.documents.get',
    'memory.documents.preview',
    'memory.audit',
    'memory.reminders.list',
    'memory.export',
    'memory.tag.suggest',
    'memory.diff',
    'memory.usage',
    'memory.context.snapshot',
    'memory.conflicts.find',
    'memory.search.related',
    'memory.search.by_tag',
    'memory.history',
    'memory.tag.list',
    'memory.pinned.list',
    'memory.access.hot',
    'monitor.report',
    'event.destinations',
  ],
  { reach: 'host' },
)

register(
  'internal-state',
  'Updates agent-owned progress metadata without producing evidence required by a workspace edit',
  ['todowrite'],
  { mutationResultBoundary: 'commutative' },
)

register('internal-state', 'Mutates bounded agent-owned control metadata only', [
  'question',
  'monitor.evaluate',
  'monitor.watch',
  'monitor.watches',
  'session.schedule_wakeup',
  'subagent.dispatch',
  'subagent.job',
  'subagent.message',
  'doc.diff_preview',
  'process.stop',
  'memory.access.touch',
  'memory.pin',
  'memory.unpin',
])

register('workspace-write', 'Writes files or the active document in the user workspace', [
  'workspace.prepare',
  'fs.write',
  'fs.append',
  'fs.edit',
  'fs.move',
  'apply_patch',
  'doc.replace_section',
  'doc.replace_range',
  'doc.insert_after_section',
  'doc.append',
  'doc.rewrite',
  'pages.scaffold',
])

register('external-write', 'Changes durable agent, application, browser, or remote-system state', [
  'notification.publish',
  'event.deliver',
  'jpad.pages.create',
  'jpad.pages.update',
  'a2a.send',
  'apps.write',
  'apps.mutate',
  'browser.remote_action',
  'browser.click',
  'browser.fill',
  'browser.evaluate',
  'computer.launch_app',
  'computer.open_url',
  'computer.focus_window',
  'computer.move_mouse',
  'computer.click',
  'computer.drag',
  'computer.type_text',
  'computer.hotkey',
  'computer.scroll',
  'device.delegate',
  'image_gen.create',
  'media.speak',
  'office.open_presentation',
  'office.navigate_slide',
  'office.apply_edit',
  'office.replace_selection',
  'schedule_create',
  'schedule_update',
  'schedule_pause',
  'schedule_resume',
  'schedule_cancel',
  'schedule_cancel_all',
  'schedule_run_now',
  'skillhub.install',
  'memory.daily.append',
  'memory.daily.replace',
  'memory.journal.manage',
  'memory.documents.delete',
  'memory.documents.ingest',
  'memory.documents.update',
  'memory.forget',
  'memory.graph.repair',
  'memory.graph.repair.apply',
  'memory.import',
  'memory.maintenance',
  'memory.merge',
  'knowledge.save',
  'knowledge.edit',
  'knowledge.review',
  'memory.remember',
  'memory.remind_at',
  'memory.reminders.cancel',
  'memory.section.replace',
  'memory.tag.rename',
  'memory.update',
])

register('process-lifecycle', 'Starts, stops, signals, or reconfigures a managed execution', [
  'process.write',
  'external_acp.run',
  'external_cli.run',
  'image_gen.cancel',
  'process.signal',
  'service.disable',
  'service.enable',
  'service.healthcheck',
  'service.install',
  'service.remove',
  'service.restart',
  'service.start',
  'service.stop',
  'service.uninstall',
])

register('dynamic', 'Effect is derived from validated invocation arguments and enforced execution capabilities', [
  'terminal.run',
  'process.start',
], { executionCapabilities: ['process', 'terminal'] })

const inputBoundObservations = new Map<string, {
  writeFields: readonly string[]
  writeEffect: ToolSecurityDescriptor['effect']
  readDescription: string
}>([
  ['memory.summarize', {
    writeFields: ['saveTo'],
    writeEffect: 'external-write',
    readDescription: 'Summarize the caller’s current memories by ID or an AND-match tag filter.',
  }],
])

register('dynamic', 'Reads host memory or writes a durable record when write arguments are supplied',
  [...inputBoundObservations.keys()], { reach: 'host' })

export const UNKNOWN_TOOL_SECURITY: ToolSecurityDescriptor = {
  effect: 'unknown',
  rationale: 'No audited security descriptor is registered; fail closed',
}

export function builtinToolNamesWithEffect(
  effect: ToolSecurityDescriptor['effect'],
): string[] {
  return [...descriptors].filter(([, descriptor]) => descriptor.effect === effect).map(([name]) => name)
}

export function builtinToolSecurityDescriptor(
  name: string,
): ToolSecurityDescriptor | undefined {
  return descriptors.get(name)
}

export function resolveToolSecurityDescriptor(
  name: string,
  declared?: ToolSecurityDescriptor,
): ToolSecurityDescriptor {
  return declared ?? builtinToolSecurityDescriptor(name) ?? UNKNOWN_TOOL_SECURITY
}

function inputBoundObservation(name: string, descriptor: ToolSecurityDescriptor, source?: ToolExecRequest['registrationSource']) {
  return descriptor.effect === 'dynamic' && source !== 'plugin' ? inputBoundObservations.get(name) : undefined
}

export function resolveToolInvocationSecurityDescriptor(
  name: string,
  input: Record<string, unknown>,
  declared?: ToolSecurityDescriptor,
  source?: ToolExecRequest['registrationSource'],
): ToolSecurityDescriptor {
  const descriptor = resolveToolSecurityDescriptor(name, declared)
  const variant = inputBoundObservation(name, descriptor, source)
  if (!variant) return descriptor
  const effect = variant.writeFields.some(field => field in input) ? variant.writeEffect : 'observe'
  return { ...descriptor, effect }
}

export function hasReadOnlyToolVariant(
  name: string,
  declared?: ToolSecurityDescriptor,
  source?: ToolExecRequest['registrationSource'],
): boolean {
  return inputBoundObservation(name, resolveToolSecurityDescriptor(name, declared), source) !== undefined
}

export function projectReadOnlyToolVariant<T extends { name: string; description: string; inputSchema: Record<string, unknown> }>(
  tool: T,
  declared?: ToolSecurityDescriptor,
  source?: ToolExecRequest['registrationSource'],
): T {
  const variant = inputBoundObservation(tool.name, resolveToolSecurityDescriptor(tool.name, declared), source)
  if (!variant) return tool
  const properties = { ...(tool.inputSchema.properties as Record<string, unknown>) }
  for (const field of variant.writeFields) delete properties[field]
  return { ...tool, description: variant.readDescription, inputSchema: { ...tool.inputSchema, properties, additionalProperties: false } }
}

export function listClassifiedBuiltinToolNames(): string[] {
  return [...descriptors.keys()].sort()
}
