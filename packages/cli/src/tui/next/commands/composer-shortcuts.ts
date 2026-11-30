import type { DaemonCustomCommandSummary, DaemonUserCommandSummary } from '@sepilotd/api-client'

export interface ForwardedSlashCommand {
  id: string
  title: string
}

export function mergeForwardedSlashCommands(
  userCommands: readonly DaemonUserCommandSummary[],
  customCommands: readonly DaemonCustomCommandSummary[],
): ForwardedSlashCommand[] {
  const merged = new Map<string, ForwardedSlashCommand>()
  for (const command of userCommands) {
    const args = command.args === 'required' ? ' · args required' : command.args === 'optional' ? ' · args optional' : ''
    merged.set(command.id.toLowerCase(), { id: command.id, title: `${command.description}${args}` })
  }
  for (const command of customCommands) {
    const key = command.id.toLowerCase()
    if (merged.has(key)) continue
    const hint = command.argumentHint?.trim() ? ` ${command.argumentHint.trim()}` : ''
    const scope = command.scope === 'project' ? 'project' : 'user'
    merged.set(key, { id: command.id, title: `${command.description?.trim() || 'Custom command'}${hint} · ${scope}` })
  }
  return [...merged.values()]
}

export function parseQuickMemory(text: string): string | null {
  if (text.includes('\n')) return null
  const match = /^#\s+(.+)$/.exec(text)
  const note = match?.[1]?.trim()
  return note ? note : null
}

export { buildInitPrompt } from '@sepilotd/api-client'

export const USER_OVERRIDABLE_COMMAND_IDS: ReadonlySet<string> = new Set(['project.review', 'session.export'])

export function isShadowedByUserCommand(
  commandId: string,
  alias: string | undefined,
  forwarded: ReadonlyArray<{ id: string }>,
): boolean {
  if (!alias || !USER_OVERRIDABLE_COMMAND_IDS.has(commandId)) return false
  const wanted = alias.toLowerCase()
  return forwarded.some((entry) => `/${entry.id}`.toLowerCase() === wanted)
}
