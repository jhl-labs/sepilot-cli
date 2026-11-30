import type { CustomCommand } from '../../agent/custom/commands.js'
import type { UserCommandStore } from '../../agent/user-commands/loader.js'

export type ChatSlashExpansion =
  | { ok: true; message: string }
  | { ok: false; status: 400 | 403; code: string; message: string }

export interface ChatSlashDeps {
  commands: readonly CustomCommand[]
  cwd?: string
  workspaceRoot?: string
  store?: Pick<UserCommandStore, 'get'>
}

const STORED_SLASH = /^\/([a-z0-9][a-z0-9-_.]*)(?:\s+([\s\S]*))?$/i

export async function expandChatSlashInput(rawMessage: string, deps: ChatSlashDeps): Promise<ChatSlashExpansion> {
  const { SlashWorkspaceBoundaryError, tryExpandSlashInput } = await import('../../agent/custom/slash-expand.js')
  try {
    const markdown = await tryExpandSlashInput(rawMessage, {
      commands: deps.commands,
      cwd: deps.cwd,
      workspaceRoot: deps.workspaceRoot,
    })
    if (markdown) return { ok: true, message: markdown.expanded }
  } catch (error) {
    if (error instanceof SlashWorkspaceBoundaryError) {
      return { ok: false, status: 403, code: error.code, message: error.message }
    }
    return { ok: true, message: rawMessage }
  }

  const match = STORED_SLASH.exec(rawMessage.trim())
  const record = match ? deps.store?.get(match[1]!) : undefined
  if (!match || !record) return { ok: true, message: rawMessage }
  const { resolveCommand } = await import('../../agent/user-commands/loader.js')
  try {
    return { ok: true, message: resolveCommand(record.spec, match[2] ?? '').prompt }
  } catch (error) {
    return {
      ok: false,
      status: 400,
      code: 'INVALID_COMMAND_ARGUMENTS',
      message: error instanceof Error ? error.message : String(error),
    }
  }
}
