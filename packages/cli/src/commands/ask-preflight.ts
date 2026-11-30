import { normalizeAutonomy, parsePositiveIntegerCliOption } from '../chat-options.js'
import { parsePermissionMode } from './headless-flags.js'
import { loadJsonSchemaOption } from './structured-output.js'

export interface AskPreflightInput {
  maxTokens?: string | number
  maxTurns?: string | number
  autonomy?: string
  permissionMode?: string
  inputFormat?: string
  jsonSchema?: string
  background?: boolean
}

export interface AskPreflight {
  maxTokens?: number
  maxTurns?: number
}

export async function validateAskOptionsBeforeDaemon(
  options: AskPreflightInput,
  context: { outputFormat: string; hasPromptArgument: boolean },
): Promise<AskPreflight> {
  const maxTokens = parsePositiveIntegerCliOption(options.maxTokens, '--max-tokens')
  const maxTurns = parsePositiveIntegerCliOption(options.maxTurns, '--max-turns')
  normalizeAutonomy(options.autonomy)
  if (parsePermissionMode(options.permissionMode) === 'acceptEdits'
    && options.autonomy && options.autonomy !== 'accept-edits') {
    throw new Error(`--permission-mode acceptEdits conflicts with --autonomy ${options.autonomy}.`)
  }
  if (options.inputFormat !== undefined) {
    if (options.inputFormat !== 'stream-json') {
      throw new Error(`Unsupported --input-format: ${options.inputFormat}. Use stream-json.`)
    }
    if (context.outputFormat !== 'stream-json' || context.hasPromptArgument) {
      throw new Error('--input-format stream-json reads turns from stdin and requires --output-format stream-json without a prompt argument.')
    }
  }
  if (options.jsonSchema !== undefined) {
    if (options.background || context.outputFormat === 'stream-json') {
      throw new Error('--json-schema works with text or json output in the foreground; it cannot be combined with --background or stream-json.')
    }
    await loadJsonSchemaOption(options.jsonSchema)
  }
  return { maxTokens, maxTurns }
}
