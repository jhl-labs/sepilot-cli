import { writeFile } from 'node:fs/promises'
import type { ChatOptions, DaemonChatResult } from '@sepilotd/api-client'
import type { OutputFormat } from '../output/formatter.js'
import { isUnsuccessfulAgentResult } from '../utils/run-outcome.js'
import { resolveCliSyncChatTimeoutMs } from '../utils/sync-chat-timeout.js'
import {
  buildStructuredOutputInstructions,
  joinSystemPromptAdditions,
  loadJsonSchemaOption,
  runStructuredOutputTurns,
  StructuredOutputError,
} from './structured-output.js'

export interface StructuredAskClient {
  chat(
    message: string,
    sessionId: string | undefined,
    options: ChatOptions | undefined,
    request: { timeoutMs: number },
  ): Promise<DaemonChatResult>
}

export interface StructuredAskInput {
  client: StructuredAskClient
  input: string
  sessionId?: string
  chatOptions?: ChatOptions
  rawSchema: string
  outputFormat: OutputFormat
  outputPath?: string
  stdout?: (text: string) => void
  stderr?: (text: string) => void
}

export interface StructuredAskEnvelope extends DaemonChatResult {
  structuredOutput: unknown
  structuredOutputRepairs: number
}

export async function runStructuredAsk({
  client,
  input,
  sessionId,
  chatOptions,
  rawSchema,
  outputFormat,
  outputPath,
  stdout = (text) => process.stdout.write(text),
  stderr = (text) => process.stderr.write(text),
}: StructuredAskInput): Promise<number> {
  try {
    const schema = await loadJsonSchemaOption(rawSchema)
    const options: ChatOptions = {
      ...chatOptions,
      appendSystemPrompt: joinSystemPromptAdditions(
        chatOptions?.appendSystemPrompt,
        buildStructuredOutputInstructions(schema.text),
      ),
    }
    const timeoutMs = resolveCliSyncChatTimeoutMs()
    const result = await runStructuredOutputTurns(
      schema.validate,
      () => client.chat(input, sessionId, options, { timeoutMs }),
      (prompt, turnSessionId) => client.chat(prompt, turnSessionId ?? sessionId, options, { timeoutMs }),
    )
    const payload = outputFormat === 'json'
      ? JSON.stringify({
          ...result.turn,
          structuredOutput: result.value,
          structuredOutputRepairs: result.repairs,
        } satisfies StructuredAskEnvelope, null, 2)
      : JSON.stringify(result.value, null, 2)
    if (outputPath) await writeFile(outputPath, `${payload}\n`, 'utf8')
    else stdout(`${payload}\n`)
    return isUnsuccessfulAgentResult(result.turn) ? 1 : 0
  } catch (error) {
    if (error instanceof StructuredOutputError) {
      stderr(`${error.message}\n${error.errors.map((detail) => `  - ${detail}\n`).join('')}`)
      return 1
    }
    stderr(`${error instanceof Error ? error.message : String(error)}\n`)
    return 1
  }
}
