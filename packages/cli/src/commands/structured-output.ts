import { readFile } from 'node:fs/promises'
import { Ajv, type ErrorObject, type ValidateFunction } from 'ajv'

export const STRUCTURED_OUTPUT_MAX_REPAIRS = 2
export const STRUCTURED_OUTPUT_MAX_SCHEMA_CHARS = 6_000
const MAX_REPORTED_ERRORS = 8

export class StructuredOutputError extends Error {
  constructor(
    message: string,
    readonly errors: string[] = [],
  ) {
    super(message)
    this.name = 'StructuredOutputError'
  }
}

export interface StructuredOutputSchema {
  schema: Record<string, unknown>
  text: string
  validate: ValidateFunction
}

export async function loadJsonSchemaOption(raw: string): Promise<StructuredOutputSchema> {
  const trimmed = raw.trim()
  let source = trimmed
  if (trimmed.startsWith('@')) {
    try {
      source = await readFile(trimmed.slice(1), 'utf8')
    } catch (error) {
      throw new StructuredOutputError(`Cannot read --json-schema file: ${error instanceof Error ? error.message : String(error)}`)
    }
  }
  let schema: unknown
  try {
    schema = JSON.parse(source)
  } catch {
    throw new StructuredOutputError('--json-schema must be a JSON object or @file containing one.')
  }
  if (!schema || typeof schema !== 'object' || Array.isArray(schema)) {
    throw new StructuredOutputError('--json-schema must be a JSON object.')
  }
  const text = JSON.stringify(schema)
  if (text.length > STRUCTURED_OUTPUT_MAX_SCHEMA_CHARS) {
    throw new StructuredOutputError(`--json-schema is longer than ${STRUCTURED_OUTPUT_MAX_SCHEMA_CHARS} characters.`)
  }
  try {
    const ajv = new Ajv({ allErrors: true, strict: false })
    return { schema: schema as Record<string, unknown>, text, validate: ajv.compile(schema) }
  } catch (error) {
    throw new StructuredOutputError(`Invalid --json-schema: ${error instanceof Error ? error.message : String(error)}`)
  }
}

export function buildStructuredOutputInstructions(schemaText: string): string {
  return [
    'Structured output required.',
    'Do the task as usual, then make your final answer a single JSON value that validates against this JSON Schema:',
    schemaText,
    'The final answer must contain only that JSON value: no prose, no explanation, no Markdown code fence.',
  ].join('\n')
}

export function joinSystemPromptAdditions(...parts: Array<string | undefined>): string | undefined {
  const present = parts.map((part) => part?.trim()).filter((part): part is string => Boolean(part))
  return present.length > 0 ? present.join('\n\n') : undefined
}

export function extractJsonCandidate(text: string): string {
  const trimmed = text.trim()
  const fenced = /```(?:json)?\s*\n?([\s\S]*?)\n?```/i.exec(trimmed)
  if (fenced?.[1]?.trim()) return fenced[1].trim()
  if (/^[[{]/.test(trimmed)) return trimmed
  const start = trimmed.search(/[[{]/)
  const end = Math.max(trimmed.lastIndexOf('}'), trimmed.lastIndexOf(']'))
  return start >= 0 && end > start ? trimmed.slice(start, end + 1) : trimmed
}

export type StructuredOutputCheck =
  | { ok: true; value: unknown }
  | { ok: false; errors: string[] }

function formatAjvError(error: ErrorObject): string {
  return `${error.instancePath || '(root)'} ${error.message ?? 'is invalid'}`
}

export function checkStructuredOutput(validate: ValidateFunction, reply: string): StructuredOutputCheck {
  let value: unknown
  try {
    value = JSON.parse(extractJsonCandidate(reply))
  } catch {
    return { ok: false, errors: ['The final answer is not valid JSON.'] }
  }
  if (validate(value)) return { ok: true, value }
  const errors = (validate.errors ?? []).slice(0, MAX_REPORTED_ERRORS).map(formatAjvError)
  return { ok: false, errors: errors.length > 0 ? errors : ['The value does not match the schema.'] }
}

export function buildStructuredOutputRepairPrompt(errors: readonly string[]): string {
  return [
    'Your final answer did not match the required JSON Schema:',
    ...errors.map((error) => `- ${error}`),
    'Reply again with only the corrected JSON value. Do not call tools or add any other text.',
  ].join('\n')
}

export interface StructuredChatTurn {
  content: string
  sessionId?: string
}

export interface StructuredOutputResult<T extends StructuredChatTurn> {
  value: unknown
  turn: T
  repairs: number
}

export async function runStructuredOutputTurns<T extends StructuredChatTurn>(
  validate: ValidateFunction,
  firstTurn: () => Promise<T>,
  repairTurn: (prompt: string, sessionId: string | undefined) => Promise<T>,
  maxRepairs = STRUCTURED_OUTPUT_MAX_REPAIRS,
): Promise<StructuredOutputResult<T>> {
  let turn = await firstTurn()
  for (let repairs = 0; ; repairs += 1) {
    const check = checkStructuredOutput(validate, turn.content)
    if (check.ok) return { value: check.value, turn, repairs }
    if (repairs >= maxRepairs) {
      throw new StructuredOutputError(
        `The answer did not match --json-schema after ${repairs} correction attempt(s).`,
        check.errors,
      )
    }
    turn = await repairTurn(buildStructuredOutputRepairPrompt(check.errors), turn.sessionId)
  }
}
