const DEFAULT_MAX_BYTES = 100_000
const TOOL_DEFAULT_MAX_BYTES: Record<string, number> = {
  webfetch: 40_000,
  'web-fetch': 40_000,
  'fs.search': 80_000,
  'code.symbols': 80_000,
  'code.dependencies': 80_000,
  'code.diagnostics': 60_000,
  'lsp.diagnostics': 60_000,
  'git.diff': 60_000,
  'git.log': 60_000,
  'git.status': 60_000,
  'terminal.run': 40_000,
}

export interface OutputLimitOptions {
  maxBytes?: number
  toolName?: string
  resumeHint?: string
  sourceBytes?: number
}

export interface EnforcedOutput {
  output: string
  truncated: boolean
  originalBytes: number
  limitBytes: number
}

function parsePositiveByteCount(value: string | undefined): number | null {
  if (!value) return null
  const parsed = Number(value)
  if (!Number.isFinite(parsed) || parsed <= 0) return null
  return Math.floor(parsed)
}

export function resolveDefaultMaxBytes(): number {
  return parsePositiveByteCount(process.env.SEPILOTD_TOOL_OUTPUT_MAX_BYTES) ?? DEFAULT_MAX_BYTES
}

function outputLimitEnvName(toolName: string): string {
  const suffix = toolName
    .trim()
    .toUpperCase()
    .replace(/[^A-Z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
  return `SEPILOTD_TOOL_OUTPUT_MAX_BYTES_${suffix}`
}

export function resolveToolOutputMaxBytes(toolName?: string): number {
  const normalizedToolName = toolName?.trim()
  if (normalizedToolName) {
    const specific = parsePositiveByteCount(process.env[outputLimitEnvName(normalizedToolName)])
    if (specific !== null) return specific
  }

  const global = parsePositiveByteCount(process.env.SEPILOTD_TOOL_OUTPUT_MAX_BYTES)
  if (global !== null) return global

  if (normalizedToolName) {
    return TOOL_DEFAULT_MAX_BYTES[normalizedToolName] ?? DEFAULT_MAX_BYTES
  }

  return DEFAULT_MAX_BYTES
}

export function enforceOutputLimit(raw: string, options: OutputLimitOptions = {}): EnforcedOutput {
  const maxBytes = options.maxBytes ?? resolveToolOutputMaxBytes(options.toolName)
  const buffer = Buffer.from(raw, 'utf8')
  const originalBytes = buffer.byteLength

  if (originalBytes <= maxBytes) {
    return {
      output: raw,
      truncated: false,
      originalBytes,
      limitBytes: maxBytes,
    }
  }

  const sliced = buffer.subarray(0, maxBytes).toString('utf8')
  const tool = options.toolName ?? 'tool'
  const hint = options.resumeHint ?? `narrow ${tool} output (filter/offset/limit) and re-run`
  const reportedBytes = Math.max(originalBytes, options.sourceBytes ?? 0)
  const tail = `\n\n[${tool}: output truncated at ${maxBytes} bytes; original was ${reportedBytes} bytes — ${hint}]`

  return {
    output: sliced + tail,
    truncated: true,
    originalBytes,
    limitBytes: maxBytes,
  }
}

const TERMINAL_CAPTURE_EXTRA_BYTES = 8_192
const STDERR_SEPARATOR = '\n[stderr]\n'
const TERMINAL_RESUME_HINT = 'pipe through head/tail/grep, redirect to a file, or run a more specific command'

function isUtf8Continuation(byte: number | undefined): boolean {
  return byte !== undefined && (byte & 0xc0) === 0x80
}

function afterPartialUtf8(bytes: Buffer, offset: number): number {
  while (offset < bytes.length && isUtf8Continuation(bytes[offset])) offset++
  return offset
}

function beforePartialUtf8(bytes: Buffer, offset: number): number {
  while (offset > 0 && isUtf8Continuation(bytes[offset])) offset--
  return offset
}

function trimIncompleteUtf8End(bytes: Buffer): Buffer {
  let offset = bytes.length - 1
  while (offset > Math.max(0, bytes.length - 4) && isUtf8Continuation(bytes[offset])) offset--
  const lead = bytes[offset] ?? 0
  const length = lead >= 0xf0 && lead <= 0xf4 ? 4 : lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xc2 && lead <= 0xdf ? 2 : 1
  return bytes.length - offset < length ? bytes.subarray(0, offset) : bytes
}

export class BoundedTerminalOutput {
  private readonly head: Buffer[] = []
  private seenBytes = 0
  private tail: Buffer | undefined
  private tailOffset = 0

  constructor(
    private readonly headLimit = resolveToolOutputMaxBytes('terminal.run') + TERMINAL_CAPTURE_EXTRA_BYTES,
    private readonly tailLimit = resolveToolOutputMaxBytes('terminal.run'),
  ) {}

  get byteLength(): number {
    return this.seenBytes
  }

  append(input: Buffer): void {
    const headBytes = Math.min(input.length, Math.max(0, this.headLimit - this.seenBytes))
    if (headBytes > 0) this.head.push(input.subarray(0, headBytes))
    this.seenBytes += input.length
    const chunk = input.subarray(Math.max(headBytes, input.length - this.tailLimit))
    if (chunk.length === 0) return
    this.tail ??= Buffer.allocUnsafe(this.tailLimit)
    const firstPart = chunk.copy(this.tail, this.tailOffset)
    if (firstPart < chunk.length) chunk.copy(this.tail, 0, firstPart)
    this.tailOffset = (this.tailOffset + chunk.length) % this.tailLimit
  }

  read(stream: 'stdout' | 'stderr', decode = (bytes: Buffer) => bytes.toString('utf8')): string {
    const head = Buffer.concat(this.head)
    const omittedBytes = Math.max(0, this.seenBytes - this.headLimit - this.tailLimit)
    const tail = !this.tail ? Buffer.alloc(0)
      : omittedBytes === 0 ? this.tail.subarray(0, this.seenBytes - head.length)
        : Buffer.concat([this.tail.subarray(this.tailOffset), this.tail.subarray(0, this.tailOffset)])
    if (omittedBytes === 0) return decode(Buffer.concat([head, tail]))
    return [
      decode(trimIncompleteUtf8End(head)),
      `[terminal.run ${stream}: at least ${omittedBytes} middle bytes omitted during capture]`,
      decode(tail.subarray(afterPartialUtf8(tail, 0))),
    ].join('\n')
  }
}

function terminalStreamExcerpt(bytes: Buffer, limit: number): string {
  if (bytes.length <= limit) return bytes.toString('utf8')
  if (limit === 0) return ''
  const headBytes = Math.floor(limit / 3)
  const head = bytes.toString('utf8', 0, beforePartialUtf8(bytes, headBytes))
  const tail = bytes.toString('utf8', afterPartialUtf8(bytes, bytes.length - (limit - headBytes)))
  return head && tail ? `${head}\n[… middle omitted …]\n${tail}` : head || tail
}

export function formatTerminalOutput(
  stdout: string,
  stderr = '',
  resumeHint = TERMINAL_RESUME_HINT,
  sourceBytes?: number,
): string {
  const maxBytes = resolveToolOutputMaxBytes('terminal.run')
  const out = Buffer.from(stdout)
  const err = Buffer.from(stderr)
  const separator = stderr ? STDERR_SEPARATOR : ''
  if (out.length + err.length + separator.length <= maxBytes) return stdout + separator + stderr

  const available = Math.max(0, maxBytes - separator.length)
  const firstShare = Math.floor(available / 2)
  const outBudget = Math.min(out.length, Math.max(firstShare, available - err.length))
  const errBudget = Math.min(err.length, available - outBudget)
  const originalSize = sourceBytes === undefined ? '' : `; original was ${sourceBytes} bytes`
  return terminalStreamExcerpt(out, outBudget) + separator + terminalStreamExcerpt(err, errBudget)
    + `\n\n[terminal.run: output truncated at ${maxBytes} bytes${originalSize} — ${resumeHint}]`
}
