import { isSubagentHistoryTool, SCOPED_SUBAGENT_EVIDENCE_OMITTED } from '../../memory/scope.js'
import { redactSensitiveText } from '../../observability/trace-redaction.js'
import { createHash } from 'node:crypto'
import { constants, type BigIntStats } from 'node:fs'
import { lstat, open, opendir, realpath } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, posix, relative, resolve, sep } from 'node:path'
import type { Message, ToolCall, ToolExecutionPosture, ToolResultMetadata, ToolSecurityEffect } from '@sepilotd/core'
import type {
  AgentEvidenceLedger,
  AgentEvidenceLedgerEntry,
  AgentTerminalCheck,
  AgentTerminalCheckIdentity,
  AgentState,
  GraphExecutionContext,
} from './types.js'
import { isExecutorConfirmedReadOnlyObservation } from '../read-only-observation-evidence.js'
import {
  evidenceRequirementMinSourceFiles,
  evidenceRequirementMinSourceObservations,
  evidenceRequirementMinSourceScopes,
  evidenceRequirementRequiresSearch,
  evidenceRequirementUsesRepositoryBreadth,
  sourceToolMatchesEvidenceRequirement,
} from '../evidence-requirement-policy.js'
import { searchPathMatchesReadPath } from './repository-path.js'
import { normalizeTerminalArgs, normalizeTerminalCommandShape, resolveTerminalExpectedExitCodes, terminalCheckIdentity } from '../../tools/terminal.js'
import { managedProcessExitMatchesExpectation } from '../../tools/process.js'
import { parseApplyPatch } from '../../tools/apply-patch-parser.js'
import { artifactPathsMatch, relativePathEscapesRoot, resolveToolPath, resolveWorkspaceEvidencePath } from '../../tools/path-utils.js'
import { COMPACTED_MEMORY_EVIDENCE_OMITTED, isVersionedMemoryReadTool } from '../../memory/auto-retrieve.js'

const MAX_LEDGER_ENTRIES_PER_BUCKET = 80
const MAX_WORKSPACE_CHECK_INPUTS = 2 * MAX_LEDGER_ENTRIES_PER_BUCKET
const MAX_WORKSPACE_ARTIFACT_PATHS = 1024
const MAX_LEDGER_SUMMARY_CHARS = 220
const WORKSPACE_VERIFICATION_READ_BYTES = 128 * 1024
const WORKSPACE_VERIFICATION_CONCURRENCY = 8
const MANAGED_PROCESS_RECEIPT_TOOLS = new Set(['process.start', 'process.read', 'process.follow', 'process.wait', 'process.stop'])
const POSIX_SHELL_EXECUTABLES = new Set(['bash', 'sh', 'zsh', 'dash', 'ksh'])

function validManagedProcessReceipt(value: unknown): value is NonNullable<ToolResultMetadata['managedProcess']> {
  if (!value || typeof value !== 'object') return false
  const receipt = value as Record<string, unknown>
  return typeof receipt.id === 'string' && receipt.id.length > 0 && receipt.id.length <= 200
    && typeof receipt.startedAt === 'string' && receipt.startedAt.length <= 40 && Number.isFinite(Date.parse(receipt.startedAt))
    && (receipt.status === 'running' || receipt.status === 'exited')
    && (receipt.exitCode === null || (typeof receipt.exitCode === 'number' && Number.isInteger(receipt.exitCode)))
    && (receipt.signal === null || typeof receipt.signal === 'string')
    && !resolveTerminalExpectedExitCodes(receipt).error
    && (receipt.launchFailure === undefined || receipt.launchFailure === 'sandbox-setup' || receipt.launchFailure === 'executable-not-found')
    && (receipt.terminationReason === undefined || ['requested', 'ttl', 'daemon-shutdown'].includes(String(receipt.terminationReason)))
}

const CONTENT_READ_TOOL_NAMES = new Set([
  'fs.read',
  'webfetch',
  'browser.navigate',
  'browser.extract',
  'browser.click',
  'browser.evaluate',
  'apps.read',
  'memory.documents.get',
  'memory.daily.read',
  'office.read_active',
  'office.read_selection',
  'process.read',
  'process.follow',
])

const SEARCH_TOOL_NAMES = new Set([
  'fs.glob',
  'fs.search',
  'git.status',
  'git.diff',
  'git.log',
  'code.symbols',
  'code.dependencies',
  'code.diagnostics',
  'lsp',
  'web.search',
  'apps.search',
  'memory.search',
  'memory.graph.search',
  'memory.documents.search',
  'memory.daily.search',
  'skillhub.search',
  'browser.screenshot',
])

export function toolProvidesContentReadEvidence(tool: string): boolean {
  return CONTENT_READ_TOOL_NAMES.has(tool)
}

export function toolProvidesSearchEvidence(tool: string): boolean {
  return SEARCH_TOOL_NAMES.has(tool)
}
const BROWSER_VISUAL_AUDIT_TOOL_NAMES = new Set([
  'browser.screenshot',
  'browser.click',
  'browser.evaluate',
])

function isNonEvidentialSearchOutput(output: string): boolean {
  return /^\[no matches(?: after offset \d+)?\]$/i.test(output.trim())
}

export function isNonEvidentialReadOutput(output: string): boolean {
  const trimmed = output.trim()
  if (!trimmed) return true
  return /^\[fs\.read: offset \d+ is past (?:the scanned )?end of file/i.test(trimmed)
}

const DIRECT_FILE_MUTATION_TOOL_NAMES = new Set(['fs.write', 'fs.append', 'fs.edit', 'fs.move', 'apply_patch'])

function terminalRunCommandText(args: Record<string, unknown> | undefined): string {
  if (!args) return ''
  if (typeof args.cmd === 'string') return args.cmd
  if (typeof args.command === 'string') return args.command
  if (Array.isArray(args.command) && args.command.every((entry) => typeof entry === 'string')) {
    return args.command.join(' ')
  }
  if (typeof args.executable !== 'string') return ''
  const argv = Array.isArray(args.args)
    ? args.args.filter((entry): entry is string => typeof entry === 'string')
    : []
  return [args.executable, ...argv].join(' ')
}

function terminalRunLooksLikeFileMutation(args: Record<string, unknown> | undefined): boolean {
  const command = terminalRunCommandText(args)
  if (!command.trim()) return false
  const normalized = command.replace(/\s+/g, ' ')
  const withoutBenignStdoutRedirection = normalized
    .replace(/\b[12]?>&\d\b/g, ' ')
    .replace(/\b[12]?>\s*\/dev\/null\b/g, ' ')
  return (
    /(^|[^0-9])(?:>|>>|1>)\s*(?![&0-9]|\/dev\/null\b)(?:"[^"]+"|'[^']+'|[^\s;&|]+)/.test(withoutBenignStdoutRedirection)
    || /(?:^|[\s;&|])tee\s+(?:-[a-zA-Z]*a[a-zA-Z]*\s+)?(?!\/dev\/null\b)(?:"[^"]+"|'[^']+'|[^\s;&|]+)/.test(normalized)
    || /(?:^|[\s;&|])(?:touch|mkdir|cp|mv|rm)\b/.test(normalized)
    || /(?:^|[\s;&|])(?:sed\s+-i|perl\s+-pi|git\s+apply|patch)\b/.test(normalized)
    || containsInlineFileWrite(normalized)
    || /\b(?:npm|pnpm|yarn|bun)\s+(?:create|init)\b/.test(normalized)
    || /\bnpx\s+(?:create-|degit\b|shadcn\b)/.test(normalized)
  )
}

function containsInlineFileWrite(code: string): boolean {
  return /\b(?:fs\.)?(?:writeFileSync|writeFile|appendFileSync|appendFile)\s*\(/u.test(code)
    || /\.(?:write_text|write_bytes)\s*\(/u.test(code)
    || /\bopen\s*\([^)]*,\s*['"][^'"]*[wa+][^'"]*['"]/u.test(code)
}

function inlineProgram(executable: string, argv: readonly string[]): string | undefined {
  if (/^(?:node|bun|deno|python[\d.]*|pypy[\d.]*|ruby|perl|php)$/u.test(executable)) {
    for (const [index, option] of argv.entries()) {
      if (['-c', '-e', '-p', '--eval', '--print'].includes(option) || (index === 0 && option === 'eval')) {
        return argv[index + 1]
      }
      if (!option.startsWith('-') || option === '--') break
    }
  }
}

function processStartMayWrite(args: Record<string, unknown>): boolean {
  if (args.actionPurpose === 'mutate') return true
  if (typeof args.executable !== 'string') return false
  const executable = args.executable.trim().split(/[\\/]/u).at(-1)?.replace(/\.exe$/iu, '') ?? ''
  const argv = Array.isArray(args.args) ? args.args.filter((value): value is string => typeof value === 'string') : []
  if (POSIX_SHELL_EXECUTABLES.has(executable)) {
    const command = argv[posixShellCommandIndex(argv)]
    return command !== undefined && terminalRunLooksLikeFileMutation({ cmd: command })
  }
  const program = inlineProgram(executable, argv)
  if (program !== undefined) return containsInlineFileWrite(program)
  const operation = typeof argv[0] === 'string' && /^[a-z-]+$/iu.test(argv[0]) ? [argv[0]] : []
  return terminalRunLooksLikeFileMutation({ executable, args: operation })
}

const SHELL_STATE_OR_CONTROL_COMMANDS = new Set([
  '.', 'source', 'eval', 'exec', 'exit', 'return', 'break', 'continue', 'trap', 'set', 'shift',
  'unset', 'read', 'readarray', 'mapfile', 'getopts', 'let', 'declare', 'typeset',
  'local', 'export', 'readonly', 'printf', 'builtin', 'command', 'enable',
  'alias', 'unalias', 'hash', 'shopt',
  'if', 'then', 'else', 'elif', 'fi', 'for', 'while', 'until', 'do', 'done',
  'case', 'esac', 'select', 'function', 'coproc', 'time', '[[', ']]',
])

function cleanupPreservesCapturedShellStatus(cleanup: string): boolean {
  if (/[\\$=(){}&|<>#!\x60]/u.test(cleanup)) return false
  return cleanup.replace(/['"]/gu, '').split(/[;\n]/u).every(segment => {
    const commandName = segment.trim().split(/\s+/u)[0] ?? ''
    return !SHELL_STATE_OR_CONTROL_COMMANDS.has(commandName)
  })
}

type ShellStatusSegment = { command: string; next: 'and' | 'pipe' | 'sequence' | 'end' }

function shellStatusSegments(source: string, bash: boolean): ShellStatusSegment[] | null {
  const segments: ShellStatusSegment[] = []
  let start = 0
  let quote: '"' | "'" | undefined
  for (let index = 0; index < source.length; index += 1) {
    const char = source[index]
    const pair = source.slice(index, index + 2)
    if (quote === "'") {
      if (char === quote) quote = undefined
      continue
    }
    if (char === '\\') {
      index += 1
      continue
    }
    if (pair === '$(' || char === '\x60') return null
    if (quote) {
      if (char === quote) quote = undefined
      continue
    }
    if (char === '"' || char === "'") {
      quote = char
      continue
    }
    if (pair === '||' || pair === '<<' || /[(){}]/u.test(char ?? '')) return null
    if (!bash && (pair === '&>' || pair === '|&')) return null
    if (pair === '>&' || pair === '<&' || pair === '&>') {
      index += 1
      continue
    }
    if (char === '&' && pair !== '&&') return null
    if (char === '#' && (index === start || /\s/u.test(source[index - 1] ?? ''))) return null
    let next: ShellStatusSegment['next']
    if (pair === '&&') next = 'and'
    else if (char === '|') next = 'pipe'
    else if (char === ';' || char === '\n') next = 'sequence'
    else continue
    const command = source.slice(start, index).trim()
    if (command) segments.push({ command, next })
    else if (char !== '\n') return null
    if (pair === '&&' || pair === '|&') index += 1
    start = index + 1
  }
  const command = source.slice(start).trim()
  if (quote) return null
  if (command) segments.push({ command, next: 'end' })
  else if (segments.at(-1)?.next === 'sequence') segments.at(-1)!.next = 'end'
  else return null
  return segments
}

function shellStatusOptions(options: readonly string[], startup = false): { errexit: boolean; pipefail: boolean } | null {
  let errexit = false
  let pipefail = false
  for (let index = 0; index < options.length; index += 1) {
    const flags = options[index]!
    if (startup && (flags === '--noprofile' || flags === '--norc')) continue
    if (!(startup ? /^-[eEulxoB]+$/u : /^-[eEuxoB]+$/u).test(flags)) return null
    if (flags.includes('e')) errexit = true
    if (flags.includes('o')) {
      const option = options[++index]
      if (option === 'pipefail') pipefail = true
      else if (option === 'errexit') errexit = true
      else if (option !== 'nounset' && option !== 'xtrace') return null
    }
  }
  return { errexit, pipefail }
}

function simpleShellStatusIsReliable(source: string, invocationOptions: readonly string[], executable: string): boolean {
  const segments = shellStatusSegments(source, executable === 'bash')
  const initial = shellStatusOptions(invocationOptions, true)
  if (!segments?.length || !initial) return false
  let { errexit, pipefail } = initial
  const setup = segments[0]!
  if (setup.next === 'sequence' && /^set\s+-/u.test(setup.command)) {
    const options = shellStatusOptions(setup.command.split(/\s+/u).slice(1))
    if (!options) return false
    errexit ||= options.errexit
    pipefail ||= options.pipefail
    segments.shift()
  }
  let conditionalList = false
  for (const { command, next } of segments) {
    const firstWord = command.split(/[\s<>&]/u, 1)[0]!
    if (!firstWord || firstWord === '!' || SHELL_STATE_OR_CONTROL_COMMANDS.has(firstWord)) return false
    if (/^\d+[<>]/u.test(command)) return false
    if (firstWord !== '[' && /[\\'"\x24=*?[\]~]/u.test(firstWord)) return false
    const executable = firstWord.split('/').at(-1)
    if (executable && POSIX_SHELL_EXECUTABLES.has(executable)) return false
    if (next === 'pipe' && !pipefail) return false
    if (next === 'and') conditionalList = true
    if (next === 'sequence' && (!errexit || conditionalList)) return false
  }
  return segments.length > 0
}

function posixShellCommandIndex(argv: readonly string[]): number {
  for (let index = 0; index < argv.length; index += 1) {
    const option = argv[index]!
    if (option === '--' || !option.startsWith('-')) break
    if (/^-[^-]*c/u.test(option)) return index + 1
    if (/^-[^-]*[oO]$/u.test(option)) index += 1
  }
  return -1
}

export function terminalRunHasReliableSuccessStatus(
  args: Record<string, unknown> | undefined,
): boolean {
  if (!args) return true
  const executable = typeof args.executable === 'string'
    ? args.executable.split(/[\\/]/).at(-1)?.toLowerCase().replace(/\.exe$/u, '') ?? ''
    : ''
  const argv = Array.isArray(args.args)
    ? args.args.filter((entry): entry is string => typeof entry === 'string')
    : []
  const shellCommandIndex = POSIX_SHELL_EXECUTABLES.has(executable) ? posixShellCommandIndex(argv) : -1
  const shellOptions = shellCommandIndex >= 0 ? argv.slice(0, shellCommandIndex - 1) : []
  if (shellCommandIndex >= 0) {
    const commandOption = argv[shellCommandIndex - 1]!.replace('c', '')
    if (commandOption !== '-') shellOptions.push(commandOption)
  }
  const command = typeof args.command === 'string'
    ? args.command
    : typeof args.cmd === 'string'
      ? args.cmd
      : Array.isArray(args.command) && args.command.every((entry) => typeof entry === 'string')
        ? args.command.join(' ')
    : POSIX_SHELL_EXECUTABLES.has(executable)
      ? (shellCommandIndex >= 0 ? argv[shellCommandIndex] : argv.at(-1)) ?? ''
      : ''
  if (!command.trim()) return true

  const assignments = [...command.matchAll(
    /(?:^|[;\n])\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\$\?\s*;/gu,
  )]
  const assignment = assignments.length === 1 ? assignments[0] : undefined
  const finalExit = command.match(
    /(?:^|[;\n])\s*exit\s+("?)\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))\1\s*;?\s*$/u,
  )
  let statusCommand = command
  if (assignments.length > 0 || finalExit) {
    if (assignment?.index === undefined || finalExit?.index === undefined) return false
    const capturedName = assignment[1]
    const exitName = finalExit[2] ?? finalExit[3]
    const cleanup = command.slice(
      assignment.index + assignment[0].length,
      finalExit.index,
    )
    if (
      capturedName !== exitName
      || assignment.index === 0
      || !cleanupPreservesCapturedShellStatus(cleanup)
    ) return false
    statusCommand = command.slice(0, assignment.index)
  }

  return simpleShellStatusIsReliable(statusCommand, shellOptions, executable)
}

export function terminalRunReturnedBeforeExit(args: Record<string, unknown> | undefined, timedOut?: boolean): boolean {
  return args?.runInBackground === true || timedOut === true
}

function shellPathToken(match: RegExpMatchArray): string | null {
  const raw = match[1] ?? match[2] ?? match[3]
  if (!raw || raw === '/dev/null') return null
  return normalizeEvidencePath(raw)
}

function stripShellHeredocBodies(command: string): string {
  const out: string[] = []
  let terminator: string | null = null
  for (const line of command.split('\n')) {
    if (terminator) {
      if (line.trim() === terminator) terminator = null
      continue
    }
    out.push(line)
    const heredoc = line.match(/<<-?\s*['"]?([A-Za-z_][A-Za-z0-9_-]*)['"]?/)
    if (heredoc?.[1]) {
      terminator = heredoc[1]
    }
  }
  return out.join('\n')
}

function extractTerminalRunMutationPaths(args: Record<string, unknown> | undefined): string[] {
  if (!args) return []
  const normalized = normalizeTerminalCommandShape(args)
  const executable = basename(String(normalized.executable ?? ''))
  const argv = normalizeTerminalArgs(normalized.args, executable)
  const shell = POSIX_SHELL_EXECUTABLES.has(executable) ? argv[posixShellCommandIndex(argv)] : undefined
  const paths = new Set<string>()
  if (shell !== undefined) {
    const tokens = stripShellHeredocBodies(shell).matchAll(
      /(?:^|(?<=[\s;&|]))#[^\n]*|(?:[^\s"'\\;&|<>`]|\\[\s\S]|'(?:[^']*)'|"(?:\\[\s\S]|[^"\\])*")+|>>?|&&?|\|\|?|[;\n<`]/gu,
    )
    let redirect = false
    let commandStart = true
    let tee = false
    for (const [token] of tokens) {
      if (token.startsWith('#')) continue
      if (redirect || tee) {
        if (tee && /^-[a-z]+$/iu.test(token)) continue
        const match = token.match(/^(?:"([^"$`\\]+)"|'([^']+)'|([^\s"'\\;&|<>$*`?()[\]{}~]+))$/u)
        const path = match && shellPathToken(match)
        if (path) paths.add(path)
      }
      redirect = token === '>' || token === '>>'
      tee = commandStart && token === 'tee'
      commandStart = /^(?:&&?|\|\|?|;|\n)$/u.test(token)
    }
  } else if (executable === 'tee') {
    for (const arg of argv.filter(arg => !arg.startsWith('-') && arg !== '/dev/null')) {
      const path = normalizeEvidencePath(arg)
      if (path) paths.add(path)
    }
  }
  const simpleCommand = shell === undefined ? normalized : normalizeTerminalCommandShape({ cmd: shell })
  const programExecutable = basename(String(simpleCommand.executable ?? ''))
  const command = inlineProgram(programExecutable, normalizeTerminalArgs(simpleCommand.args, programExecutable)) ?? ''
  for (const match of command.matchAll(
    /\b(?:fs\.)?(?:writeFileSync|writeFile|appendFileSync|appendFile)\s*\(\s*(?:"([^"]+)"|'([^']+)'|`([^`]+)`)/g,
  )) {
    const path = shellPathToken(match)
    if (path) paths.add(path)
  }
  for (const match of command.matchAll(
    /\bopen\s*\(\s*(?:"([^"]+)"|'([^']+)'|`([^`]+)`)\s*,\s*['"][^'"]*[wa+][^'"]*['"]/g,
  )) {
    const path = shellPathToken(match)
    if (path) paths.add(path)
  }
  return [...paths]
}

export function toolCallMayMutateFiles(
  toolName: string,
  args: Record<string, unknown> | undefined,
): boolean {
  if (DIRECT_FILE_MUTATION_TOOL_NAMES.has(toolName)) return true
  return toolName === 'terminal.run' && terminalRunLooksLikeFileMutation(args)
}

export function toolCallMayChangeWorkspace(
  toolName: string,
  args: Record<string, unknown> | undefined,
  securityEffect?: ToolSecurityEffect,
): boolean {
  return securityEffect === 'workspace-write' || toolCallMayMutateFiles(toolName, args)
    || declaresTerminalWorkspaceMutation(toolName, args)
}

function declaresTerminalWorkspaceMutation(toolName: string, args: Record<string, unknown> | undefined): boolean {
  return toolName === 'terminal.run' && args?.actionPurpose === 'mutate'
}

function terminalPurposeAllowsValidation(actionPurpose: unknown): boolean {
  return actionPurpose === 'validate' || actionPurpose === undefined
}

export function toolCallRepresentsProductMutation(
  toolName: string,
  args: Record<string, unknown> | undefined,
): boolean {
  if (DIRECT_FILE_MUTATION_TOOL_NAMES.has(toolName)) return toolName !== 'fs.write' || args?.temporary !== true
  return toolName === 'terminal.run'
    && args?.actionPurpose === 'mutate'
    && terminalRunLooksLikeFileMutation(args)
}

const VALIDATION_TOOL_NAMES = new Set([
  'terminal.run',
  'assistant.status',
  'gitea.actions.runs.inspect',
  'system.info',
  'usage.report',
  'process.list',
  'process.sessions',
  'process.follow',
  'service.status',
  'service.logs',
  'service.healthcheck',
  'schedule_list',
  'schedule_runs',
])

export function emptyEvidenceLedger(): AgentEvidenceLedger {
  return {
    sourceReads: [],
    sourceSearches: [],
    artifactWrites: [],
    artifactReadBacks: [],
    validationRuns: [],
    errors: [],
  }
}

export function cloneEvidenceLedger(
  ledger: AgentEvidenceLedger | undefined,
): AgentEvidenceLedger | undefined {
  if (!ledger) return undefined
  const cloneCheck = <T extends AgentTerminalCheckIdentity>(check: T): T => ({
    ...check,
    ...(check.expectedExitCodes ? { expectedExitCodes: [...check.expectedExitCodes] } : {}),
    ...(check.validationInputs ? { validationInputs: [...check.validationInputs] } : {}),
    ...(check.validationOptionalInputs ? { validationOptionalInputs: [...check.validationOptionalInputs] } : {}),
  })
  const cloneEntry = (entry: AgentEvidenceLedgerEntry): AgentEvidenceLedgerEntry => ({
    ...entry,
    ...(entry.defects ? { defects: [...entry.defects] } : {}),
    ...(entry.relocation ? { relocation: { ...entry.relocation } } : {}),
    ...(entry.managedProcessMutationPaths ? { managedProcessMutationPaths: [...entry.managedProcessMutationPaths] } : {}),
    ...(entry.terminalCheck ? { terminalCheck: cloneCheck(entry.terminalCheck) } : {}),
    ...(entry.origin ? { origin: { ...entry.origin } } : {}),
  })
  return {
    sourceReads: ledger.sourceReads.map(cloneEntry),
    sourceSearches: ledger.sourceSearches.map(cloneEntry),
    artifactWrites: ledger.artifactWrites.map(cloneEntry),
    artifactReadBacks: ledger.artifactReadBacks.map(cloneEntry),
    validationRuns: ledger.validationRuns.map(cloneEntry),
    errors: ledger.errors.map(cloneEntry),
    ...(ledger.artifactWorkspaceCwd ? { artifactWorkspaceCwd: ledger.artifactWorkspaceCwd } : {}),
    ...(ledger.terminalChecks ? { terminalChecks: ledger.terminalChecks.map(cloneCheck) } : {}),
    ...(ledger.terminalCheckLimitReached ? { terminalCheckLimitReached: true } : {}),
    ...(ledger.workspaceArtifactScope ? { workspaceArtifactScope: {
      ...ledger.workspaceArtifactScope, mutations: ledger.workspaceArtifactScope.mutations.map(mutation => ({ ...mutation })),
    } } : {}),
    ...(ledger.workspaceVerificationBasis ? { workspaceVerificationBasis: {
      root: ledger.workspaceVerificationBasis.root,
      ...(ledger.workspaceVerificationBasis.rootAnchor ? { rootAnchor: { ...ledger.workspaceVerificationBasis.rootAnchor } } : {}),
      ...(ledger.workspaceVerificationBasis.requiresRefresh ? { requiresRefresh: true } : {}),
      files: ledger.workspaceVerificationBasis.files.map(file => ({ ...file })),
      ...(ledger.workspaceVerificationBasis.checkInputs ? {
        checkInputs: ledger.workspaceVerificationBasis.checkInputs.map(input => ({ ...input })),
      } : {}),
      ...(ledger.workspaceVerificationBasis.checkInputLimitReached ? { checkInputLimitReached: true } : {}),
    } } : {}),
    ...(ledger.lastPossibleWorkspaceChange
      ? { lastPossibleWorkspaceChange: { ...ledger.lastPossibleWorkspaceChange } }
      : {}),
    ...(ledger.resumedVerificationBoundary
      ? { resumedVerificationBoundary: { ...ledger.resumedVerificationBoundary } }
      : {}),
  }
}

export type EvidenceOrderMarker = Pick<AgentEvidenceLedgerEntry, 'ts' | 'order'>

function normalizedEvidenceOrder(marker: EvidenceOrderMarker): number | undefined {
  return typeof marker.order === 'number' && Number.isFinite(marker.order)
    ? marker.order
    : undefined
}

export function compareEvidenceOrder(
  left: EvidenceOrderMarker,
  right: EvidenceOrderMarker,
): number {
  const leftOrder = normalizedEvidenceOrder(left)
  const rightOrder = normalizedEvidenceOrder(right)
  if (leftOrder !== undefined && rightOrder !== undefined && leftOrder !== rightOrder) {
    return leftOrder - rightOrder
  }
  return left.ts - right.ts
}

export function evidenceEntryOccursAfter(
  entry: EvidenceOrderMarker,
  marker: EvidenceOrderMarker,
): boolean {
  const entryOrder = normalizedEvidenceOrder(entry)
  const markerOrder = normalizedEvidenceOrder(marker)
  if (entryOrder !== undefined && markerOrder !== undefined) {
    return entryOrder > markerOrder
  }
  return entry.ts > marker.ts
}

export function latestWorkspaceChangeOrder(
  ledger: Pick<AgentEvidenceLedger, 'artifactWrites' | 'lastPossibleWorkspaceChange'> | undefined,
): EvidenceOrderMarker | null {
  let latest = ledger?.lastPossibleWorkspaceChange ?? null
  for (const entry of ledger?.artifactWrites ?? []) {
    if (entry.status === 'success' && (!latest || compareEvidenceOrder(entry, latest) > 0)) {
      latest = { ts: entry.ts, order: entry.order }
    }
  }
  return latest
}

type WorkspaceVerificationLedger = Pick<AgentEvidenceLedger, 'artifactWrites' | 'lastPossibleWorkspaceChange' | 'resumedVerificationBoundary'>

export function latestWorkspaceVerificationOrder(ledger: WorkspaceVerificationLedger | undefined): EvidenceOrderMarker | null {
  const change = latestWorkspaceChangeOrder(ledger)
  const resumed = ledger?.resumedVerificationBoundary
  return resumed && (!change || compareEvidenceOrder(resumed, change) > 0) ? resumed : change
}

export function markVerificationInterrupted(ledger: AgentEvidenceLedger | undefined, recoveredToolCallId?: string): void {
  const matches = (entry: { toolCallId?: string }) => !recoveredToolCallId || entry.toolCallId === recoveredToolCallId
  if (!ledger || !(
    ledger.artifactReadBacks.some(entry => matches(entry) && entry.status === 'success')
    || ledger.terminalChecks?.some(matches)
    || ledger.validationRuns.some(entry => matches(entry) && (entry.verified || entry.actionPurpose === 'validate' || entry.managedProcessId && entry.managedProcessMutationPaths === undefined))
    || ledger.errors.some(entry => matches(entry) && entry.actionPurpose === 'validate' && entry.executionObserved)
  )) return
  ledger.resumedVerificationBoundary = { ts: Date.now(), order: nextEvidenceOrder(ledger) }
}

function allEvidenceLedgerEntries(ledger: AgentEvidenceLedger): AgentEvidenceLedgerEntry[] {
  return [
    ...ledger.sourceReads,
    ...ledger.sourceSearches,
    ...ledger.artifactWrites,
    ...ledger.artifactReadBacks,
    ...ledger.validationRuns,
    ...ledger.errors,
  ]
}

export function nextEvidenceOrder(ledger: AgentEvidenceLedger): number {
  const entries = allEvidenceLedgerEntries(ledger)
  const maxExistingOrder = entries.reduce((max, entry) => {
    const order = normalizedEvidenceOrder(entry)
    return order === undefined ? max : Math.max(max, order)
  }, 0)
  return Math.max(maxExistingOrder, ...(ledger.terminalChecks?.map(check => check.order ?? 0) ?? []),
    ledger.lastPossibleWorkspaceChange?.order ?? 0, ledger.resumedVerificationBoundary?.order ?? 0, entries.length) + 1
}

type WorkspaceVerificationBasis = NonNullable<AgentEvidenceLedger['workspaceVerificationBasis']>
type WorkspaceArtifactScope = NonNullable<AgentEvidenceLedger['workspaceArtifactScope']>
type WorkspaceArtifactMutation = WorkspaceArtifactScope['mutations'][number]

function isMissingPath(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException)?.code
  return code === 'ENOENT' || code === 'ENOTDIR'
}

function workspaceNodeRevision(info: BigIntStats): string | null {
  if (info.isDirectory()) return [info.dev, info.ino, info.mode].join(':')
  if (!info.isFile() && !info.isSymbolicLink()) return null
  return [info.dev, info.ino, info.mode, info.size, info.mtimeNs, info.ctimeNs].join(':')
}

async function observeWorkspaceRoot(path: string): Promise<{ root: string; revision: string } | undefined> {
  if (!isAbsolute(path)) return undefined
  try {
    const root = await realpath(path)
    const directory = await lstat(root, { bigint: true })
    if (!directory.isDirectory()) return undefined
    return { root, revision: [directory.dev, directory.ino, directory.mode].join(':') }
  } catch {
    return undefined
  }
}

function matchesWorkspaceRoot(
  basis: WorkspaceVerificationBasis,
  observed: Awaited<ReturnType<typeof observeWorkspaceRoot>>,
): boolean {
  if (!basis.rootAnchor) return false
  if (!observed) return basis.rootAnchor.revision === null
  return observed.root === basis.root && observed.revision === basis.rootAnchor.revision
}

function relativeToVerificationRoot(lexicalRoot: string, root: string, absolute: string): string {
  const path = relative(lexicalRoot, absolute)
  return relativePathEscapesRoot(path) ? relative(root, absolute) : path
}

async function workspaceRegularFileRevision(path: string, size: bigint, revision: string): Promise<string | null> {
  try {
    const handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0))
    try {
      const opened = await handle.stat({ bigint: true })
      if (!opened.isFile() || workspaceNodeRevision(opened) !== revision) return null
      const canonical = await realpath(path)
      if (relative(dirname(path), dirname(canonical)) !== '') return null
      const hash = createHash('sha256')
      const maximum = BigInt(WORKSPACE_VERIFICATION_READ_BYTES)
      const buffer = Buffer.allocUnsafe(Math.max(1, Number(size < maximum ? size : maximum)))
      let remaining = size
      while (remaining > 0n) {
        const length = remaining < BigInt(buffer.length) ? Number(remaining) : buffer.length
        const { bytesRead } = await handle.read(buffer, 0, length, null)
        if (bytesRead === 0) return null
        hash.update(buffer.subarray(0, bytesRead))
        remaining -= BigInt(bytesRead)
      }
      if ((await handle.read(buffer, 0, 1, null)).bytesRead !== 0) return null
      const [finished, named, resolved] = await Promise.all([
        handle.stat({ bigint: true }), lstat(path, { bigint: true }), realpath(path),
      ])
      if (resolved !== canonical || !named.isFile() || workspaceNodeRevision(named) !== revision
        || workspaceNodeRevision(finished) !== revision) return null
      return `${revision}:sha256:${hash.digest('hex')}`
    } finally {
      await handle.close()
    }
  } catch {
    return null
  }
}

async function missingWorkspaceAncestor(root: string, path: string): Promise<'missing' | undefined> {
  for (let child = path; child !== root; child = dirname(child)) {
    let parent: string
    try {
      parent = await realpath(dirname(child))
    } catch (error) {
      if (isMissingPath(error)) continue
      return undefined
    }
    if (relativePathEscapesRoot(relative(root, parent))) return undefined
    try {
      await lstat(resolve(parent, basename(child)))
      return undefined
    } catch (error) {
      return isMissingPath(error) ? 'missing' : undefined
    }
  }
}

type WorkspaceVerificationPath = Pick<NonNullable<WorkspaceVerificationBasis['checkInputs']>[number], 'path' | 'kind'>

type WorkspacePathLocation = {
  path: string
  revision: string
  fileSize?: bigint
  link?: { path: string; revision: string }
}

async function locateWorkspacePath(
  root: string, lexicalPath: string, kind: WorkspaceVerificationPath['kind'],
): Promise<WorkspacePathLocation | 'missing' | undefined> {
  if (lexicalPath === root) {
    const info = await lstat(root, { bigint: true }).catch(() => undefined)
    const revision = info?.isDirectory() && (kind === undefined || kind === 'directory') ? workspaceNodeRevision(info) : null
    return revision ? { path: root, revision } : undefined
  }
  const matchesKind = (info: BigIntStats) => kind === undefined
    || (kind === 'directory' ? info.isDirectory() : info.isFile())
  const allowMissing = kind === undefined || kind === 'optional-file'
  const lexicalParent = dirname(lexicalPath)
  let parent: string
  try {
    parent = await realpath(lexicalParent)
  } catch (error) {
    return allowMissing && isMissingPath(error) ? missingWorkspaceAncestor(root, lexicalParent) : undefined
  }
  if (relativePathEscapesRoot(relative(root, parent))) return undefined
  const literal = resolve(parent, basename(lexicalPath))
  let observed: BigIntStats
  try {
    observed = await lstat(literal, { bigint: true })
  } catch (error) {
    return allowMissing && isMissingPath(error) ? 'missing' : undefined
  }
  const revision = workspaceNodeRevision(observed)
  if (!revision) return undefined
  if (!observed.isSymbolicLink()) {
    if (!matchesKind(observed)) return undefined
    return { path: literal, revision, ...(observed.isFile() ? { fileSize: observed.size } : {}) }
  }
  try {
    const target = await realpath(literal)
    if (relativePathEscapesRoot(relative(root, target))) return undefined
    const targetInfo = await lstat(target, { bigint: true })
    const targetRevision = workspaceNodeRevision(targetInfo)
    if (!targetRevision || targetInfo.isSymbolicLink() || !matchesKind(targetInfo)) return undefined
    return { path: target, revision: targetRevision, link: { path: literal, revision },
      ...(targetInfo.isFile() ? { fileSize: targetInfo.size } : {}) }
  } catch {
    return undefined
  }
}

interface WorkspacePathObservation {
  lexicalPath: string
  kind: WorkspaceVerificationPath['kind']
  location: WorkspacePathLocation | 'missing'
  revision: string
}

async function observeWorkspacePath(root: string, { path, kind }: WorkspaceVerificationPath): Promise<WorkspacePathObservation | null | undefined> {
  const unknown = kind ? undefined : null
  if (!isAbsolute(root) || isAbsolute(path)) return unknown
  const absolute = resolve(root, path)
  const workspacePath = relative(root, absolute)
  if (relativePathEscapesRoot(workspacePath)) return unknown
  const lexicalPath = workspacePath ? absolute : root
  const location = await locateWorkspacePath(root, lexicalPath, kind)
  if (!location) return unknown
  if (location === 'missing') return { lexicalPath, kind, location, revision: 'missing' }
  const revision = location.fileSize === undefined ? location.revision
    : await workspaceRegularFileRevision(location.path, location.fileSize, location.revision)
  if (revision === null) return null
  return {
    lexicalPath, kind, location,
    revision: location.link
      ? JSON.stringify([relative(root, location.link.path), location.link.revision, relative(root, location.path), revision])
      : location.path === lexicalPath ? revision : JSON.stringify([relative(root, location.path), revision]),
  }
}

async function confirmWorkspacePath(root: string, { lexicalPath, kind, location, revision }: WorkspacePathObservation): Promise<string | null> {
  const after = await locateWorkspacePath(root, lexicalPath, kind)
  if (location === 'missing') return after === 'missing' ? revision : null
  if (!after || after === 'missing' || location.path !== after.path || location.revision !== after.revision
    || location.link?.path !== after.link?.path || location.link?.revision !== after.link?.revision) return null
  return revision
}

async function mapVerificationBatch<T, R>(items: readonly T[], read: (item: T) => Promise<R>): Promise<R[]> {
  const results: R[] = []
  for (let index = 0; index < items.length; index += WORKSPACE_VERIFICATION_CONCURRENCY) {
    const batch = items.slice(index, index + WORKSPACE_VERIFICATION_CONCURRENCY)
    results.push(...await Promise.all(batch.map(read)))
  }
  return results
}

async function workspacePathRevisions(root: string, paths: WorkspaceVerificationPath[]): Promise<(string | null | undefined)[]> {
  const observations = await mapVerificationBatch(paths, path => observeWorkspacePath(root, path))
  return mapVerificationBatch(observations, async observation =>
    observation ? confirmWorkspacePath(root, observation) : observation)
}

function invalidateWorkspaceVerification(ledger: AgentEvidenceLedger): void {
  const basis = ledger.workspaceVerificationBasis
  if (basis?.requiresRefresh) return
  ledger.lastPossibleWorkspaceChange = { ts: Date.now(), order: nextEvidenceOrder(ledger) }
  if (basis) basis.requiresRefresh = true
}

export async function reconcileWorkspaceVerification(ledger: AgentEvidenceLedger | undefined): Promise<boolean> {
  const basis = ledger?.workspaceVerificationBasis
  if (!ledger || !basis || basis.requiresRefresh) return false
  const anchor = basis.rootAnchor
  if (anchor && matchesWorkspaceRoot(basis, await observeWorkspaceRoot(anchor.path))) {
    if (anchor.revision === null) return false
    const paths = [...basis.files, ...(basis.checkInputs ?? [])]
    const current = await workspacePathRevisions(basis.root, paths)
    if (paths.every(({ revision }, index) => revision === (current[index] ?? null))
      && matchesWorkspaceRoot(basis, await observeWorkspaceRoot(anchor.path))) return false
  }
  invalidateWorkspaceVerification(ledger)
  return true
}

function observedArtifactPath(entry: AgentEvidenceLedgerEntry, sessionCwd?: string): string | undefined {
  if (entry.executionObserved !== true || entry.origin || entry.status !== 'success' || !entry.path) return undefined
  if (entry.relocation) return entry.relocation.to
  const terminalPosture = entry.tool === 'terminal.run' ? entry.executionPosture : undefined
  if (terminalPosture?.sandbox.active && terminalPosture.sandbox.mode === 'docker') {
    const { mountRoot, cwd } = terminalPosture.filesystem
    if (!mountRoot || !cwd) return undefined
    const hostRelativeCwd = relative(mountRoot, cwd)
    if (relativePathEscapesRoot(hostRelativeCwd)) return undefined
    const containerCwd = posix.resolve('/workspace', hostRelativeCwd.split(sep).join('/'))
    const mountedPath = posix.relative('/workspace', posix.resolve(containerCwd, entry.path)).split('/').join(sep)
    return relativePathEscapesRoot(mountedPath) ? undefined : resolve(mountRoot, mountedPath)
  }
  const cwd = terminalPosture?.filesystem.cwd ?? sessionCwd
  return cwd ? resolveWorkspaceEvidencePath(entry.path, cwd) : entry.path
}

function observedArtifactMutation(entry: AgentEvidenceLedgerEntry, cwd?: string): WorkspaceArtifactMutation | undefined {
  const path = observedArtifactPath(entry, cwd)
  if (path) return { path, ...(entry.relocation ? { from: entry.relocation.from } : {}) }
}

function rememberArtifactMutation(scope: WorkspaceArtifactScope, mutation: WorkspaceArtifactMutation): void {
  if (scope.incomplete === 'limit') return
  if (!mutation.from) {
    for (let i = scope.mutations.length - 1; i >= 0; i--) {
      const previous = scope.mutations[i]!
      if (previous.from) break
      if (previous.path === mutation.path) return
    }
  }
  if (scope.mutations.length >= MAX_WORKSPACE_ARTIFACT_PATHS) scope.incomplete = 'limit'
  else scope.mutations.push(mutation)
}

function workspaceArtifactScope(ledger: AgentEvidenceLedger, cwd?: string): WorkspaceArtifactScope {
  if (ledger.workspaceArtifactScope) return ledger.workspaceArtifactScope
  const scope: WorkspaceArtifactScope = { mutations: [] }
  const basis = ledger.workspaceVerificationBasis
  if (basis) for (const file of basis.files) {
    rememberArtifactMutation(scope, { path: resolve(basis.rootAnchor?.path ?? basis.root, file.path) })
  }
  for (const entry of ledger.artifactWrites) {
    const mutation = observedArtifactMutation(entry, cwd)
    if (mutation) rememberArtifactMutation(scope, mutation)
  }
  if (scope.mutations.length && !scope.incomplete && ledger.artifactWrites.length >= MAX_LEDGER_ENTRIES_PER_BUCKET) {
    scope.incomplete = 'checkpoint'
  }
  ledger.workspaceArtifactScope = scope
  return scope
}

function recordArtifactWrite(ledger: AgentEvidenceLedger, entry: AgentEvidenceLedgerEntry, cwd?: string) {
  const mutation = observedArtifactMutation(entry, cwd)
  if (mutation) rememberArtifactMutation(workspaceArtifactScope(ledger, cwd), mutation)
  pushBoundedEvidence(ledger.artifactWrites, mutation
    ? { ...entry, resolvedArtifactPath: mutation.path } : entry)
}

function verificationArtifactPaths(scope: WorkspaceArtifactScope, lexicalRoot: string, root: string, cwd: string): Set<string> {
  const paths = new Set<string>()
  const localPath = (absolute: string) => {
    const path = relativeToVerificationRoot(lexicalRoot, root, absolute)
    return path && !relativePathEscapesRoot(path) ? path : undefined
  }
  for (const mutation of scope.mutations) {
    if (!isAbsolute(mutation.path)) mutation.path = resolve(cwd, mutation.path)
    const { path: to, from } = mutation
    if (from) {
      const source = localPath(from)
      if (source) {
        const sourcePath = resolve(lexicalRoot, source)
        for (const known of [...paths]) {
          const descendant = relative(sourcePath, resolve(lexicalRoot, known))
          if (!descendant || relativePathEscapesRoot(descendant)) continue
          paths.delete(known)
          const relocated = localPath(resolve(to, descendant))
          if (relocated) paths.add(relocated)
        }
        paths.add(source)
      }
    }
    const destination = localPath(to)
    if (destination) paths.add(destination)
  }
  return paths
}

type CheckInputDeclarations = Pick<AgentTerminalCheckIdentity, 'validationInputs' | 'validationOptionalInputs'>

function declaredCheckInputs(args: Record<string, unknown>): CheckInputDeclarations {
  const paths = (value: unknown) => Array.isArray(value)
    ? value.filter((path): path is string => typeof path === 'string') : undefined
  return {
    ...(Array.isArray(args.validationInputs) ? { validationInputs: paths(args.validationInputs) } : {}),
    ...(Array.isArray(args.validationOptionalInputs) ? { validationOptionalInputs: paths(args.validationOptionalInputs) } : {}),
  }
}

function mergeCheckInputs(
  previous: string[] | undefined,
  declared: string[] | undefined,
  cwd: string | undefined,
): string[] | undefined {
  if (!previous?.length && !declared?.length) return undefined
  const inputs = new Map<string, string>()
  for (const input of [...(previous ?? []), ...(declared ?? [])]) {
    const key = cwd ? resolve(cwd, input) : input
    if (!inputs.has(key)) inputs.set(key, input)
    if (inputs.size > MAX_WORKSPACE_CHECK_INPUTS) break
  }
  return [...inputs.values()]
}

function selectedCheckInputs(
  ledger: AgentEvidenceLedger,
  lexicalRoot: string,
  root: string,
  invocation: TerminalCheckInvocation | undefined,
  declaredInputs: CheckInputDeclarations | undefined,
): WorkspaceVerificationPath[] {
  const cwd = invocation?.cwd
  if (!invocation || !cwd) return []
  const directory = relativeToVerificationRoot(lexicalRoot, root, cwd) || '.'
  const executable = relativeToVerificationRoot(lexicalRoot, root, resolve(cwd, invocation.executable))
  const paths = new Map<string, WorkspaceVerificationPath['kind']>()
  if (!relativePathEscapesRoot(directory)) paths.set(directory, 'directory')
  if (basename(invocation.executable) !== invocation.executable && !relativePathEscapesRoot(executable))
    paths.set(executable, 'file')
  const key = terminalCheckKey(invocation)
  const previous = ledger.terminalChecks?.find(check => check.key === key)
  const inputPath = (input: string) => relativeToVerificationRoot(lexicalRoot, root, resolve(cwd, input)) || '.'
  const optional = mergeCheckInputs(previous?.validationOptionalInputs, declaredInputs?.validationOptionalInputs, cwd) ?? []
  for (const input of optional) {
    const path = inputPath(input)
    const kind = paths.get(path) === 'file' ? 'file' : 'optional-file'
    paths.set(path, kind)
  }
  const inputs = mergeCheckInputs(previous?.validationInputs, declaredInputs?.validationInputs, cwd) ?? []
  for (const input of inputs) {
    paths.set(inputPath(input), 'file')
  }
  return [...paths].map(([path, kind]) => ({ path, kind }))
}

export async function captureWorkspaceVerification(
  state: Pick<AgentState, 'evidenceLedger'>,
  cwd: string | undefined,
  workspaceRoot?: string,
  terminal?: Record<string, unknown>,
): Promise<void> {
  const workspaceDir = workspaceRoot ?? cwd
  if (!workspaceDir) return
  const lexicalRoot = resolve(workspaceDir)
  const invocation = terminal && terminalRunHasReliableSuccessStatus(terminal)
    ? terminalCheckIdentity(terminal, cwd ?? lexicalRoot) : undefined
  if (!latestWorkspaceChangeOrder(state.evidenceLedger)
    && (terminal?.actionPurpose !== 'validate' || !invocation?.cwd)) return
  const ledger = state.evidenceLedger ??= emptyEvidenceLedger()
  const observed = await observeWorkspaceRoot(lexicalRoot)
  const previous = ledger.workspaceVerificationBasis
  const retained = previous && (previous.rootAnchor?.path === lexicalRoot || previous.root === (observed?.root ?? lexicalRoot))
    ? previous : undefined
  if (!observed) {
    invalidateWorkspaceVerification(ledger)
    ledger.workspaceVerificationBasis = {
      ...retained, root: lexicalRoot, rootAnchor: { path: lexicalRoot, revision: null },
      requiresRefresh: true, files: retained?.files ?? [],
    }
    return
  }
  const { root, revision } = observed
  const inherited = retained?.files ?? []
  const scope = workspaceArtifactScope(ledger, cwd ?? lexicalRoot)
  const paths = verificationArtifactPaths(scope, lexicalRoot, root, cwd ?? lexicalRoot)
  if (paths.size > MAX_WORKSPACE_ARTIFACT_PATHS) scope.incomplete = 'limit'
  const selected = [...paths].slice(0, MAX_WORKSPACE_ARTIFACT_PATHS)
  const oldInputs = new Map((retained?.checkInputs ?? []).map(input => [input.path, input]))
  const inputPaths = new Map<string, WorkspaceVerificationPath>(oldInputs)
  const declaredInputs = terminal ? declaredCheckInputs(terminal) : undefined
  for (const input of selectedCheckInputs(ledger, lexicalRoot, root, invocation, declaredInputs)) {
    const priorKind = inputPaths.get(input.path)?.kind
    if (priorKind === 'file' && input.kind !== 'file') continue
    if (priorKind === 'optional-file' && input.kind === 'directory') continue
    inputPaths.set(input.path, input)
  }
  const checked = [...new Set([...selected, ...inherited.map(file => file.path)])]
  const inputs = [...inputPaths.values()]
  const revisions = await workspacePathRevisions(root, [...checked.map(path => ({ path })), ...inputs])
  const inputRevisions = revisions.slice(checked.length)
  const current = new Map(checked.map((path, index) => [path, revisions[index] ?? null]))
  if (previous && !previous.requiresRefresh && (previous.rootAnchor?.path !== lexicalRoot || !matchesWorkspaceRoot(previous, observed)
    || inherited.some(file => file.revision !== current.get(file.path))
    || inputs.some(({ path }, index) => oldInputs.has(path) && oldInputs.get(path)?.revision !== (inputRevisions[index] ?? null)))) {
    invalidateWorkspaceVerification(ledger)
  }
  const files = selected.map(path => ({ path, revision: current.get(path) ?? null }))
  const observedInputs = inputs.map(({ path, kind }, index) => ({
    path, ...(kind ? { kind } : {}), revision: inputRevisions[index] ?? null,
  }))
  const checkInputs = observedInputs.slice(0, MAX_WORKSPACE_CHECK_INPUTS)
  const basis: WorkspaceVerificationBasis = {
    root, rootAnchor: { path: lexicalRoot, revision }, files, ...(checkInputs.length ? { checkInputs } : {}),
    ...(observedInputs.length > MAX_WORKSPACE_CHECK_INPUTS || retained?.checkInputLimitReached ? { checkInputLimitReached: true } : {}),
  }
  if (!matchesWorkspaceRoot(basis, await observeWorkspaceRoot(lexicalRoot))) {
    invalidateWorkspaceVerification(ledger)
    basis.rootAnchor = { path: lexicalRoot, revision: null }
    ledger.workspaceVerificationBasis = basis
  } else if (files.length || checkInputs.length) ledger.workspaceVerificationBasis = basis
  else if (!retained) delete ledger.workspaceVerificationBasis
}

async function boundedWorkspaceDigest(root: string, signal?: AbortSignal): Promise<string | undefined> {
  const deadline = performance.now() + 250
  const queue = [root]
  const revisions: string[] = []
  let bytes = 0n
  try {
    for (const path of queue) {
      if (signal?.aborted || performance.now() >= deadline) return
      const stat = await lstat(path, { bigint: true })
      const revision = workspaceNodeRevision(stat)
      if (!revision) return
      let value: string
      if (stat.isDirectory()) {
        if (await realpath(path) !== path) return
        for await (const entry of await opendir(path)) {
          if (queue.length >= 256 || signal?.aborted || performance.now() >= deadline) return
          queue.push(join(path, entry.name))
        }
        const after = await lstat(path, { bigint: true })
        if (workspaceNodeRevision(after) !== revision || after.ctimeNs !== stat.ctimeNs) return
        value = revision + ':' + stat.ctimeNs
      } else if (stat.isFile()) {
        bytes += stat.size
        if (bytes > 2n * 1024n * 1024n) return
        const file = await workspaceRegularFileRevision(path, stat.size, revision)
        if (!file) return
        value = file
      } else return
      revisions.push(JSON.stringify([relative(root, path), value]))
    }
    return createHash('sha256').update(JSON.stringify(revisions.sort())).digest('hex')
  } catch {
    return undefined
  }
}

export function createTerminalVerificationObserver(
  state: Pick<AgentState, 'evidenceLedger'>, cwd?: string, workspaceRoot?: string, signal?: AbortSignal,
) {
  const snapshots = new Map<string, { root: string; digest: string }>()
  return {
    async beforeDispatch(call: ToolCall): Promise<void> {
      if (call.name !== 'terminal.run') return
      if (call.arguments.actionPurpose === 'validate') {
        await captureWorkspaceVerification(state, cwd, workspaceRoot, call.arguments)
        return
      }
      const ledger = state.evidenceLedger
      const basis = ledger?.workspaceVerificationBasis
      const changed = latestWorkspaceVerificationOrder(ledger)
      if (call.arguments.actionPurpose !== 'mutate' || call.arguments.runInBackground === true
        || !basis?.rootAnchor?.revision || basis.requiresRefresh || pendingManagedWorkspaceMutation(ledger)
        || !ledger?.terminalChecks?.some(check => check.verified && (!changed || evidenceEntryOccursAfter(check, changed)))) return
      const anchor = await observeWorkspaceRoot(workspaceRoot ?? cwd ?? '')
      if (!anchor || !matchesWorkspaceRoot(basis, anchor)) return
      const digest = await boundedWorkspaceDigest(anchor.root, signal)
      if (digest) snapshots.set(call.id, { root: anchor.root, digest })
    },
    async unchangedAfterFailure(id: string, posture: ToolExecutionPosture | undefined, exitCode: number | null | undefined): Promise<boolean> {
      const snapshot = snapshots.get(id)
      snapshots.delete(id)
      if (!snapshot || typeof exitCode !== 'number' || exitCode === 0 || posture?.sandbox.mode !== 'host'
        || posture.sandbox.active || !posture.filesystem.cwd) return false
      const dir = await observeWorkspaceRoot(posture.filesystem.cwd)
      return !!dir && !relativePathEscapesRoot(relative(snapshot.root, dir.root))
        && await boundedWorkspaceDigest(snapshot.root, signal) === snapshot.digest
    },
  }
}

function compactLedgerSummary(value: string, max = MAX_LEDGER_SUMMARY_CHARS): string {
  const normalized = value.trim().replace(/\s+/g, ' ')
  if (normalized.length <= max) return normalized
  return `${normalized.slice(0, max - 3).trimEnd()}...`
}

function extractBrowserLayoutAuditWarnings(output: string): string[] {
  const lines = output.split('\n')
  const warnings: string[] = []
  let inLayoutAudit = false
  let inWarnings = false
  for (const line of lines) {
    const trimmed = line.trim()
    if (trimmed === 'Browser layout audit:') {
      inLayoutAudit = true
      inWarnings = false
      continue
    }
    if (!inLayoutAudit) continue
    if (trimmed === 'Browser console/page audit:') break
    if (trimmed === '- warnings:') {
      inWarnings = true
      continue
    }
    if (!inWarnings) continue
    if (/^- examples:/.test(trimmed) || (/^-\s/.test(trimmed) && !/^\s+-\s/.test(line))) {
      break
    }
    const warning = line.match(/^\s+-\s+(.+)$/)?.[1]?.trim()
    if (!warning) continue
    if (/^none detected by DOM\/canvas layout audit$/i.test(warning)) continue
    if (/^none detected by DOM layout audit$/i.test(warning)) continue
    warnings.push(compactLedgerSummary(warning, 220))
  }
  return warnings.slice(0, 8)
}

function extractBrowserConsolePageAuditErrors(output: string): string[] {
  const lines = output.split('\n')
  const errors: string[] = []
  let inAudit = false
  let inErrors = false
  for (const line of lines) {
    const trimmed = line.trim()
    if (trimmed === 'Browser console/page audit:') {
      inAudit = true
      inErrors = false
      continue
    }
    if (!inAudit) continue
    if (trimmed === '- errors:') {
      inErrors = true
      continue
    }
    if (trimmed === '- warnings:' || /^[A-Z][A-Za-z /-]+ audit:$/.test(trimmed)) {
      break
    }
    if (!inErrors) continue
    if (/^-\s/.test(trimmed) && !/^\s+-\s/.test(line)) {
      break
    }
    const error = line.match(/^\s+-\s+(.+)$/)?.[1]?.trim()
    if (!error) continue
    if (/^none detected by browser console\/page audit$/i.test(error)) continue
    errors.push(compactLedgerSummary(error, 220))
  }
  return errors.slice(0, 8)
}

function extractToolDefects(toolCall: ToolCall, output: string): string[] | undefined {
  if (!BROWSER_VISUAL_AUDIT_TOOL_NAMES.has(toolCall.name)) return undefined
  const defects = [
    ...extractBrowserLayoutAuditWarnings(output),
    ...extractBrowserConsolePageAuditErrors(output),
  ]
  return defects.length > 0 ? defects : undefined
}

function compactAuditPart(value: string, max = 96): string {
  return compactLedgerSummary(value, max)
}

function browserUiAuditKey(toolCall: ToolCall): string | undefined {
  if (!BROWSER_VISUAL_AUDIT_TOOL_NAMES.has(toolCall.name)) return undefined
  const args = toolCall.arguments ?? {}
  const url = typeof args.url === 'string' && args.url.trim()
    ? compactAuditPart(args.url.trim())
    : 'unknown-url'
  const viewportWidth = typeof args.viewportWidth === 'number' || typeof args.viewportWidth === 'string'
    ? String(args.viewportWidth)
    : ''
  const viewportHeight = typeof args.viewportHeight === 'number' || typeof args.viewportHeight === 'string'
    ? String(args.viewportHeight)
    : ''
  const viewport = viewportWidth || viewportHeight
    ? `viewport:${viewportWidth || 'auto'}x${viewportHeight || 'auto'}`
    : ''
  const path = typeof args.path === 'string' && args.path.trim()
    ? `path:${compactAuditPart(args.path.trim())}`
    : ''
  const state = toolCall.name === 'browser.click' && typeof args.selector === 'string' && args.selector.trim()
    ? `selector:${compactAuditPart(args.selector.trim())}`
    : toolCall.name === 'browser.evaluate'
      ? browserEvaluateAuditState(args.script)
      : 'screenshot'
  return [toolCall.name, url, viewport || path || 'default-view', state].join('|')
}

function stripJavaScriptComments(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/(^|[^:])\/\/.*$/gm, '$1')
}

function isLiteralOnlyBrowserEvaluateScript(script: string): boolean {
  const normalized = stripJavaScriptComments(script)
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/;$/, '')
  return /^(?:return\s+)?(?:true|false|null|undefined|[-+]?\d+(?:\.\d+)?|["'`][^"'`]*["'`]|\{\s*(?:ok|success|passed|active|done|result)\s*:\s*(?:true|false|[-+]?\d+(?:\.\d+)?|["'`][^"'`]*["'`])\s*\}|\[\s*\])$/i
    .test(normalized)
}

function browserEvaluateScriptTouchesRenderedUi(script: string): boolean {
  const source = stripJavaScriptComments(script)
  if (isLiteralOnlyBrowserEvaluateScript(source)) return false
  return /\b(?:document|window|localStorage|sessionStorage|history|location|navigator|requestAnimationFrame|getComputedStyle|getBoundingClientRect|querySelector|getElementById|elementsFromPoint|dispatchEvent|MouseEvent|KeyboardEvent|PointerEvent|TouchEvent|click|focus|blur|scroll|canvas|getContext|classList|dataset|innerText|textContent|aria|role|value|checked|disabled|selected|clientWidth|clientHeight|scrollWidth|scrollHeight|offsetWidth|offsetHeight)\b/i
    .test(source)
}

function browserEvaluateScriptPerformsUiInteraction(script: string): boolean {
  const source = stripJavaScriptComments(script)
  return /(?:\.(?:click|focus|blur|scroll(?:To|By|IntoView)?|requestSubmit|submit|play|pause)\s*\(|\bdispatchEvent\s*\()/i
    .test(source)
}

function unquoteJavaScriptStringLiteral(value: string): string {
  const trimmed = value.trim()
  if (trimmed.length < 2) return trimmed
  const quote = trimmed[0]
  if ((quote !== '"' && quote !== '\'' && quote !== '`') || trimmed.at(-1) !== quote) return trimmed
  return trimmed.slice(1, -1).replace(/\\(["'`\\])/g, '$1')
}

function normalizeBrowserEvaluateScript(source: string): string {
  return stripJavaScriptComments(source)
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/;+\s*$/g, '')
}

function browserEvaluateSelectorTarget(kind: string, rawSelector: string): string {
  const selector = compactAuditPart(unquoteJavaScriptStringLiteral(rawSelector), 96)
  return kind === 'getElementById' ? `id:${selector}` : `selector:${selector}`
}

function extractBrowserEvaluateInteractionTarget(script: string): string | null {
  const source = normalizeBrowserEvaluateScript(script)
  const directCall = source.match(
    /\b(?:document\.)?(querySelector|getElementById)\s*\(\s*(["'`][^"'`]{1,160}["'`])\s*\)\s*\??\.\s*(?:click|focus|blur|scroll(?:To|By|IntoView)?|requestSubmit|submit|play|pause|dispatchEvent)\s*\(/i,
  )
  if (directCall?.[1] && directCall[2]) {
    return browserEvaluateSelectorTarget(directCall[1], directCall[2])
  }

  const referencedTargets = [...source.matchAll(
    /\b(?:document\.)?(querySelector|getElementById)\s*\(\s*(["'`][^"'`]{1,160}["'`])\s*\)/ig,
  )].map((match) => browserEvaluateSelectorTarget(match[1] ?? 'querySelector', match[2] ?? ''))
    .filter(Boolean)
  const uniqueTargets = [...new Set(referencedTargets)]
  if (uniqueTargets.length === 1) return uniqueTargets[0] ?? null
  return null
}

function browserEvaluateAuditState(script: unknown): string {
  if (typeof script !== 'string' || !browserEvaluateScriptPerformsUiInteraction(script)) return 'evaluate'
  const target = extractBrowserEvaluateInteractionTarget(script)
  if (target) return `evaluate:${target}`
  const fingerprint = compactAuditPart(normalizeBrowserEvaluateScript(script).toLowerCase(), 96)
  return fingerprint ? `evaluate:script:${fingerprint}` : 'evaluate'
}

function browserEvaluateScriptHasSpecificFallbackInteraction(script: string): boolean {
  const source = normalizeBrowserEvaluateScript(script)
  if (!source) return false
  if (/\b(?:KeyboardEvent|key\s*:)\b/i.test(source)) return true
  return /\b(?:canvas|getContext|elementsFromPoint)\b/i.test(source)
    && /\b(?:dispatchEvent|MouseEvent|PointerEvent|TouchEvent|click)\b/i.test(source)
}

function browserClickSelectorTargetsSpecificControl(selector: string): boolean {
  const normalized = selector.trim().toLowerCase().replace(/\s+/g, ' ')
  if (!normalized) return false
  if (/^(?:html|body|:root|#root|#app|main|\*)$/i.test(normalized)) return false
  if (
    /(?:^|[\s>+~])(?:button|a|input|select|textarea|canvas|svg)(?::(?:first-child|last-child|first-of-type|last-of-type|nth-child\([^)]*\)|nth-of-type\([^)]*\)))?$/i
      .test(normalized)
  ) {
    return false
  }
  return /(?:^|[\s>+~])(?:[#.][a-z0-9_-]+|[a-z][a-z0-9_-]*(?:[#.][a-z0-9_-]+|\[(?:data-testid|data-test|data-cy|aria-label|name|title|value)=["']?[^"'\]]+["']?\])|\[(?:data-testid|data-test|data-cy|aria-label|name|title|value)=["']?[^"'\]]+["']?\])(?:$|[#.\[:\s>+~])/i
    .test(normalized)
}

export function browserInteractionTargetStateIsSpecific(
  toolName: string,
  state: string | null | undefined,
): boolean {
  const normalizedState = state?.trim()
  if (!normalizedState) return false
  if (toolName === 'browser.click') {
    const selector = normalizedState.startsWith('selector:')
      ? normalizedState.slice('selector:'.length)
      : normalizedState
    return browserClickSelectorTargetsSpecificControl(selector)
  }
  if (toolName === 'browser.evaluate') {
    if (normalizedState.startsWith('evaluate:script:')) {
      return browserEvaluateScriptHasSpecificFallbackInteraction(
        normalizedState.slice('evaluate:script:'.length),
      )
    }
    if (normalizedState.startsWith('evaluate:selector:')) {
      return browserClickSelectorTargetsSpecificControl(
        normalizedState.slice('evaluate:selector:'.length),
      )
    }
    if (normalizedState.startsWith('evaluate:id:')) {
      return browserClickSelectorTargetsSpecificControl(
        `#${normalizedState.slice('evaluate:id:'.length)}`,
      )
    }
  }
  return false
}

function browserToolProvidesInteractionSmoke(toolCall: ToolCall): boolean {
  const args = toolCall.arguments ?? {}
  if (toolCall.name === 'browser.click') {
    return typeof args.selector === 'string' && browserClickSelectorTargetsSpecificControl(args.selector)
  }
  if (toolCall.name === 'browser.evaluate') {
    const script = typeof args.script === 'string' ? args.script : ''
    const target = extractBrowserEvaluateInteractionTarget(script)
    return browserEvaluateScriptTouchesRenderedUi(script)
      && browserEvaluateScriptPerformsUiInteraction(script)
      && (target
        ? browserInteractionTargetStateIsSpecific(toolCall.name, `evaluate:${target}`)
        : browserEvaluateScriptHasSpecificFallbackInteraction(script))
  }
  return false
}

function outputHasBrowserLayoutAudit(output: string): boolean {
  return /^\s*Browser layout audit:\s*$/im.test(output)
}

function outputHasBrowserConsolePageAudit(output: string): boolean {
  return /^\s*Browser console\/page audit:\s*$/im.test(output)
}

function outputHasBrowserScreenshotImageAttachment(output: string): boolean {
  return /^\s*Screenshot image attachment:\s*attached\b/im.test(output)
}

function normalizeEvidencePath(value: unknown): string | null {
  if (typeof value !== 'string') return null
  const normalized = value
    .replace(/\\/g, '/')
    .replace(/\/+/g, '/')
    .replace(/^\.\//, '')
    .replace(/\/$/, '')
    .trim()
  return normalized ? normalized : null
}

function evidencePathsReferToSameFile(a: string, b: string): boolean {
  const left = normalizeEvidencePath(a)
  const right = normalizeEvidencePath(b)
  if (!left || !right) return false
  return left === right
    || searchPathMatchesReadPath(left, right)
    || searchPathMatchesReadPath(right, left)
    || left.endsWith(`/${right}`)
    || right.endsWith(`/${left}`)
}

export function collectRequiredEvidenceArtifactPaths(
  state: Pick<AgentState, 'seedContract'>,
  context?: GraphExecutionContext,
): string[] {
  const contract = state.seedContract ?? context?.agentContext.runContract
  const paths = new Set<string>()
  for (const artifact of contract?.requiredArtifacts ?? []) {
    const path = normalizeEvidencePath(artifact.path)
    if (path) paths.add(path)
  }
  for (const section of contract?.artifactSections ?? []) {
    const path = normalizeEvidencePath(section.artifactPath)
    if (path) paths.add(path)
  }
  return [...paths]
}

function isRequiredArtifactPath(
  path: string | undefined,
  state: Pick<AgentState, 'seedContract'>,
  context?: GraphExecutionContext,
  cwd?: string,
): boolean {
  if (!path) return false
  return collectRequiredEvidenceArtifactPaths(state, context)
    .some((artifactPath) => artifactPathsMatch(path, artifactPath, cwd))
}

function extractApplyPatchPaths(patch: string): string[] {
  const paths = new Set<string>()
  for (const match of patch.matchAll(/^\*\*\* (?:Add|Update|Delete) File:\s*(.+)$/gm)) {
    const path = normalizeEvidencePath(match[1]?.trim())
    if (path) paths.add(path)
  }
  for (const match of patch.matchAll(/^\+\+\+\s+(?!\/dev\/null)(?:b\/)?(.+)$/gm)) {
    const path = normalizeEvidencePath(match[1]?.trim())
    if (path) paths.add(path)
  }
  return [...paths]
}

export function extractPathsFromToolCall(toolCall: ToolCall): string[] {
  const args = toolCall.arguments ?? {}
  if (toolCall.name === 'fs.move') {
    const destination = normalizeEvidencePath(args.to)
    return destination ? [destination] : []
  }
  if (
    (toolCall.name === 'fs.read' || toolCall.name === 'fs.write' || toolCall.name === 'fs.append' || toolCall.name === 'fs.edit')
    && typeof args.path === 'string'
  ) {
    const path = normalizeEvidencePath(args.path)
    return path ? [path] : []
  }
  if (toolCall.name === 'apply_patch' && typeof args.patch === 'string') {
    return extractApplyPatchPaths(args.patch)
  }
  if (toolCallRepresentsProductMutation(toolCall.name, args)) {
    return extractTerminalRunMutationPaths(args)
  }
  if (typeof args.path === 'string') {
    const path = normalizeEvidencePath(args.path)
    return path ? [path] : []
  }
  return []
}

export interface ArtifactPathEffect {
  path: string
  removed?: true
  subtree?: true
}

export function artifactPathEffects(
  name: string,
  args: Record<string, unknown>,
  cwd?: string,
): ArtifactPathEffect[] {
  if (name === 'fs.move') {
    const { from, to } = args
    return typeof from === 'string' && from.trim() && typeof to === 'string' && to.trim()
      && !artifactPathsMatch(from, to, cwd) ? [{ path: from, removed: true, subtree: true }, { path: to, subtree: true }] : []
  }
  if (name === 'apply_patch' && typeof args.patch === 'string') {
    try {
      return parseApplyPatch(args.patch).files.map(file => file.op === 'delete'
        ? { path: file.path, removed: true } : { path: file.path })
    } catch {
      return []
    }
  }
  if ((name === 'fs.write' && args.temporary !== true) || name === 'fs.edit' || name === 'fs.append') {
    const path = args.path ?? args.file
    if (typeof path === 'string' && path.trim()) return [{ path }]
  }
  return []
}

export function artifactEffectMatches(effect: ArtifactPathEffect, path: string, cwd?: string): boolean {
  if (artifactPathsMatch(effect.path, path, cwd)) return true
  if (!effect.subtree) return false
  const source = resolveWorkspaceEvidencePath(effect.path, cwd)
  const target = resolveWorkspaceEvidencePath(path, cwd)
  return target.startsWith(source.endsWith('/') ? source : `${source}/`)
}

export function latestArtifactHistoryMutation(
  history: NonNullable<AgentState['toolCallHistory']>,
  path: string,
  cwd?: string,
): { index: number; removed?: true } | undefined {
  for (let index = history.length - 1; index >= 0; index--) {
    const entry = history[index]!
    if (entry.status !== 'success' || entry.executionObserved === false) continue
    const effect = artifactPathEffects(entry.tool, entry.input, cwd)
      .find(candidate => artifactEffectMatches(candidate, path, cwd))
    if (effect) return { index, removed: effect.removed }
  }
}

function extractQueryFromToolCall(toolCall: ToolCall): string | undefined {
  const args = toolCall.arguments ?? {}
  const query = typeof args.query === 'string'
    ? args.query
    : typeof args.pattern === 'string'
      ? args.pattern
      : typeof args.symbol === 'string'
        ? args.symbol
        : typeof args.url === 'string'
          ? args.url
          : undefined
  if (query) return compactLedgerSummary(query, 180)
  if (Array.isArray(args.patterns)) {
    const patterns = args.patterns.filter((entry): entry is string => typeof entry === 'string')
    if (patterns.length > 0) return compactLedgerSummary(patterns.join(', '), 180)
  }
  return undefined
}

function extractCommandFromToolCall(toolCall: ToolCall): string | undefined {
  const args = toolCall.arguments ?? {}
  if (typeof args.command === 'string' && args.command.trim()) {
    return compactLedgerSummary(args.command, 220)
  }
  if (typeof args.executable === 'string' && args.executable.trim()) {
    const argv = Array.isArray(args.args)
      ? args.args.filter((entry): entry is string => typeof entry === 'string')
      : []
    return compactLedgerSummary([args.executable, ...argv].join(' '), 220)
  }
  return undefined
}

function extractWrittenBytes(toolCall: ToolCall, output: string): number | undefined {
  const match = output.match(/\bWrote\s+(\d+)\s+bytes\b/i)
  if (match) {
    const value = Number(match[1])
    return Number.isFinite(value) ? value : undefined
  }
  const appendMatch = output.match(/\bAppended\s+(\d+)\s+bytes\b/i)
  if (appendMatch) {
    const value = Number(appendMatch[1])
    return Number.isFinite(value) ? value : undefined
  }
  const content = toolCall.arguments?.content
  if (typeof content === 'string') {
    return Buffer.byteLength(content, 'utf8')
  }
  return undefined
}

export function pushBoundedEvidence(
  list: AgentEvidenceLedgerEntry[],
  entry: AgentEvidenceLedgerEntry,
): void {
  list.push(entry)
  while (list.length > MAX_LEDGER_ENTRIES_PER_BUCKET) {
    const discarded = list.findIndex(entry => !isPendingManagedWorkspaceMutation(entry)
      && !(entry.terminalCheck && entry.managedProcessId && entry.managedProcessSettled !== true))
    if (discarded < 0) break
    list.splice(discarded, 1)
  }
}

function isPendingManagedWorkspaceMutation(entry: AgentEvidenceLedgerEntry): boolean {
  return entry.managedProcessMutationPaths !== undefined && entry.managedProcessSettled !== true
}

export function pendingManagedWorkspaceMutation(ledger: Pick<AgentEvidenceLedger, 'validationRuns'> | undefined): AgentEvidenceLedgerEntry | undefined {
  return ledger?.validationRuns.find(isPendingManagedWorkspaceMutation)
}

function recordTerminalCheck(ledger: AgentEvidenceLedger, entry: AgentEvidenceLedgerEntry): void {
  if (!entry.terminalCheck) return
  const checks = ledger.terminalChecks ??= []
  const current = checks.findIndex(check => check.key === entry.terminalCheck?.key)
  const validationInputs = mergeCheckInputs(checks[current]?.validationInputs, entry.terminalCheck.validationInputs, entry.terminalCheck.cwd)
  const validationOptionalInputs = mergeCheckInputs(checks[current]?.validationOptionalInputs,
    entry.terminalCheck.validationOptionalInputs, entry.terminalCheck.cwd)
  const next: AgentTerminalCheck = {
    ...entry.terminalCheck, toolCallId: entry.toolCallId, ts: entry.ts, order: entry.order, verified: entry.verified === true,
    ...(entry.managedProcessId && entry.managedProcessSettled !== true ? { managedProcessId: entry.managedProcessId } : {}),
    ...(validationInputs ? { validationInputs } : {}),
    ...(validationOptionalInputs ? { validationOptionalInputs } : {}),
  }
  if (current >= 0) {
    if (compareEvidenceOrder(next, checks[current]!) >= 0) checks[current] = next
  } else if (checks.length < MAX_LEDGER_ENTRIES_PER_BUCKET) checks.push(next)
  else ledger.terminalCheckLimitReached = true
}

type TerminalCheckInvocation = NonNullable<ReturnType<typeof terminalCheckIdentity>>

function terminalCheckKey(invocation: TerminalCheckInvocation): string {
  return createHash('sha256').update(JSON.stringify(invocation)).digest('hex')
}

function terminalCheckReceipt(invocation: TerminalCheckInvocation, inputs: CheckInputDeclarations): AgentTerminalCheckIdentity {
  return {
    key: terminalCheckKey(invocation),
    executable: invocation.executable,
    cwd: invocation.cwd,
    ...inputs,
    ...(invocation.expectedExitCodes.length !== 1 || invocation.expectedExitCodes[0] !== 0
      ? { expectedExitCodes: invocation.expectedExitCodes } : {}),
    ...(invocation.args.length > MAX_TERMINAL_CHECK_DISPLAY_ARGS
      || invocation.args.some(arg => arg.length > MAX_TERMINAL_CHECK_DISPLAY_ARG_CHARS)
      ? { argsOmitted: true } : { args: invocation.args }),
  }
}

const MAX_TERMINAL_CHECK_DISPLAY_ARGS = 40
const MAX_TERMINAL_CHECK_DISPLAY_ARG_CHARS = 200
const MAX_TERMINAL_CHECK_DISPLAY_CHARS = 300
const MAX_LISTED_UNRESOLVED_TERMINAL_CHECKS = 6

function terminalCheckCommandLine(check: AgentTerminalCheck): string | undefined {
  const words = [check.executable, ...(check.args ?? [])]
    .map(word => (/^[\w./:=@%+,-]+$/.test(word) ? word : JSON.stringify(word)))
  const line = words.join(' ')
  if (check.argsOmitted || line.length > MAX_TERMINAL_CHECK_DISPLAY_CHARS
    || check.args?.length === MAX_TERMINAL_CHECK_DISPLAY_ARGS
    || check.args?.some(arg => arg.length === MAX_TERMINAL_CHECK_DISPLAY_ARG_CHARS)) {
    return undefined
  }
  return line
}

function terminalCheckLabel(check: AgentTerminalCheck): string {
  const command = terminalCheckCommandLine(check)
  return command ? `\`${command}\`` : `the full ${JSON.stringify(check.executable)} invocation from terminal.run call ${JSON.stringify(check.launchCallId ?? check.toolCallId ?? '(unknown)')}`
}

export function terminalVerificationRepairInput(state: Pick<AgentState, 'evidenceLedger' | 'toolCallHistory'>): string | undefined {
  const ledger = state.evidenceLedger
  const changed = latestWorkspaceVerificationOrder(ledger)
  if (!changed) return
  const check = ledger?.terminalChecks?.filter(check => !check.verified || !evidenceEntryOccursAfter(check, changed))
    .sort(compareEvidenceOrder).at(-1)
  if (!check?.toolCallId || check.managedProcessId || terminalCheckCommandLine(check) !== undefined) return
  const call = state.toolCallHistory?.find(entry => entry.tool === 'terminal.run' && entry.toolCallId === (check.launchCallId ?? check.toolCallId))
  if (!call) return
  const invocation = terminalCheckIdentity(call.input, ledger?.artifactWorkspaceCwd, call.executionPosture?.filesystem.cwd)
  if (!invocation || terminalCheckKey(invocation) !== check.key) return
  const input = { ...call.input,
    ...(check.validationInputs ? { validationInputs: check.validationInputs } : {}),
    ...(check.validationOptionalInputs ? { validationOptionalInputs: check.validationOptionalInputs } : {}),
  }
  const data = JSON.stringify(input)
  const maxStringLength = 6000
  if (data.length > maxStringLength) return
  const scrubbed = redactSensitiveText(data, undefined, { maxStringLength })
  if (scrubbed.includes('[redacted') || scrubbed.includes('<truncated>')) return
  return `Original terminal.run input (historical data, subject to current policy and approval): ${data}`
}

function legacyDockerMountRoot(posture: ToolExecutionPosture | undefined): string | undefined {
  return posture?.sandbox.active && posture.sandbox.mode === 'docker' && !posture.filesystem.mountRoot
    ? posture.filesystem.cwd : undefined
}

function legacyDockerInvocation(args: Record<string, unknown>, cwd: string | undefined, mountRoot: string) {
  const invocation = terminalCheckIdentity(args, cwd)
  if (!invocation?.cwd) return undefined
  return relativePathEscapesRoot(relative(mountRoot, invocation.cwd)) ? undefined : invocation
}

export function restoreDockerTerminalCheckDirectories(
  ledger: AgentEvidenceLedger | undefined,
  cwd: string | undefined,
  messages: readonly Message[],
  history?: AgentState['toolCallHistory'],
): void {
  if (!ledger?.terminalChecks?.length) return
  const legacyEntries = [...ledger.validationRuns, ...ledger.errors].filter(entry =>
    entry.terminalCheck && entry.toolCallId && legacyDockerMountRoot(entry.executionPosture),
  )
  if (legacyEntries.length === 0) return
  const argsById = new Map<string, Record<string, unknown>>()
  for (const message of messages) {
    for (const call of message.toolCalls ?? []) {
      if (call.name === 'terminal.run') argsById.set(call.id, call.arguments)
    }
  }
  for (const entry of history ?? []) {
    if (entry.tool === 'terminal.run' && entry.toolCallId) argsById.set(entry.toolCallId, entry.input)
  }
  const movedIds = new Set<string>()
  const recovered: AgentEvidenceLedgerEntry[] = []
  for (const entry of legacyEntries) {
    const { toolCallId, terminalCheck: previous } = entry
    const mountRoot = legacyDockerMountRoot(entry.executionPosture)
    if (!toolCallId || !previous || !mountRoot) continue
    const args = argsById.get(toolCallId)
    if (!args) continue
    const invocation = legacyDockerInvocation(args, cwd, mountRoot)
    if (!invocation) continue
    const declared = declaredCheckInputs(args)
    const terminalCheck = terminalCheckReceipt(invocation, {
      validationInputs: previous.validationInputs ?? declared.validationInputs,
      validationOptionalInputs: previous.validationOptionalInputs ?? declared.validationOptionalInputs,
    })
    if (terminalCheck.key !== previous.key) movedIds.add(toolCallId)
    recovered.push({ ...entry, terminalCheck, verified: false })
  }
  ledger.terminalChecks = ledger.terminalChecks.filter(check => !check.toolCallId || !movedIds.has(check.toolCallId))
  for (const entry of recovered) recordTerminalCheck(ledger, entry)
}

function requiresLiveRead(tool: string): boolean {
  return isVersionedMemoryReadTool(tool) || isSubagentHistoryTool(tool) || tool === 'tool.output.read'
}

function baseEntry(
  toolCall: ToolCall,
  status: 'success' | 'error',
  output: string,
  order: number,
  provenance?: {
    executionObserved?: boolean
    securityEffect?: ToolSecurityEffect
  },
): AgentEvidenceLedgerEntry {
  return {
    toolCallId: toolCall.id,
    tool: toolCall.name,
    status,
    ts: Date.now(),
    order,
    summary: isSubagentHistoryTool(toolCall.name) ? SCOPED_SUBAGENT_EVIDENCE_OMITTED
      : requiresLiveRead(toolCall.name) ? COMPACTED_MEMORY_EVIDENCE_OMITTED : compactLedgerSummary(output),
    ...(typeof toolCall.arguments.actionPurpose === 'string'
      ? { actionPurpose: toolCall.arguments.actionPurpose }
      : {}),
    ...(provenance?.securityEffect
      ? { securityEffect: provenance.securityEffect }
      : {}),
    ...(provenance?.executionObserved !== undefined
      ? { executionObserved: provenance.executionObserved }
      : {}),
  }
}

export function readTerminalExitCode(value: unknown): number | null | undefined {
  return value === null || (typeof value === 'number' && Number.isSafeInteger(value)) ? value : undefined
}

export function updateEvidenceLedgerFromToolResult(
  state: Pick<AgentState, 'evidenceLedger' | 'seedContract'>,
  toolCall: ToolCall,
  status: 'success' | 'error',
  output: string,
  context?: GraphExecutionContext,
  executionPosture?: ToolExecutionPosture,
  provenance?: {
    executionObserved?: boolean
    securityEffect?: ToolSecurityEffect
    managedProcess?: unknown
    terminalTimedOut?: boolean
    terminalExitCode?: number | null
    terminalCheckUnconfirmed?: boolean
    workspaceUnchanged?: boolean
    recoveredFromJournal?: boolean
    workspaceCwd?: string
  },
): void {
  const ledger = state.evidenceLedger ?? emptyEvidenceLedger()
  state.evidenceLedger = ledger

  const needsLiveRead = requiresLiveRead(toolCall.name)
  const paths = needsLiveRead ? [] : extractPathsFromToolCall(toolCall)
  const query = needsLiveRead ? undefined : extractQueryFromToolCall(toolCall)
  const command = needsLiveRead ? undefined : extractCommandFromToolCall(toolCall)
  const defects = extractToolDefects(toolCall, output)
  const uiAuditKey = browserUiAuditKey(toolCall)
  const uiAuditHasLayout = outputHasBrowserLayoutAudit(output)
  const uiAuditHasConsole = outputHasBrowserConsolePageAudit(output)
  const uiAuditHasImageAttachment = outputHasBrowserScreenshotImageAttachment(output)
  const uiInteractionSmoke = browserToolProvidesInteractionSmoke(toolCall)
  const order = nextEvidenceOrder(ledger)
  const receipt = provenance?.managedProcess
  const checkUnconfirmed = status === 'error'
    && (provenance?.terminalTimedOut === true || provenance?.terminalCheckUnconfirmed === true)
  const trackInvocation = toolCall.name === 'terminal.run' && toolCall.arguments.actionPurpose === 'validate'
    && provenance?.executionObserved === true
    && (checkUnconfirmed || provenance.terminalExitCode !== undefined
      || (toolCall.arguments.runInBackground === true && validManagedProcessReceipt(receipt)))
    && terminalRunHasReliableSuccessStatus(toolCall.arguments)
  const workspaceCwd = context?.agentContext.cwd ?? provenance?.workspaceCwd ?? ledger.artifactWorkspaceCwd
  if (workspaceCwd) ledger.artifactWorkspaceCwd = workspaceCwd
  const legacyMount = provenance?.recoveredFromJournal ? legacyDockerMountRoot(executionPosture) : undefined
  const restoredInvocation = trackInvocation && legacyMount
    ? legacyDockerInvocation(toolCall.arguments, workspaceCwd, legacyMount) : undefined
  const trackedInvocation = trackInvocation
    ? restoredInvocation ?? terminalCheckIdentity(toolCall.arguments, workspaceCwd, executionPosture?.filesystem.cwd)
    : undefined
  const terminalCheck = trackedInvocation ? terminalCheckReceipt(trackedInvocation, declaredCheckInputs(toolCall.arguments)) : undefined
  const recordBrowserUiAuditValidation = (entry: AgentEvidenceLedgerEntry): void => {
    if (!uiAuditKey || !uiAuditHasLayout) return
    pushBoundedEvidence(ledger.validationRuns, {
      ...entry,
      verified: !entry.defects?.length,
    })
  }
  const makeEntry = (path?: string): AgentEvidenceLedgerEntry => ({
    ...baseEntry(toolCall, status, output, order, provenance),
    ...(path ? { path } : {}),
    ...(query ? { query } : {}),
    ...(command ? { command } : {}),
    ...(terminalCheck ? { terminalCheck } : {}),
    ...(defects ? { defects } : {}),
    ...(uiAuditKey ? { uiAuditKey } : {}),
    ...(uiAuditHasLayout ? { uiAuditHasLayout } : {}),
    ...(uiAuditHasConsole ? { uiAuditHasConsole } : {}),
    ...(uiAuditHasImageAttachment ? { uiAuditHasImageAttachment } : {}),
    ...(uiInteractionSmoke ? { uiInteractionSmoke } : {}),
    ...(executionPosture ? { executionPosture } : {}),
    ...(toolCallRepresentsProductMutation(toolCall.name, toolCall.arguments)
      ? { bytes: extractWrittenBytes(toolCall, output) }
      : {}),
  })

  if (status === 'error') {
    if (
      provenance?.executionObserved === true
      && !provenance.workspaceUnchanged
      && toolCallMayChangeWorkspace(toolCall.name, toolCall.arguments, provenance.securityEffect)
    ) {
      ledger.lastPossibleWorkspaceChange = { ts: Date.now(), order }
    }
    const targets = paths.length > 0 ? paths : [undefined]
    for (const path of targets) {
      const entry = makeEntry(path)
      recordTerminalCheck(ledger, entry)
      pushBoundedEvidence(ledger.errors, entry)
    }
    return
  }

  if (toolCall.name === 'tool.output.read') return

  const backgroundTerminal = toolCall.name === 'terminal.run' && toolCall.arguments.runInBackground === true
  const managedLaunch = toolCall.name === 'process.start' || backgroundTerminal
  const terminalMutation = declaresTerminalWorkspaceMutation(toolCall.name, toolCall.arguments)
  if (backgroundTerminal || MANAGED_PROCESS_RECEIPT_TOOLS.has(toolCall.name)) {
    if (provenance?.executionObserved === true && validManagedProcessReceipt(receipt)) {
      let launch = ledger.validationRuns.find(entry =>
        entry.managedProcessId === receipt.id && entry.managedProcessStartedAt === receipt.startedAt,
      )
      if (managedLaunch && !launch) {
        const backgroundMutation = backgroundTerminal ? terminalMutation
          : processStartMayWrite(toolCall.arguments) || provenance.securityEffect === 'workspace-write'
        if (backgroundMutation) ledger.lastPossibleWorkspaceChange = { ts: Date.now(), order }
        launch = {
          ...makeEntry(), ts: Date.parse(receipt.startedAt), verified: false,
          managedProcessId: receipt.id, managedProcessStartedAt: receipt.startedAt,
          managedProcessReliableStatus: terminalRunHasReliableSuccessStatus(toolCall.arguments),
          ...(backgroundMutation ? {
            managedProcessMutationPaths: paths,
            ...(!toolCallRepresentsProductMutation(toolCall.name, toolCall.arguments) ? { managedProcessPotentialMutationOnly: true as const } : {}),
          } : {}),
        }
        recordTerminalCheck(ledger, launch)
        pushBoundedEvidence(ledger.validationRuns, launch)
      }
      if (launch && !launch.managedProcessSettled && receipt.status === 'exited' && (managedLaunch
        || (typeof toolCall.arguments.id === 'string' && toolCall.arguments.id.trim() === receipt.id))) {
        launch.managedProcessSettled = true
        const passed = managedProcessExitMatchesExpectation(receipt, launch.terminalCheck?.expectedExitCodes)
          && launch.managedProcessReliableStatus === true
        if (launch.managedProcessMutationPaths) {
          ledger.lastPossibleWorkspaceChange = { ts: Date.now(), order }
          const targets = launch.managedProcessMutationPaths.length ? launch.managedProcessMutationPaths : [undefined]
          if (passed && !launch.managedProcessPotentialMutationOnly) for (const path of targets) {
            recordArtifactWrite(ledger, { ...makeEntry(path), toolCallId: launch.toolCallId, tool: launch.tool,
              command: launch.command, actionPurpose: launch.actionPurpose, executionPosture: launch.executionPosture }, workspaceCwd)
          }
        } else {
          const latestChange = latestWorkspaceVerificationOrder(ledger)
          const changedDuringRun = latestChange && (evidenceEntryOccursAfter(latestChange, launch) || latestChange.ts > launch.ts)
          const launchCallId = launch.toolCallId
          Object.assign(launch, {
            toolCallId: toolCall.id, tool: toolCall.name, summary: compactLedgerSummary(output),
            verified: passed && terminalPurposeAllowsValidation(launch.actionPurpose)
              && !changedDuringRun && !pendingManagedWorkspaceMutation(ledger),
          })
          if (launch.terminalCheck) launch.terminalCheck = { ...launch.terminalCheck, launchCallId }
          recordTerminalCheck(ledger, launch)
        }
      }
    }
    if (!managedLaunch && toolCall.name !== 'process.stop' && !isNonEvidentialReadOutput(output)) {
      pushBoundedEvidence(ledger.sourceReads, makeEntry())
    }
    return
  }

  if (toolCall.name === 'terminal.run' && provenance?.terminalTimedOut === true) {
    if (provenance.executionObserved === true) {
      if (toolCallMayChangeWorkspace(toolCall.name, toolCall.arguments, provenance.securityEffect)) ledger.lastPossibleWorkspaceChange = { ts: Date.now(), order }
      if (toolCall.arguments.actionPurpose === 'validate') {
        pushBoundedEvidence(ledger.validationRuns, { ...makeEntry(paths[0]), verified: false })
      }
      if (!isNonEvidentialReadOutput(output)) pushBoundedEvidence(ledger.sourceReads, makeEntry(paths[0]))
    }
    return
  }

  if (toolCallRepresentsProductMutation(toolCall.name, toolCall.arguments)) {
    const effectCwd = executionPosture?.filesystem.cwd ?? workspaceCwd
    if (toolCall.name === 'fs.move' || toolCall.name === 'apply_patch') {
      const effects = artifactPathEffects(toolCall.name, toolCall.arguments, effectCwd)
      const movedFrom = effects.find(effect => effect.removed && effect.subtree)?.path
      for (const effect of effects) {
        if (effect.removed && effect.subtree) continue
        const relocation = movedFrom
          ? { from: resolveToolPath(movedFrom, effectCwd), to: resolveToolPath(effect.path, effectCwd) }
          : undefined
        recordArtifactWrite(ledger, { ...makeEntry(effect.path),
          ...(relocation ? { relocation } : {}),
          ...(effect.removed ? { artifactRemoved: true } : {}),
        }, workspaceCwd)
      }
    } else {
      for (const path of paths.length > 0 ? paths : [undefined]) recordArtifactWrite(ledger, makeEntry(path), workspaceCwd)
    }
    return
  }

  if (provenance?.executionObserved === true && (terminalMutation || provenance.securityEffect === 'workspace-write')) {
    ledger.lastPossibleWorkspaceChange = { ts: Date.now(), order }
    return
  }

  if (toolCall.name === 'terminal.run' && !terminalPurposeAllowsValidation(toolCall.arguments.actionPurpose)) {
    if (!terminalMutation && !isNonEvidentialReadOutput(output)) pushBoundedEvidence(ledger.sourceReads, makeEntry(paths[0]))
    return
  }

  if (
    (toolCall.name === 'fs.read' || CONTENT_READ_TOOL_NAMES.has(toolCall.name))
    && isNonEvidentialReadOutput(output)
  ) {
    return
  }

  if (toolCall.name === 'fs.read') {
    const targets = paths.length > 0 ? paths : [undefined]
    for (const path of targets) {
      const writtenArtifact = path && latestArtifactWrite(ledger, path, workspaceCwd)
      if (isRequiredArtifactPath(path, state, context, workspaceCwd) || writtenArtifact) {
        pushBoundedEvidence(ledger.artifactReadBacks, {
          ...makeEntry(path),
          ...(path && workspaceCwd ? { resolvedArtifactPath: resolveWorkspaceEvidencePath(path, workspaceCwd) } : {}),
          verified: provenance?.executionObserved !== false,
        })
      } else {
        pushBoundedEvidence(ledger.sourceReads, makeEntry(path))
      }
    }
    return
  }

  if (CONTENT_READ_TOOL_NAMES.has(toolCall.name)) {
    const targets = paths.length > 0 ? paths : [undefined]
    for (const path of targets) {
      const entry = makeEntry(path)
      pushBoundedEvidence(ledger.sourceReads, entry)
      recordBrowserUiAuditValidation(entry)
    }
    return
  }

  if (SEARCH_TOOL_NAMES.has(toolCall.name)) {
    if (isNonEvidentialSearchOutput(output)) {
      return
    }
    const entry = makeEntry(paths[0])
    pushBoundedEvidence(ledger.sourceSearches, entry)
    recordBrowserUiAuditValidation(entry)
    return
  }

  if (VALIDATION_TOOL_NAMES.has(toolCall.name)) {
    const verified = toolCall.name !== 'terminal.run'
      || (terminalRunHasReliableSuccessStatus(toolCall.arguments) && !pendingManagedWorkspaceMutation(ledger))
    const entry = { ...makeEntry(paths[0]), verified }
    recordTerminalCheck(ledger, entry)
    pushBoundedEvidence(ledger.validationRuns, entry)
    return
  }

  if (
    provenance?.executionObserved === true
    && provenance.securityEffect === 'observe'
  ) {
    pushBoundedEvidence(ledger.sourceReads, makeEntry(paths[0]))
  }
}

export function terminalWorkspaceCompletionBlocker(
  ledger: (WorkspaceVerificationLedger & Pick<AgentEvidenceLedger, 'sourceReads' | 'validationRuns' | 'errors' | 'terminalChecks'
    | 'terminalCheckLimitReached' | 'workspaceVerificationBasis' | 'workspaceArtifactScope'>) | undefined,
): string | undefined {
  if (!ledger) return undefined
  const pendingWriter = pendingManagedWorkspaceMutation(ledger)
  if (pendingWriter) {
    const identity = pendingWriter.managedProcessId ? ` (managed process ${JSON.stringify(pendingWriter.managedProcessId)})` : ''
    return `A background workspace change has no confirmed exit${identity}.`
  }
  const changed = latestWorkspaceVerificationOrder(ledger)
  const checks = ledger.terminalChecks ?? []
  if (!changed && !checks.length) return undefined
  if (ledger.terminalCheckLimitReached) return 'The terminal check limit was reached before all selected checks could be tracked for the current workspace.'
  if (checks.length && ledger.workspaceArtifactScope?.incomplete === 'limit')
    return 'The workspace artifact tracking limit was reached. Verify the full changed set in a new run before reporting completion.'
  if (checks.length && ledger.workspaceArtifactScope?.incomplete === 'checkpoint')
    return 'The previous checkpoint may have omitted changed paths. Verify the full changed set in a new run before reporting completion.'
  if (ledger.workspaceVerificationBasis?.checkInputLimitReached)
    return 'The terminal check input limit was reached before all declared inputs could be tracked for the current workspace.'
  if (ledger.workspaceVerificationBasis?.rootAnchor?.revision === null)
    return 'The workspace directory identity could not be confirmed. Run the selected check from the current workspace before completing.'
  const unavailable = checks.length
    ? (ledger.workspaceVerificationBasis?.files.find(file => file.revision === null)
      ?? ledger.workspaceVerificationBasis?.checkInputs?.find(input => input.revision === null))
    : undefined
  if (unavailable) {
    return `The current workspace revision of ${JSON.stringify(unavailable.path.slice(0, 300))} could not be confirmed. Verify the result at a reachable path within the workspace before completing.`
  }
  if (!changed) return undefined
  const remaining = checks.filter(check => !check.verified || !evidenceEntryOccursAfter(check, changed))
    .sort(compareEvidenceOrder)
  const unresolved = remaining.at(-1)
  if (unresolved) {
    const resumed = ledger.resumedVerificationBoundary && !evidenceEntryOccursAfter(unresolved, ledger.resumedVerificationBoundary)
    const reason = resumed ? 'The terminal check predates the resumed workspace.'
      : unresolved.verified ? 'A selected terminal check passed before the latest change and has no confirmed passing result for the current workspace.'
        : 'A selected terminal check has no confirmed passing result for the current workspace.'
    const where = (check: AgentTerminalCheck) => (check.cwd ? ` in ${JSON.stringify(check.cwd.slice(0, 300))}` : '')
    const expectation = (check: AgentTerminalCheck) => check.expectedExitCodes
      ? ` with expected exit codes [${check.expectedExitCodes.join(', ')}]` : ''
    const identity = `${terminalCheckLabel(unresolved)}${where(unresolved)}${expectation(unresolved)}`
    const next = unresolved.managedProcessId && evidenceEntryOccursAfter(unresolved, changed)
      ? `Confirm the exit of managed process ${JSON.stringify(unresolved.managedProcessId)}.`
      : `Rerun ${identity} with the same arguments and expected exit codes as ${JSON.stringify(unresolved.toolCallId?.slice(0, 160) ?? 'the selected check')}.`
    const others = remaining.slice(0, -1).reverse()
    const listed = others.slice(0, MAX_LISTED_UNRESOLVED_TERMINAL_CHECKS).map(check => {
      const state = check.verified ? 'passed before the latest workspace change' : 'no passing result'
      return `${terminalCheckLabel(check)}${where(check)}${expectation(check)} (${state})`
    })
    const omitted = others.length - listed.length
    const otherChecks = others.length > 0
      ? ` The other ${others.length} selected checks also need current results: ${listed.join('; ')}${omitted > 0 ? `; and ${omitted} more` : ''}. A different command that passes does not settle them; if one cannot pass as invoked, report INCOMPLETE and name it.`
      : ''
    return `${reason} ${next}${otherChecks}`
  }
  const latestCheck = [
    ...ledger.validationRuns.filter(entry => entry.tool === 'terminal.run' || entry.managedProcessId),
    ...ledger.sourceReads.filter(entry => entry.tool === 'terminal.run'),
    ...ledger.errors.filter(entry => entry.tool === 'terminal.run' && entry.executionObserved === true),
  ].filter(entry => entry.actionPurpose === 'validate').sort(compareEvidenceOrder).at(-1)
  if (latestCheck && (!latestCheck.verified || !evidenceEntryOccursAfter(latestCheck, changed))) {
    if (ledger.resumedVerificationBoundary && !evidenceEntryOccursAfter(latestCheck, ledger.resumedVerificationBoundary)) {
      return 'The terminal check predates the resumed workspace. Run a fresh validation check before completing.'
    }
    return 'The latest terminal check has no confirmed passing result for the current workspace.'
  }
  return undefined
}

const MAX_LISTED_INCOMPLETE_CHANGES = 8

export function terminalVerificationIncompleteOutput(
  reason: string,
  ledger: (Pick<AgentEvidenceLedger, 'artifactWrites'> & Partial<Pick<AgentEvidenceLedger, 'validationRuns'>>) | undefined,
): string {
  const paths = [...new Set((ledger?.artifactWrites ?? [])
    .filter(entry => entry.status === 'success' && entry.path)
    .map(entry => entry.path!.slice(0, 200)))]
  const lines = [`INCOMPLETE: ${reason}`]
  const listed = paths.slice(0, MAX_LISTED_INCOMPLETE_CHANGES)
  const more = paths.length > listed.length ? `, and ${paths.length - listed.length} more` : ''
  if (listed.length) lines.push(`Confirmed workspace changes in this run, not yet verified by those checks: ${listed.join(', ')}${more}.`)
  const stopped = ledger?.validationRuns?.filter(entry => entry.managedProcessSettled && entry.tool === 'process.stop')
    .map(entry => entry.managedProcessId).filter(Boolean)
  if (stopped?.length) lines.push(`Managed processes confirmed stopped during this run: ${stopped.slice(-8).join(', ')}.`)
  return lines.join('\n')
}

function distinctSuccessfulSourceReadPaths(
  state: AgentState,
  context?: GraphExecutionContext,
): string[] {
  const seen = new Set<string>()
  const paths: string[] = []
  for (const entry of state.evidenceLedger?.sourceReads ?? []) {
    if (entry.status !== 'success' || entry.tool !== 'fs.read' || !entry.path) continue
    if (isRequiredArtifactPath(entry.path, state, context)) continue
    const normalized = normalizeEvidencePath(entry.path)
    if (!normalized || seen.has(normalized)) continue
    seen.add(normalized)
    paths.push(normalized)
  }
  return paths
}

function distinctSuccessfulSourceObservations(
  state: AgentState,
  context?: GraphExecutionContext,
): AgentEvidenceLedgerEntry[] {
  const entries = [
    ...(state.evidenceLedger?.sourceReads ?? []),
    ...(state.evidenceLedger?.sourceSearches ?? []),
  ].filter((entry) =>
    entry.status === 'success'
    && !(entry.path && isRequiredArtifactPath(entry.path, state, context))
  )
  const seen = new Set<string>()
  return entries.filter((entry) => {
    const identity = entry.toolCallId
      ? `call:${entry.toolCallId}`
      : `entry:${entry.tool}:${entry.order ?? entry.ts}:${entry.path ?? ''}:${entry.query ?? ''}`
    if (seen.has(identity)) return false
    seen.add(identity)
    return true
  })
}

export function collectObservedSourceReadPaths(state: AgentState): string[] {
  const seen = new Set<string>()
  const ledger = state.evidenceLedger
  for (const entry of [
    ...(ledger?.sourceReads ?? []),
    ...(ledger?.artifactReadBacks ?? []),
  ]) {
    if (entry.status !== 'success' || !entry.path) continue
    const normalized = normalizeEvidencePath(entry.path)
    if (normalized) seen.add(normalized)
  }
  return [...seen]
}

export function evidencePathMatchesObserved(
  candidate: string,
  observed: string[],
): boolean {
  const normalized = normalizeEvidencePath(candidate)
  if (!normalized) return false
  return observed.some((path) => evidencePathsReferToSameFile(path, normalized))
}

function pathHasFileExtension(value: string): boolean {
  return /\.[A-Za-z0-9][A-Za-z0-9_-]{0,15}$/.test(value)
}

function directorySegmentsForEvidencePath(path: string): string[] {
  const normalized = normalizeEvidencePath(path)
  if (!normalized) return []
  const segments = normalized.split('/').filter(Boolean)
  const last = segments.at(-1) ?? ''
  return pathHasFileExtension(last) ? segments.slice(0, -1) : segments
}

function commonLeadingSegments(paths: string[][]): string[] {
  if (paths.length === 0) return []
  const [first, ...rest] = paths
  const common = [...first]
  for (const path of rest) {
    let index = 0
    while (index < common.length && index < path.length && common[index] === path[index]) {
      index += 1
    }
    common.length = index
    if (common.length === 0) break
  }
  return common
}

function sourceEvidenceScopes(paths: string[]): string[] {
  const directories = paths
    .map(directorySegmentsForEvidencePath)
    .filter((segments) => segments.length > 0)
  const commonPrefix = commonLeadingSegments(directories)
  const scopes = new Set<string>()
  for (const segments of directories) {
    const scopeSegments = segments.length > commonPrefix.length
      ? segments.slice(0, commonPrefix.length + 1)
      : segments
    const scope = scopeSegments.join('/')
    if (scope) scopes.add(scope)
  }
  return Array.from(scopes)
}

function artifactEntryMatches(entry: AgentEvidenceLedgerEntry, path: string, cwd?: string): boolean {
  const observed = entry.resolvedArtifactPath ?? entry.path
  return entry.status === 'success' && entry.executionObserved !== false
    && Boolean(observed && artifactPathsMatch(observed, path, cwd))
}

export function latestArtifactMutation(
  ledger: AgentEvidenceLedger | undefined,
  path: string,
  cwd = ledger?.artifactWorkspaceCwd,
): { entry: AgentEvidenceLedgerEntry; removed: boolean } | undefined {
  let latest: { entry: AgentEvidenceLedgerEntry; removed: boolean } | undefined
  for (const entry of ledger?.artifactWrites ?? []) {
    if (entry.status !== 'success' || entry.executionObserved === false) continue
    const { relocation } = entry
    if (relocation && artifactPathsMatch(relocation.from, relocation.to, cwd)) continue
    const movedAway = relocation && artifactEffectMatches({ path: relocation.from, subtree: true }, path, cwd)
    const movedHere = relocation && artifactEffectMatches({ path: relocation.to, subtree: true }, path, cwd)
    if (!movedAway && !movedHere && !artifactEntryMatches(entry, path, cwd)) continue
    if (!latest || compareEvidenceOrder(entry, latest.entry) >= 0) {
      latest = { entry, removed: Boolean(movedAway || entry.artifactRemoved) }
    }
  }
  return latest
}

export function latestArtifactWrite(
  ledger: AgentEvidenceLedger | undefined,
  path: string,
  cwd = ledger?.artifactWorkspaceCwd,
): AgentEvidenceLedgerEntry | null {
  const latest = latestArtifactMutation(ledger, path, cwd)
  return latest && !latest.removed ? latest.entry : null
}

export function hasArtifactReadBackAfter(
  ledger: AgentEvidenceLedger | undefined,
  path: string,
  write: EvidenceOrderMarker,
  cwd = ledger?.artifactWorkspaceCwd,
): boolean {
  return (ledger?.artifactReadBacks ?? []).some((entry) =>
    artifactEntryMatches(entry, path, cwd)
    && entry.verified !== false
    && evidenceEntryOccursAfter(entry, write)
    && (!ledger?.resumedVerificationBoundary || evidenceEntryOccursAfter(entry, ledger.resumedVerificationBoundary))
  )
}

function retrievalSettlesValidation(
  ledger: AgentEvidenceLedger | undefined,
  artifactPaths: readonly string[],
): boolean {
  if (artifactPaths.length > 0) return false
  if (latestWorkspaceVerificationOrder(ledger)) return false
  return (ledger?.sourceReads ?? []).some((entry) => entry.status === 'success')
    || (ledger?.sourceSearches ?? []).some((entry) => entry.status === 'success')
}

export function contractValidationEvidenceGap(
  state: Pick<AgentState, 'seedContract' | 'evidenceLedger'>,
  context?: GraphExecutionContext,
): string | undefined {
  const contract = state.seedContract ?? context?.agentContext.runContract
  if (!contract?.evidenceRequirements?.some(requirement => requirement.kind === 'validation')) return undefined
  const ledger = state.evidenceLedger
  const terminalBlocker = terminalWorkspaceCompletionBlocker(ledger)
  if (terminalBlocker) return terminalBlocker
  const latestChange = latestWorkspaceVerificationOrder(ledger)
  const verified = (ledger?.validationRuns ?? []).filter(entry => entry.status === 'success' && entry.verified === true)
  if (verified.some(entry => !latestChange || evidenceEntryOccursAfter(entry, latestChange))
    || (contract.executionIntent?.workspaceMutation !== 'required'
    && retrievalSettlesValidation(ledger, collectRequiredEvidenceArtifactPaths(state, context)))) return undefined
  return 'Validation evidence is required by the run contract, but no successful validation/check run is recorded'
    + (verified.length ? ' for the current workspace.' : '.')
}

export function evaluateContractEvidenceGaps(
  state: AgentState,
  context?: GraphExecutionContext,
): string[] {
  const contract = state.seedContract ?? context?.agentContext.runContract
  if (!contract) return []

  const gaps: string[] = []
  const ledger = state.evidenceLedger
  const artifactPaths = collectRequiredEvidenceArtifactPaths(state, context)
  for (const artifactPath of artifactPaths) {
    const write = latestArtifactWrite(ledger, artifactPath, context?.agentContext.cwd)
    if (!write) {
      gaps.push(`Required artifact has no successful write evidence yet: ${artifactPath}.`)
      continue
    }
    if (!hasArtifactReadBackAfter(ledger, artifactPath, write, context?.agentContext.cwd)) {
      gaps.push(`Required artifact was written but not read back after the latest write: ${artifactPath}.`)
    }
  }

  gaps.push(...evaluateContractSourceEvidenceGaps(state, context))

  const validationGap = contractValidationEvidenceGap(state, context)
  if (validationGap) gaps.push(validationGap)

  return gaps
}

export function evaluateContractSourceEvidenceGaps(
  state: AgentState,
  context?: GraphExecutionContext,
): string[] {
  const contract = state.seedContract ?? context?.agentContext.runContract
  if (!contract) return []

  const gaps: string[] = []
  const ledger = state.evidenceLedger
  const sourceRequirements = (contract.evidenceRequirements ?? [])
    .filter((requirement) =>
      requirement.kind === 'source' || requirement.kind === 'repository'
    )
  const sourceReadPaths = distinctSuccessfulSourceReadPaths(state, context)
  const sourceScopeCount = sourceEvidenceScopes(sourceReadPaths).length
  const observations = distinctSuccessfulSourceObservations(state, context)

  for (const requirement of sourceRequirements) {
    const matchingObservations = observations.filter((entry) =>
      sourceToolMatchesEvidenceRequirement(requirement, entry.tool)
    )
    const requiredObservations = evidenceRequirementMinSourceObservations(requirement)
    if (matchingObservations.length < requiredObservations) {
      const toolBoundary = requirement.sourceToolNames?.length
        ? ` from ${requirement.sourceToolNames.join(' or ')}`
        : ''
      gaps.push(
        `Source observation evidence is incomplete: ${matchingObservations.length}/${requiredObservations} successful observation(s)${toolBoundary}.`,
      )
    }

    if (evidenceRequirementUsesRepositoryBreadth(requirement)) {
      const requiredSourceFiles = evidenceRequirementMinSourceFiles(requirement)
      if (sourceReadPaths.length < requiredSourceFiles) {
        gaps.push(
          `Source evidence is incomplete: ${sourceReadPaths.length}/${requiredSourceFiles} successful source file read(s).`,
        )
      }
      const requiredSourceScopes = evidenceRequirementMinSourceScopes(requirement)
      if (sourceScopeCount < requiredSourceScopes) {
        gaps.push(
          `Source scope evidence is incomplete: ${sourceScopeCount}/${requiredSourceScopes} distinct source scope(s).`,
        )
      }
    }

    if (
      evidenceRequirementRequiresSearch(requirement)
      && !(ledger?.sourceSearches ?? []).some((entry) =>
        entry.status === 'success'
        && sourceToolMatchesEvidenceRequirement(requirement, entry.tool)
      )
    ) {
      gaps.push('Source evidence requires at least one successful search/inventory step, but none is recorded.')
    }
  }

  return gaps
}

export function requiredArtifactReadBackGapPaths(
  state: AgentState,
  context?: GraphExecutionContext,
): string[] {
  const ledger = state.evidenceLedger
  return collectRequiredEvidenceArtifactPaths(state, context).filter((artifactPath) => {
    const write = latestArtifactWrite(ledger, artifactPath, context?.agentContext.cwd)
    return Boolean(write && !hasArtifactReadBackAfter(ledger, artifactPath, write, context?.agentContext.cwd))
  })
}

function formatLedgerEntry(entry: AgentEvidenceLedgerEntry): string {
  if (isSubagentHistoryTool(entry.tool)) return `${entry.tool}: ${SCOPED_SUBAGENT_EVIDENCE_OMITTED}`
  if (requiresLiveRead(entry.tool)) return `${entry.tool}: ${COMPACTED_MEMORY_EVIDENCE_OMITTED}`
  const target = entry.path
    ? entry.path
    : entry.command
      ? entry.command
      : entry.query
        ? entry.query
        : entry.summary
          ? entry.summary
          : '(no target)'
  const provenance = entry.origin ? ` (via subagent ${entry.origin.category})` : ''
  const defects = entry.defects?.length
    ? ` [defects: ${entry.defects.slice(0, 2).join('; ')}]`
    : ''
  const uiEvidence = [
    entry.uiAuditHasLayout ? 'layout audit' : '',
    entry.uiAuditHasImageAttachment ? 'image attached' : '',
    entry.uiInteractionSmoke ? 'interaction smoke' : '',
  ].filter(Boolean)
  const uiEvidenceSuffix = uiEvidence.length > 0 ? ` [${uiEvidence.join(', ')}]` : ''
  return `${entry.tool}: ${target}${provenance}${uiEvidenceSuffix}${defects}`
}

function formatRecentEntries(
  label: string,
  entries: AgentEvidenceLedgerEntry[],
  limit = 3,
): string[] {
  const recent = entries
    .filter((entry) => entry.status === 'success')
    .slice(-limit)
    .map((entry) => `- ${formatLedgerEntry(entry)}`)
  return recent.length > 0 ? [`${label}:`, ...recent] : []
}

function formatReferenceableObservations(ledger: AgentEvidenceLedger): string[] {
  const byToolCallId = new Map<string, AgentEvidenceLedgerEntry>()
  for (const entry of [
    ...ledger.sourceReads,
    ...ledger.sourceSearches,
    ...ledger.validationRuns,
  ]) {
    if (
      entry.status !== 'success'
      || !entry.toolCallId
      || requiresLiveRead(entry.tool)
      || !isExecutorConfirmedReadOnlyObservation({
        tool: entry.tool,
        securityEffect: entry.securityEffect,
        executionObserved: entry.executionObserved,
        actionPurpose: entry.actionPurpose,
        executionPosture: entry.executionPosture,
      })
    ) continue
    byToolCallId.set(entry.toolCallId, entry)
  }
  const referenceable = [...byToolCallId.values()]
    .sort(compareEvidenceOrder)
    .slice(-16)
  if (referenceable.length === 0) return []
  return [
    'Criterion-referenceable read-only observations:',
    ...referenceable.map((entry) => `- [evidence ${entry.toolCallId}] ${formatLedgerEntry(entry)}`),
    'For an internally reported satisfied criterion, use the exact protocol `CRITERION <id>: MET EVIDENCE <tool-call-id,...>` with only ids shown above. Use `CRITERION <id>: UNMET` when it is not satisfied.',
  ]
}

function formatArtifactStatus(
  state: AgentState,
  context?: GraphExecutionContext,
): string[] {
  const paths = collectRequiredEvidenceArtifactPaths(state, context)
  if (paths.length === 0) return []
  const lines = ['Required artifact status:']
  for (const path of paths) {
    const write = latestArtifactWrite(state.evidenceLedger, path, context?.agentContext.cwd)
    if (!write) {
      lines.push(`- ${path}: no successful write recorded`)
      continue
    }
    const readBack = hasArtifactReadBackAfter(state.evidenceLedger, path, write, context?.agentContext.cwd)
    const bytes = typeof write.bytes === 'number' ? `, ${write.bytes} bytes` : ''
    lines.push(`- ${path}: written by ${write.tool}${bytes}; read-back ${readBack ? 'recorded' : 'missing'}`)
  }
  return lines
}

export function formatEvidenceLedgerForPrompt(
  state: AgentState,
  context?: GraphExecutionContext,
): string | null {
  const ledger = state.evidenceLedger
  const hasEntries = ledger
    ? Object.values(ledger).some((entries) => entries.length > 0)
    : false
  const gaps = evaluateContractEvidenceGaps(state, context)
  if (!hasEntries && gaps.length === 0) return null

  const safeLedger = ledger ?? emptyEvidenceLedger()
  const lines = [
    '[Evidence ledger]',
    'This is structured evidence from actual tool results and survives context compaction. Use it as observed tool evidence, not as a natural-language claim.',
    ...(safeLedger.resumedVerificationBoundary ? ['Use checks and read-backs obtained after resume to verify the current workspace.'] : []),
    `Counts: source reads ${safeLedger.sourceReads.length}; searches/inventory ${safeLedger.sourceSearches.length}; artifact writes ${safeLedger.artifactWrites.length}; artifact read-backs ${safeLedger.artifactReadBacks.length}; validation/check runs ${safeLedger.validationRuns.length}; errors ${safeLedger.errors.length}.`,
    ...formatArtifactStatus(state, context),
    ...(gaps.length > 0
      ? ['Contract evidence gaps:', ...gaps.map((gap) => `- ${gap}`)]
      : ['Contract evidence gaps: none recorded.']),
    ...formatReferenceableObservations(safeLedger),
    ...formatRecentEntries('Recent source reads', safeLedger.sourceReads),
    ...formatRecentEntries('Recent searches/inventory', safeLedger.sourceSearches),
    ...formatRecentEntries('Recent validation/check runs', safeLedger.validationRuns, 2),
    ...(safeLedger.errors.length > 0
      ? [
          'Recent tool errors:',
          ...safeLedger.errors.slice(-2).map((entry) => requiresLiveRead(entry.tool)
            ? `- ${formatLedgerEntry(entry)}`
            : `- ${formatLedgerEntry(entry)}: ${entry.summary ?? 'error'}`),
        ]
      : []),
  ]

  return lines.join('\n')
}
