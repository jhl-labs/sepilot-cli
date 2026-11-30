import { prepareKubernetesTargetGuard, verifyKubernetesTarget } from './kubernetes-target.js'
import { spawn } from 'node:child_process'
import { open, stat } from 'node:fs/promises'
import { basename, delimiter, isAbsolute, resolve } from 'node:path'
import { AutonomyLevel, type ToolExecutionPosture } from '@sepilotd/core'
import {
  getAbortError,
  isAbortError,
  throwIfAborted,
} from '../abort.js'
import { BoundedTerminalOutput, formatTerminalOutput } from './output-limit.js'
import {
  rejectUnsupportedToolInputFields,
  type ToolDefinitionRuntime,
  type ToolResult,
  type ToolResumeSafety,
} from './registry.js'

const SAFE_SHELL_WRAPPERS = new Set([
  'bash',
  'dash',
  'sh',
  'zsh',
])

const DISALLOWED_SIMPLE_SHELL_META = /[|;<>\n`$(){}]/
const SHELL_CONTROL_CHARS = new Set(['|', ';', '<', '>', '\n', '`'])

const SAFE_TERMINAL_COMMANDS = new Set([
  'awk',
  'basename',
  'cat',
  'cut',
  'date',
  'df',
  'dirname',
  'du',
  'echo',
  'file',
  'find',
  'grep',
  'head',
  'id',
  'ls',
  'printf',
  'ps',
  'pwd',
  'readlink',
  'realpath',
  'rg',
  'sed',
  'sleep',
  'sort',
  'stat',
  'tail',
  'tr',
  'uname',
  'uniq',
  'wc',
  'which',
  'whoami',
])

const CACHEABLE_TERMINAL_OBSERVATION_COMMANDS = new Set([
  'cat',
  'cut',
  'file',
  'find',
  'git',
  'grep',
  'head',
  'ls',
  'pwd',
  'readlink',
  'realpath',
  'rg',
  'sed',
  'sort',
  'tail',
  'tr',
  'uniq',
  'wc',
])

function cacheableTerminalObservationInvocation(
  executable: string,
  args: readonly string[],
): boolean {
  const command = normalizeExecutableName(executable)
  if (CACHEABLE_TERMINAL_OBSERVATION_COMMANDS.has(command)) return true
  if (command === 'go') {
    return args[0] === 'version' || args[0] === 'env'
  }
  if (!SAFE_SHELL_WRAPPERS.has(command)) return false
  const scriptFlagIndex = args.findIndex((arg) => arg === '-c' || arg === '-lc')
  const script = scriptFlagIndex >= 0 ? args[scriptFlagIndex + 1] : undefined
  if (!script || /[`$(){}<>]/u.test(script)) return false
  const invocations = script
    .split(/(?:&&|\|\||[|;\n])/u)
    .map((segment) => segment.trim())
    .filter(Boolean)
    .map((segment) => segment.split(/\s+/u))
  return invocations.length > 0 && invocations.every(([rawCommand = '', ...commandArgs]) => {
    const nested = normalizeExecutableName(rawCommand)
    return nested === 'cd'
      || nested === 'echo'
      || nested === 'printf'
      || cacheableTerminalObservationInvocation(nested, commandArgs)
  })
}

function terminalObservationIdentity(
  input: Record<string, unknown>,
  contextCwd: string | undefined,
): string | null {
  if (input.actionPurpose === 'validate' || input.validationInputs !== undefined || input.validationOptionalInputs !== undefined
    || input.expectedClusterUid !== undefined
    || requestsManagedLoopback(input) || requestsExternalNetwork(input)) return null
  const normalized = normalizeTerminalCommandShape(input)
  const executable = typeof normalized.executable === 'string'
    ? normalized.executable.trim()
    : ''
  if (!executable) return null
  const args = normalizeTerminalArgs(normalized.args, executable)
  if (!cacheableTerminalObservationInvocation(executable, args)) return null
  const expectedExitContract = resolveTerminalExpectedExitCodes(normalized)
  if (expectedExitContract.error) return null
  const requestedCwd = typeof normalized.cwd === 'string' && normalized.cwd.trim()
    ? normalized.cwd.trim()
    : contextCwd ?? ''
  const cwd = requestedCwd
    ? resolve(contextCwd ?? process.cwd(), requestedCwd)
    : ''
  const timeoutOutcome = typeof normalized.timeoutOutcome === 'string'
    ? normalized.timeoutOutcome
    : null
  const timedObservation = timeoutOutcome && timeoutOutcome !== 'error'
    ? {
        timeoutMs: normalized.timeoutMs ?? normalized.timeout_ms ?? normalized['timeout-ms'] ?? null,
        timeoutOutcome,
      }
    : {}
  return JSON.stringify({
    executable: normalizeExecutableName(executable),
    args,
    cwd,
    expectedExitCodes: expectedExitContract.codes,
    ...timedObservation,
    network: 'none',
  })
}

const TERMINAL_PLACEHOLDER_PATTERNS: Array<{ pattern: RegExp; reason: string }> = [
  {
    pattern: /\bkubectl\s+create\s+secret\b[\s\S]*\.{3}/i,
    reason: 'kubectl secret command contains an unresolved ellipsis placeholder',
  },
  {
    pattern: /\b--from-(?:literal|file|env-file)=(?:[^\s"'`;=]+=\s*)?\.{3}(?=$|[\s"'`;])/i,
    reason: 'secret input flag contains an unresolved ellipsis placeholder',
  },
  {
    pattern: /\b--from-literal=[^\s"'`;=]+=\s*\.{3}(?=$|[\s"'`;])/i,
    reason: 'secret literal value is an unresolved ellipsis placeholder',
  },
  {
    pattern: /\b(?:password|passwd|secret|token|api[_-]?key|credential|value)\s*=\s*(?:\.{3}|<[^>]+>|YOUR_[A-Z0-9_]*|REPLACE_ME|CHANGEME)(?=$|[\s"'`;])/i,
    reason: 'sensitive value contains a placeholder token',
  },
  {
    pattern: /\b(?:YOUR_[A-Z0-9_]*|REPLACE_ME|CHANGEME|INSERT_[A-Z0-9_]*|TODO_SECRET|TODO_VALUE)\b/i,
    reason: 'command contains a placeholder token',
  },
  {
    pattern: /(?:^|[\s"'=])<(?:your|secret|token|password|api[_-]?key|credential|value)[^>]*>(?=$|[\s"';])/i,
    reason: 'command contains an angle-bracket placeholder token',
  },
]

const GIT_GLOBAL_FLAGS_WITH_VALUE = new Set([
  '-C',
  '-c',
  '--config-env',
  '--exec-path',
  '--git-dir',
  '--namespace',
  '--super-prefix',
  '--work-tree',
])

const SAFE_GIT_SUBCOMMANDS = new Set([
  'diff',
  'grep',
  'log',
  'ls-files',
  'rev-parse',
  'show',
  'status',
])

const KUBECTL_GLOBAL_FLAGS_WITH_VALUE = new Set([
  '--cache-dir',
  '--certificate-authority',
  '--client-certificate',
  '--client-key',
  '--cluster',
  '--context',
  '--kubeconfig',
  '--namespace',
  '--request-timeout',
  '--server',
  '--tls-server-name',
  '--token',
  '--user',
  '-n',
])

const KUBECTL_OUTPUT_FLAGS_WITH_VALUE = new Set([
  '--chunk-size',
  '--field-selector',
  '--label-columns',
  '--output',
  '--selector',
  '--sort-by',
  '--template',
  '-l',
  '-o',
])

const KUBECTL_SENSITIVE_OR_AMBIGUOUS_FLAGS = new Set([
  '--as',
  '--as-group',
  '--certificate-authority',
  '--client-certificate',
  '--client-key',
  '--filename',
  '--insecure-skip-tls-verify',
  '--kubeconfig',
  '--kustomize',
  '--password',
  '--profile',
  '--profile-output',
  '--raw',
  '--server',
  '--tls-server-name',
  '--token',
  '--username',
  '-f',
  '-k',
])

const KUBECTL_READ_ONLY_SUBCOMMANDS = new Set([
  'api-resources',
  'api-versions',
  'describe',
  'events',
  'explain',
  'get',
  'logs',
  'top',
  'version',
  'wait',
])

const TRUSTED_KUBECTL_ABSOLUTE_PATHS = new Set([
  '/usr/bin/kubectl',
  '/usr/local/bin/kubectl',
  '/snap/bin/kubectl',
])

const TRUSTED_TEA_ABSOLUTE_PATHS = new Set([
  '/usr/bin/tea',
  '/usr/local/bin/tea',
  '/snap/bin/tea',
])

const TEA_ACTIONS_RUN_STATUSES = new Set([
  'success',
  'failure',
  'pending',
  'queued',
  'in_progress',
  'skipped',
  'canceled',
])

const TEA_ACTIONS_RUN_LIST_OPTION_NAMES = new Map<string, string>([
  ['--page', 'page'],
  ['-p', 'page'],
  ['--limit', 'limit'],
  ['--lm', 'limit'],
  ['--status', 'status'],
  ['--branch', 'branch'],
  ['--event', 'event'],
  ['--actor', 'actor'],
  ['--since', 'since'],
  ['--until', 'until'],
  ['--remote', 'remote'],
  ['-R', 'remote'],
  ['--output', 'output'],
  ['-o', 'output'],
])

const TEA_ACTIONS_RUN_VIEW_OPTION_NAMES = new Map<string, string>([
  ['--remote', 'remote'],
  ['-R', 'remote'],
  ['--output', 'output'],
  ['-o', 'output'],
])

export type ReadOnlyNetworkTerminalCapability =
  | 'kubectl-readonly'
  | 'gitea-actions-readonly'

function flagName(arg: string): string {
  return arg.split('=', 1)[0]!.toLowerCase()
}

function kubectlSubcommandIndex(args: string[]): number {
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index]!
    if (arg === '--') return -1
    if (!arg.startsWith('-')) return index
    const name = flagName(arg)
    if (!arg.includes('=') && KUBECTL_GLOBAL_FLAGS_WITH_VALUE.has(name)) index += 1
  }
  return -1
}

function kubectlPositionals(args: string[], start: number): string[] {
  const values: string[] = []
  for (let index = start; index < args.length; index += 1) {
    const arg = args[index]!
    if (arg === '--') return []
    if (arg.startsWith('-')) {
      const name = flagName(arg)
      if (
        !arg.includes('=')
        && (KUBECTL_GLOBAL_FLAGS_WITH_VALUE.has(name) || KUBECTL_OUTPUT_FLAGS_WITH_VALUE.has(name))
      ) index += 1
      continue
    }
    values.push(arg.toLowerCase())
  }
  return values
}

function referencesKubernetesSecret(values: string[]): boolean {
  return values.some((value) => value.split(',').some((part) => {
    const resource = part.split('/', 1)[0]!
    return resource === 'secret'
      || resource === 'secrets'
      || resource.startsWith('secret.')
      || resource.startsWith('secrets.')
  }))
}

function kubectlOutputFormats(args: string[]): string[] {
  const formats: string[] = []
  for (let index = 0; index < args.length; index += 1) {
    const normalized = args[index]!.toLowerCase()
    if (normalized === '-o' || normalized === '--output') {
      formats.push((args[index + 1] ?? '').trim().toLowerCase())
      index += 1
      continue
    }
    if (normalized.startsWith('-o=')) {
      formats.push(normalized.slice(3).trim())
      continue
    }
    if (normalized.startsWith('--output=')) {
      formats.push(normalized.slice('--output='.length).trim())
      continue
    }
    if (/^-o[^-]/u.test(normalized)) formats.push(normalized.slice(2).trim())
  }
  return formats
}

function isSecretNameOnlyKubectlGet(args: string[]): boolean {
  if (args.some((arg) => flagName(arg) === '--template')) return false
  const formats = kubectlOutputFormats(args)
  return formats.length === 1 && formats[0] === 'name'
}

function isReadOnlyKubectlCommand(args: string[]): boolean {
  if (args.some((arg) => KUBECTL_SENSITIVE_OR_AMBIGUOUS_FLAGS.has(flagName(arg)))) {
    return false
  }

  const subcommandIndex = kubectlSubcommandIndex(args)
  if (subcommandIndex < 0) return false
  const subcommand = args[subcommandIndex]!.toLowerCase()
  const positionals = kubectlPositionals(args, subcommandIndex + 1)

  if (KUBECTL_READ_ONLY_SUBCOMMANDS.has(subcommand)) {
    if (
      (subcommand === 'get' || subcommand === 'describe')
      && referencesKubernetesSecret(positionals)
    ) return subcommand === 'get' && isSecretNameOnlyKubectlGet(args)
    return true
  }

  if (subcommand === 'auth') return positionals[0] === 'can-i'
  if (subcommand === 'config') {
    return ['current-context', 'get-contexts', 'view'].includes(positionals[0] ?? '')
  }
  if (subcommand === 'cluster-info') return positionals.length === 0
  if (subcommand === 'rollout') return ['history', 'status'].includes(positionals[0] ?? '')
  return false
}

const KUBECTL_FAILURE_FANOUT_TARGET_FLAGS = new Set([
  '--cluster',
  '--context',
  '--namespace',
  '--user',
  '-n',
])

export function terminalBatchFailureCouplingKey(
  input: Record<string, unknown>,
): string | null {
  const normalized = normalizeTerminalCommandShape(input)
  const executable = typeof normalized.executable === 'string'
    ? normalized.executable
    : ''
  if (normalizeExecutableName(executable) !== 'kubectl') return null
  const args = normalizeTerminalArgs(normalized.args, executable)
  if (!isReadOnlyKubectlCommand(args)) return null

  const template: string[] = []
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index]!
    const name = flagName(arg)
    if (!KUBECTL_FAILURE_FANOUT_TARGET_FLAGS.has(name)) {
      template.push(arg)
      continue
    }
    if (arg.includes('=')) {
      template.push(`${arg.slice(0, arg.indexOf('='))}=<target>`)
      continue
    }
    template.push(arg, '<target>')
    index += 1
  }
  return JSON.stringify(template)
}

const TERMINAL_INPUT_TEMPLATE_FAILURE_PATTERNS = [
  /(?:^|\n)(?:error:\s*)?(?:unknown|unrecognized|invalid)\s+(?:argument|character|flag|option|output format|shorthand flag)\b/iu,
  /(?:^|\n)(?:error:\s*)?flag provided but not defined\b/iu,
  /(?:^|\n)(?:error:\s*)?(?:flag|option)\s+[^\n]+\s+requires?\s+(?:an?\s+)?argument\b/iu,
  /(?:^|\n)(?:error:\s*)?(?:accepts?|requires?)\s+\d+\s+arg(?:ument)?s?\b/iu,
]

export function isTerminalInputTemplateFailure(result: ToolResult): boolean {
  if (
    result.status !== 'error'
    || /_(?:TRANSIENT|USER)$/u.test(result.code ?? '')
    || /^(?:ABORTED|TIMEOUT)$/u.test(result.code ?? '')
  ) return false
  return TERMINAL_INPUT_TEMPLATE_FAILURE_PATTERNS.some((pattern) => pattern.test(result.output))
}

function isBoundedTeaActionsOptionValue(name: string, value: string): boolean {
  if (!value || value.startsWith('-') || /[\u0000-\u001f\u007f]/u.test(value)) return false
  if (name === 'page') return /^\d{1,3}$/u.test(value) && Number(value) >= 1 && Number(value) <= 100
  if (name === 'limit') return /^\d{1,2}$/u.test(value) && Number(value) >= 1 && Number(value) <= 50
  if (name === 'status') return TEA_ACTIONS_RUN_STATUSES.has(value)
  if (name === 'remote') return /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/u.test(value)
  if (name === 'output') return value === 'json'
  return value.length <= 256
}

function isReadOnlyTeaActionsCommand(args: string[]): boolean {
  if (args[0] !== 'actions' || args[1] !== 'runs') return false
  const operation = args[2]
  if (operation !== 'list' && operation !== 'view') return false

  let index = 3
  if (operation === 'view') {
    const runId = args[index]
    if (!runId || !/^\d{1,19}$/u.test(runId) || BigInt(runId) < 1n) return false
    index += 1
  }

  const optionNames = operation === 'list'
    ? TEA_ACTIONS_RUN_LIST_OPTION_NAMES
    : TEA_ACTIONS_RUN_VIEW_OPTION_NAMES
  const seen = new Set<string>()
  while (index < args.length) {
    const raw = args[index]!
    if (raw === '--' || !raw.startsWith('-')) return false
    const equalsIndex = raw.indexOf('=')
    const flag = equalsIndex >= 0 ? raw.slice(0, equalsIndex) : raw
    const name = optionNames.get(flag)
    if (!name || seen.has(name)) return false
    const value = equalsIndex >= 0 ? raw.slice(equalsIndex + 1) : args[index + 1]
    if (!value || !isBoundedTeaActionsOptionValue(name, value)) return false
    seen.add(name)
    index += equalsIndex >= 0 ? 1 : 2
  }
  return true
}

function isTeaActionsRunMetadataSurface(args: string[]): boolean {
  return args[0] === 'actions'
    && args[1] === 'runs'
    && (args[2] === 'list' || args[2] === 'view')
}

function isTrustedTeaExecutable(executable: string): boolean {
  return (!isAbsolute(executable) && executable === 'tea')
    || (isAbsolute(executable) && TRUSTED_TEA_ABSOLUTE_PATHS.has(resolve(executable)))
}

export { scrubChildEnv } from './child-env.js'
import { scrubChildEnv } from './child-env.js'
import { describeExecutableResolution, resolveExecutableOnHost } from './executable-resolution.js'

async function directoryExists(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory()
  } catch {
    return false
  }
}

function normalizeOptionalCwd(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined
  const trimmed = raw.trim()
  return trimmed ? trimmed : undefined
}

async function resolveTerminalCwd(
  requestedCwd: unknown,
  contextCwd: string | undefined,
): Promise<{ cwd?: string; error?: { code: string; output: string } }> {
  const fallbackCwd = normalizeOptionalCwd(contextCwd)
  const rawCwd = normalizeOptionalCwd(requestedCwd)
  const baseCwd = fallbackCwd && await directoryExists(fallbackCwd)
    ? fallbackCwd
    : process.cwd()

  if (!rawCwd) {
    return { cwd: baseCwd }
  }

  const resolvedCwd = resolve(baseCwd, rawCwd)
  if (await directoryExists(resolvedCwd)) {
    return { cwd: resolvedCwd }
  }

  const hint = fallbackCwd
    ? ` Use the session cwd instead: ${fallbackCwd}, or omit cwd.`
    : ' Omit cwd or run pwd/ls from the default session directory to rediscover the workspace.'
  return {
    error: {
      code: 'CWD_NOT_FOUND_PERMANENT',
      output: `Working directory does not exist: ${resolvedCwd}.${hint}`,
    },
  }
}

async function normalizeTerminalInputCwd(
  input: Record<string, unknown>,
  contextCwd: string | undefined,
): Promise<Record<string, unknown>> {
  const fallbackCwd = normalizeOptionalCwd(contextCwd)
  if (!fallbackCwd || !(await directoryExists(fallbackCwd))) {
    return input
  }

  const rawCwd = normalizeOptionalCwd(input.cwd)
  if (!rawCwd) {
    return { ...input, cwd: fallbackCwd }
  }

  return { ...input, cwd: resolve(fallbackCwd, rawCwd) }
}

function normalizeExecutableName(executable: string): string {
  return basename(executable).toLowerCase().replace(/\.exe$/i, '')
}

function hasShellControlSyntax(command: string): boolean {
  let quote: '"' | "'" | null = null
  let escaped = false

  for (let index = 0; index < command.length; index++) {
    const char = command[index]!

    if (escaped) {
      escaped = false
      continue
    }

    if (char === '\\') {
      escaped = true
      continue
    }

    if (quote) {
      if (char === quote) {
        quote = null
      }
      continue
    }

    if (char === '"' || char === "'") {
      quote = char
      continue
    }

    if (SHELL_CONTROL_CHARS.has(char)) {
      return true
    }

    if (char === '&' && command[index + 1] === '&') {
      return true
    }
  }

  return false
}

function commandStringInput(
  input: Record<string, unknown>,
  command: string,
): Record<string, unknown> {
  if (hasShellControlSyntax(command)) {
    return {
      ...input,
      executable: 'bash',
      args: ['-lc', command],
    }
  }

  const tokens = tokenizeShellWords(command)
  if (!tokens?.length) {
    return input
  }

  const [executable, ...args] = tokens
  if (!executable) {
    return input
  }

  return {
    ...input,
    executable,
    args: input.args ?? args,
  }
}

function collectTerminalInputText(input: Record<string, unknown>): string[] {
  const normalized = normalizeTerminalCommandShape(input)
  const executable = typeof normalized.executable === 'string'
    ? normalized.executable
    : ''
  const args = normalizeTerminalArgs(normalized.args, executable)
  const texts = [
    executable,
    ...args,
  ].filter((value) => value.trim())

  for (const key of ['cmd', 'command']) {
    const value = normalized[key]
    if (typeof value === 'string' && value.trim()) {
      texts.push(value)
    }
  }

  return texts
}

export function detectTerminalInputPlaceholder(
  input: Record<string, unknown>,
): { reason: string } | null {
  for (const text of collectTerminalInputText(input)) {
    for (const { pattern, reason } of TERMINAL_PLACEHOLDER_PATTERNS) {
      if (pattern.test(text)) {
        return { reason }
      }
    }
  }
  return null
}

function terminalPlaceholderResult(reason: string): ToolResult {
  return {
    output: [
      `terminal.run input contains unresolved placeholder values: ${reason}.`,
      'The command was not executed. Replace placeholders with concrete values, or ask the user for the missing secret/value before running a mutating command.',
    ].join(' '),
    status: 'error',
    durationMs: 0,
    code: 'INVALID_INPUT_PERMANENT',
  }
}

const TERMINAL_SHELL_EXECUTABLES = new Set([
  'bash',
  'cmd',
  'dash',
  'fish',
  'powershell',
  'pwsh',
  'sh',
  'zsh',
])

const TERMINAL_ARGUMENT_REQUIRED_EXECUTABLES = new Set([
  'bash',
  'cmd',
  'dash',
  'fish',
  'node',
  'perl',
  'php',
  'powershell',
  'pwsh',
  'python',
  'python3',
  'ruby',
  'sh',
  'zsh',
])

export function detectMissingTerminalArguments(
  executable: string,
  args: readonly string[],
): string | null {
  const name = normalizeExecutableName(executable)
  return args.length === 0 && TERMINAL_ARGUMENT_REQUIRED_EXECUTABLES.has(name)
    ? name
    : null
}

function terminalMissingArgumentsResult(executable: string): ToolResult {
  const shell = SAFE_SHELL_WRAPPERS.has(normalizeExecutableName(executable))
  return {
    output: [
      `terminal.run received ${JSON.stringify(executable)} without arguments; the command was not executed.`,
      shell
        ? 'Pass a script path or use args ["-c", "<script>"]; an interactive shell is not available in an agent turn.'
        : 'Pass the program arguments (for example ["-c", "<script>"] or ["--version"]) so the invocation has a finite, observable result.',
    ].join(' '),
    status: 'error',
    durationMs: 0,
    code: 'INVALID_INPUT_PERMANENT',
  }
}

async function shellScriptInputError(
  executable: string, args: readonly string[], cwd: string,
): Promise<ToolResult | null> {
  if (!SAFE_SHELL_WRAPPERS.has(normalizeExecutableName(executable))) return null
  const script = args[0]
  if (!script || script.startsWith('-')) return null
  const candidates = script.includes('/') || script.includes('\\')
    ? [resolve(cwd, script)]
    : [resolve(cwd, script), ...(process.env.PATH ?? '').split(delimiter)
      .filter(Boolean).map(directory => resolve(directory, script))]
  for (const path of candidates) {
    let file
    try {
      file = await open(path, 'r')
    } catch (openError) {
      const code = (openError as NodeJS.ErrnoException).code
      if (code === 'ENOENT' || code === 'ENOTDIR') continue
      return null
    }
    let binary = false
    try {
      if (!(await file.stat()).isFile()) continue
      const prefix = Buffer.alloc(4)
      const { bytesRead } = await file.read(prefix, 0, 4, 0)
      binary = bytesRead >= 4 && prefix.equals(Buffer.from([0x7f, 0x45, 0x4c, 0x46]))
        || bytesRead >= 2 && prefix[0] === 0x4d && prefix[1] === 0x5a
    } finally { await file.close() }
    if (!binary) return null
    return {
      status: 'error', code: 'INVALID_INPUT_PERMANENT', durationMs: 0,
      output: 'The shell script argument resolves to a binary executable. Invoke that program directly using executable/args; for shell source use args ["-c", "<script>"]. Nothing was executed.',
    }
  }
  if (!['cd', 'pwd', 'export', 'source', 'exec'].includes(script)) return null
  return {
    status: 'error', code: 'INVALID_INPUT_PERMANENT', durationMs: 0,
    output: 'A shell builtin was supplied as a script filename. Use cwd for the working directory or args ["-c", "<script>"] for shell source. Nothing was executed.',
  }
}

const STANDALONE_SHELL_CONTROL_ARG_PATTERN =
  /^(?:&&|\|\||[|;]|\d*(?:>>?|<<?)|&>|\d*>&(?:\d+|-))$/u

export function detectDirectArgvShellControl(
  _executable: string,
  args: readonly string[],
): string | null {
  return args.find((arg) => STANDALONE_SHELL_CONTROL_ARG_PATTERN.test(arg.trim())) ?? null
}

function terminalShellControlResult(control: string): ToolResult {
  return {
    output: [
      `terminal.run direct argv contains the shell control token ${JSON.stringify(control)}.`,
      'The command was not executed. Remove redirects, pipelines, chains, and trailing status echoes because terminal.run already captures stdout, stderr, and the exit status; use an explicit shell executable with -c only when a shell script is genuinely required.',
    ].join(' '),
    status: 'error',
    durationMs: 0,
    code: 'INVALID_INPUT_PERMANENT',
  }
}

const TRAILING_STATUS_ECHO_PATTERN = /(?:^|[;&|]\s*)echo\s+(?:-[A-Za-z]+\s+)?[^\n;&|]*\$\?[^\n;&|]*\s*$/u

export function detectTrailingShellStatusEcho(
  executable: string,
  args: readonly string[],
): boolean {
  if (!TERMINAL_SHELL_EXECUTABLES.has(normalizeExecutableName(executable))) {
    return false
  }
  const script = extractShellCommand([...args])
  return typeof script === 'string' && TRAILING_STATUS_ECHO_PATTERN.test(script.trim())
}

function terminalTrailingStatusEchoResult(): ToolResult {
  return {
    output: [
      'terminal.run shell script ends with an echo of $?, which masks the real command exit status.',
      'The command was not executed. Remove the trailing status echo and let terminal.run report stdout, stderr, and the actual exit code. Run independent validation commands separately when each result matters.',
    ].join(' '),
    status: 'error',
    durationMs: 0,
    code: 'INVALID_INPUT_PERMANENT',
  }
}

const DEFAULT_TERMINAL_TIMEOUT_MS = 30_000
const MAX_TERMINAL_TIMEOUT_MS = 10 * 60_000
const TERMINAL_TERMINATE_GRACE_MS = 250
const TERMINAL_KILL_SETTLE_MS = 250
const DEFAULT_TERMINAL_EXPECTED_EXIT_CODES = [0] as const
const MAX_TERMINAL_EXPECTED_EXIT_CODES = 16
export function maxTerminalExitCode(platform: NodeJS.Platform = process.platform): number {
  return platform === 'win32' ? 0xffff_ffff : 255
}
const MAX_TERMINAL_EXIT_CODE = maxTerminalExitCode()

export const terminalExpectedExitCodesSchema = {
  type: 'array',
  items: { type: 'integer', minimum: 0, maximum: MAX_TERMINAL_EXIT_CODE },
  minItems: 1,
  maxItems: MAX_TERMINAL_EXPECTED_EXIT_CODES,
  uniqueItems: true,
  description: 'Exact normal process exit codes that satisfy this invocation. Omit for the default `[0]`. Declare intentional non-zero outcomes here instead of masking them with `|| true`, a trailing status echo, or a shell wrapper. Timeout, signal, launch, and sandbox failures never satisfy this contract.',
}

interface TerminalExpectedExitCodeContract {
  codes: number[]
  explicit: boolean
  error?: string
}

export function resolveTerminalExpectedExitCodes(
  input: Record<string, unknown>,
): TerminalExpectedExitCodeContract {
  const raw = input.expectedExitCodes
  if (raw === undefined) {
    return { codes: [...DEFAULT_TERMINAL_EXPECTED_EXIT_CODES], explicit: false }
  }
  if (!Array.isArray(raw)) {
    return {
      codes: [],
      explicit: true,
      error: '`expectedExitCodes` must be a non-empty array of unique integer exit codes.',
    }
  }
  if (raw.length === 0 || raw.length > MAX_TERMINAL_EXPECTED_EXIT_CODES) {
    return {
      codes: [],
      explicit: true,
      error: `\`expectedExitCodes\` must contain between 1 and ${MAX_TERMINAL_EXPECTED_EXIT_CODES} exit codes.`,
    }
  }
  const codes: number[] = []
  for (const value of raw) {
    if (
      typeof value !== 'number'
      || !Number.isInteger(value)
      || value < 0
      || value > MAX_TERMINAL_EXIT_CODE
    ) {
      return {
        codes: [],
        explicit: true,
        error: `Each \`expectedExitCodes\` value must be an integer from 0 through ${MAX_TERMINAL_EXIT_CODE}.`,
      }
    }
    if (codes.includes(value)) {
      return {
        codes: [],
        explicit: true,
        error: '`expectedExitCodes` must not contain duplicate values.',
      }
    }
    codes.push(value)
  }
  return { codes: codes.sort((left, right) => left - right), explicit: true }
}

export function terminalExpectedExitCodeInputError(
  input: Record<string, unknown>,
  contract: TerminalExpectedExitCodeContract,
): ToolResult | null {
  const conflict = contract.explicit
    && input.timeoutOutcome !== undefined
    && input.timeoutOutcome !== 'error'
  const output = contract.error
    ?? (conflict
      ? '`expectedExitCodes` requires a normally exited process and cannot be combined with a successful timeout outcome.'
      : null)
  return output
    ? {
        output: `terminal.run input is invalid: ${output} The command was not executed.`,
        status: 'error',
        durationMs: 0,
        code: 'INVALID_INPUT_PERMANENT',
      }
    : null
}

function terminalExitContractOutput(
  output: string,
  exitCode: number,
  expectedExitCodes: readonly number[],
): string {
  const evidence = `[terminal.run exit code: ${exitCode}; expected: ${expectedExitCodes.join(', ')}]`
  return output ? `${output}\n${evidence}` : evidence
}

function terminalExitContractResult(input: {
  output: string
  exitCode: number
  expectedExitCodes: readonly number[]
  durationMs: number
  executionPosture: ToolExecutionPosture
}): ToolResult {
  const matched = input.expectedExitCodes.includes(input.exitCode)
  const inputTemplateFailure = isTerminalInputTemplateFailure({
    output: input.output,
    status: 'error',
    durationMs: input.durationMs,
    code: `EXIT_${input.exitCode}`,
  })
  const accepted = matched && !inputTemplateFailure
  return {
    output: terminalExitContractOutput(
      input.output,
      input.exitCode,
      input.expectedExitCodes,
    ),
    status: accepted ? 'success' : 'error',
    durationMs: input.durationMs,
    ...(accepted
      ? {}
      : {
          code: inputTemplateFailure
            ? 'INPUT_TEMPLATE_FAILURE_PERMANENT'
            : 'UNEXPECTED_EXIT_CODE_PERMANENT',
        }),
    metadata: {
      exitCode: input.exitCode,
      expectedExitCodes: [...input.expectedExitCodes],
      exitCodeMatched: matched,
      ...(inputTemplateFailure ? { inputTemplateFailure: true } : {}),
    },
    executionPosture: input.executionPosture,
  }
}

export function terminalCheckIdentity(input: Record<string, unknown>, cwd?: string, observedCwd?: string) {
  const normalized = normalizeTerminalCommandShape(input)
  const executable = typeof normalized.executable === 'string' ? normalized.executable.trim() : ''
  if (!executable) return undefined
  const expected = resolveTerminalExpectedExitCodes(normalized)
  if (expected.error) return undefined
  const directory = observedCwd || normalizeOptionalCwd(normalized.cwd) || cwd
  return {
    executable,
    args: normalizeTerminalArgs(normalized.args, executable),
    cwd: directory ? resolve(cwd ?? process.cwd(), directory) : undefined,
    expectedExitCodes: [...expected.codes].sort((a, b) => a - b),
    network: normalized.network ?? 'none',
    expectedClusterUid: normalized.expectedClusterUid,
  }
}

function isOrdinaryTerminalRunnerExit(result: TerminalRunnerResult): result is TerminalRunnerResult & { exitCode: number } {
  return typeof result.exitCode === 'number' && Number.isSafeInteger(result.exitCode) && (
    result.status === 'success'
    || result.code === 'EXIT_NONZERO_PERMANENT'
    || /^EXIT_\d+$/u.test(result.code ?? '')
  )
}

function terminalUnconfirmedExitResult(
  output: string,
  result: Pick<TerminalRunnerResult, 'durationMs' | 'executionPosture' | 'exitCode' | 'exitSignal'>,
): ToolResult {
  const reason = result.exitSignal
    ? `process terminated by ${result.exitSignal}`
    : 'process ended without a verifiable exit code'
  return {
    output: `${output}${output ? '\n' : ''}[terminal.run ${reason}]`,
    status: 'error',
    durationMs: result.durationMs,
    code: result.exitSignal ? 'PROCESS_TERMINATED_BY_SIGNAL' : 'EXIT_CODE_UNAVAILABLE_PERMANENT',
    ...(result.exitCode === null ? {
      metadata: { exitCode: null, ...(result.exitSignal ? { exitSignal: result.exitSignal } : {}) },
    } : {}),
    executionPosture: result.executionPosture,
  }
}

export interface TerminalRunSpec {
  executable: string
  args: string[]
  cwd?: string
  workspaceRoot?: string
  timeoutMs: number
  signal?: AbortSignal
  cwdBoundary: ToolExecutionPosture['filesystem']['boundary']
  capability?: ReadOnlyNetworkTerminalCapability | 'managed-loopback' | 'workspace-network-write'
  managedLoopbackConnections?: Array<{ port: number; socketPath: string }>
}

export interface TerminalRunnerResult {
  stdout: string
  stderr: string
  status: ToolResult['status']
  durationMs: number
  executionPosture: ToolExecutionPosture
  code?: string
  exitCode?: number | null
  exitSignal?: NodeJS.Signals
}

export interface TerminalRunner {
  run(spec: TerminalRunSpec): Promise<TerminalRunnerResult>
}

export interface TerminalToolOptions {
  runner?: TerminalRunner
  strictWorkspaceRunner?: TerminalRunner
  strictWorkspaceWriteRunner?: TerminalRunner
  strictReadOnlyNetworkRunner?: TerminalRunner
  strictWorkspaceNetworkWriteRunner?: TerminalRunner
  getManagedLoopbackConnections?: (
    sessionId: string | undefined,
    workspaceRoot?: string,
  ) => Array<{ port: number; socketPath: string }>
}

function requestsManagedLoopback(input: Record<string, unknown>): boolean {
  if (input.network === 'loopback') return true
  return Boolean(
    input.network
    && typeof input.network === 'object'
    && !Array.isArray(input.network)
    && (input.network as Record<string, unknown>).mode === 'loopback',
  )
}

function requestsExternalNetwork(input: Record<string, unknown>): boolean {
  if (input.network === 'external') return true
  return Boolean(
    input.network
    && typeof input.network === 'object'
    && !Array.isArray(input.network)
    && (input.network as Record<string, unknown>).mode === 'external',
  )
}

export function buildTerminalExecutionPosture(
  cwd: string,
  boundary: ToolExecutionPosture['filesystem']['boundary'] = 'process_cwd',
): ToolExecutionPosture {
  return {
    sandbox: {
      requested: false,
      active: false,
      mode: 'host',
      fallbackReason:
        'terminal.run executes with Node child_process on the host; use the container-sandbox skill for Docker isolation.',
    },
    filesystem: {
      cwd,
      boundary,
      isolated: false,
      readOnly: false,
      note:
        'No filesystem namespace is applied by terminal.run itself; approval policy evaluates the request before execution.',
    },
    network: {
      isolated: false,
      mode: 'host',
    },
  }
}

export function resolveTerminalTimeoutMs(input: Record<string, unknown>): number {
  const raw =
    input.timeoutMs
    ?? input.timeout_ms
    ?? input['timeout-ms']
    ?? input.timeout
  let value: number | null = null
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    value = raw
  } else if (typeof raw === 'string') {
    const trimmed = raw.trim()
    if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
      value = Number.parseFloat(trimmed)
    }
  }
  if (value == null || !Number.isFinite(value) || value <= 0) {
    return DEFAULT_TERMINAL_TIMEOUT_MS
  }
  return Math.min(MAX_TERMINAL_TIMEOUT_MS, Math.max(1, Math.floor(value)))
}

type AcceptedTerminalTimeoutOutcome = 'success_if_output' | 'observation_complete'

function acceptedTerminalTimeoutOutcome(
  input: Record<string, unknown>,
  stdout: string,
): AcceptedTerminalTimeoutOutcome | null {
  if (input.timeoutOutcome === 'observation_complete') return 'observation_complete'
  if (input.timeoutOutcome === 'success_if_output' && stdout.trim().length > 0) {
    return 'success_if_output'
  }
  return null
}

function isTerminalTimeoutCode(code: string | undefined): boolean {
  return code === 'TIMEOUT' || code === 'TIMEOUT_TRANSIENT'
}

function acceptedTimeoutOutput(
  stdout: string,
  timeoutMs: number,
  outcome: AcceptedTerminalTimeoutOutcome,
): string {
  if (stdout.trim().length > 0) return stdout
  if (outcome === 'observation_complete') {
    return `Observation window completed after ${timeoutMs}ms; no stdout was emitted.`
  }
  return stdout
}

function acceptedTimeoutMetadata(
  timeoutMs: number,
  outcome: AcceptedTerminalTimeoutOutcome,
  stdout: string,
): Record<string, unknown> {
  return {
    timedOut: true,
    timeoutOutcome: outcome,
    observationWindowMs: timeoutMs,
    stdoutCaptured: stdout.trim().length > 0,
  }
}

function hasExplicitTerminalArgs(rawArgs: unknown): boolean {
  if (rawArgs == null) {
    return false
  }
  if (Array.isArray(rawArgs)) {
    return rawArgs.length > 0
  }
  if (typeof rawArgs === 'string') {
    return rawArgs.trim().length > 0
  }
  return true
}

function terminalSerializedArgsError(input: Record<string, unknown>): ToolResult | null {
  if (typeof input.args !== 'string' || !input.args.trimStart().startsWith('[')) return null
  try {
    if (Array.isArray(JSON.parse(input.args))) return null
  } catch {
  }
  return {
    status: 'error',
    code: 'INVALID_INPUT_PERMANENT',
    durationMs: 0,
    output: 'terminal.run: invalid serialized argv array. Nothing was executed. Pass args as an actual argv array, not a malformed JSON string or an expression. For a literal argument beginning with [, put that literal inside the argv array. Correct the arguments before retrying.',
  }
}

export function normalizeTerminalCommandShape(
  input: Record<string, unknown>,
): Record<string, unknown> {
  if (typeof input.executable === 'string' && input.executable.trim()) {
    const executable = input.executable.trim()
    if (!hasExplicitTerminalArgs(input.args) && /\s/.test(executable)) {
      return commandStringInput(input, executable)
    }
    const { command: _command, cmd: _cmd, ...canonical } = input
    return { ...canonical, executable }
  }

  const rawCommand = input.cmd ?? input.command
  if (Array.isArray(rawCommand)) {
    const tokens = rawCommand
      .map((value) => String(value).trim())
      .filter(Boolean)
    const [executable, ...args] = tokens
    if (!executable) {
      return input
    }
    return {
      ...input,
      executable,
      args: input.args ?? args,
    }
  }

  if (typeof rawCommand === 'string') {
    const command = rawCommand.trim()
    if (!command) {
      return input
    }
    return commandStringInput(input, command)
  }

  if (typeof input.executable !== 'string' || !input.executable.trim()) {
    if (typeof input.args === 'string' && input.args.trim()) {
      return commandStringInput({ ...input, args: undefined }, input.args.trim())
    }
    if (Array.isArray(input.args) && input.args.length > 0) {
      const tokens = input.args.map((value) => String(value).trim()).filter(Boolean)
      if (tokens.length === 1) {
        return commandStringInput({ ...input, args: undefined }, tokens[0]!)
      }
      const [executable, ...rest] = tokens
      if (executable) {
        return { ...input, executable, args: rest }
      }
    }
  }

  return input
}

export function normalizeTerminalArgs(rawArgs: unknown, executable?: string): string[] {
  if (rawArgs == null) return []
  if (Array.isArray(rawArgs)) {
    return normalizeTerminalArgArray(rawArgs.map((arg) => String(arg)), executable)
  }
  if (typeof rawArgs !== 'string') {
    return []
  }
  const trimmed = rawArgs.trim()
  if (!trimmed) return []
  if (trimmed.startsWith('[')) {
    try {
      const parsed = JSON.parse(trimmed)
      if (Array.isArray(parsed)) {
        return normalizeTerminalArgArray(parsed.map((arg) => String(arg)), executable)
      }
    } catch {
    }
  }
  const tokenized = tokenizeSimpleShellCommand(trimmed)
  if (tokenized) return dropRepeatedExecutable(tokenized, executable)
  return trimmed.split(/\s+/).filter(Boolean)
}

function dropRepeatedExecutable(args: string[], executable: string | undefined): string[] {
  if (!executable || args.length === 0) {
    return args
  }

  return normalizeExecutableName(args[0]!) === normalizeExecutableName(executable)
    ? args.slice(1)
    : args
}

function normalizeTerminalArgArray(args: string[], executable: string | undefined): string[] {
  const withoutRepeatedExecutable = dropRepeatedExecutable(args, executable)
  if (withoutRepeatedExecutable.length !== args.length) {
    return withoutRepeatedExecutable
  }

  if (args.length !== 1) {
    return args
  }

  const onlyArg = args[0]?.trim() ?? ''
  if (!onlyArg) {
    return args
  }

  if (
    executable
    && SAFE_SHELL_WRAPPERS.has(normalizeExecutableName(executable))
    && /(?:&&|\|\||[|;<>\n`$()])/u.test(onlyArg)
  ) {
    return ['-lc', onlyArg]
  }

  const tokenized = tokenizeSimpleShellCommand(onlyArg)
  if (!tokenized || tokenized.length <= 1) {
    return args
  }

  if (
    executable
    && normalizeExecutableName(tokenized[0]!) === normalizeExecutableName(executable)
  ) {
    return tokenized.slice(1)
  }

  return onlyArg.startsWith('-') ? tokenized : args
}

function tokenizeShellWords(command: string): string[] | null {
  if (!command.trim()) {
    return null
  }

  const tokens: string[] = []
  let current = ''
  let quote: '"' | "'" | null = null
  let escaped = false

  for (let index = 0; index < command.length; index++) {
    const char = command[index]!

    if (escaped) {
      current += char
      escaped = false
      continue
    }

    if (char === '\\') {
      escaped = true
      continue
    }

    if (quote) {
      if (char === quote) {
        quote = null
      } else {
        current += char
      }
      continue
    }

    if (char === '"' || char === "'") {
      quote = char
      continue
    }

    if (/\s/.test(char)) {
      if (current) {
        tokens.push(current)
        current = ''
      }
      continue
    }

    current += char
  }

  if (escaped || quote) {
    return null
  }

  if (current) {
    tokens.push(current)
  }

  return tokens.length > 0 ? tokens : null
}

function tokenizeSimpleShellCommand(command: string): string[] | null {
  if (DISALLOWED_SIMPLE_SHELL_META.test(command)) {
    return null
  }
  return tokenizeShellWords(command)
}

function splitSimpleShellChain(command: string): string[] | null {
  if (!command.trim()) {
    return null
  }

  const segments: string[] = []
  let current = ''
  let quote: '"' | "'" | null = null
  let escaped = false

  for (let index = 0; index < command.length; index++) {
    const char = command[index]!

    if (escaped) {
      current += char
      escaped = false
      continue
    }

    if (char === '\\') {
      escaped = true
      continue
    }

    if (quote) {
      if (char === quote) {
        quote = null
      }
      current += char
      continue
    }

    if (char === '"' || char === "'") {
      quote = char
      current += char
      continue
    }

    if (char === '&') {
      const next = command[index + 1]
      if (next !== '&') {
        return null
      }

      const trimmed = current.trim()
      if (!trimmed) {
        return null
      }

      segments.push(trimmed)
      current = ''
      index += 1
      continue
    }

    if (DISALLOWED_SIMPLE_SHELL_META.test(char)) {
      return null
    }

    current += char
  }

  if (escaped || quote) {
    return null
  }

  const trailing = current.trim()
  if (!trailing) {
    return null
  }

  segments.push(trailing)
  return segments
}

function extractGitSubcommand(args: string[]): string | null {
  let skipNext = false
  for (const arg of args) {
    if (skipNext) {
      skipNext = false
      continue
    }

    if (GIT_GLOBAL_FLAGS_WITH_VALUE.has(arg)) {
      skipNext = true
      continue
    }

    if (arg.startsWith('-c') && arg !== '-c') {
      continue
    }

    if (arg.startsWith('-')) {
      continue
    }

    return arg.toLowerCase()
  }

  return null
}

function isReplaySafeGitCommand(args: string[]): boolean {
  const subcommand = extractGitSubcommand(args)
  if (!subcommand) {
    return false
  }

  if (SAFE_GIT_SUBCOMMANDS.has(subcommand)) {
    return true
  }

  if (subcommand === 'branch') {
    const branchArgs = args.slice(args.findIndex((arg) => arg.toLowerCase() === subcommand) + 1)
    const nonFlags = branchArgs.filter((arg) => !arg.startsWith('-'))
    return nonFlags.length === 0
  }

  if (subcommand === 'remote') {
    const remoteArgs = args.slice(args.findIndex((arg) => arg.toLowerCase() === subcommand) + 1)
    if (remoteArgs.length === 0) {
      return true
    }
    return ['-v', 'show', 'get-url'].includes(remoteArgs[0]!.toLowerCase())
  }

  return false
}

function extractShellCommand(args: string[]): string | null {
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]!
    if (arg === '-c' || arg === '-lc' || arg === '-cl') {
      const script = args[index + 1]
      if (typeof script !== 'string') {
        return null
      }

      return index + 2 === args.length ? script : null
    }
  }

  return null
}

function classifyCommand(
  executable: string,
  args: string[],
  depth = 0,
): ToolResumeSafety {
  if (depth > 1) {
    return 'replay-risky'
  }

  const command = normalizeExecutableName(executable)
  if (!command) {
    return 'replay-risky'
  }

  if (SAFE_SHELL_WRAPPERS.has(command)) {
    const script = extractShellCommand(args)
    if (!script) {
      return 'replay-risky'
    }

    const segments = splitSimpleShellChain(script)
    if (!segments || segments.length === 0) {
      return 'replay-risky'
    }

    for (const segment of segments) {
      const innerTokens = tokenizeSimpleShellCommand(segment)
      if (!innerTokens || innerTokens.length === 0) {
        return 'replay-risky'
      }

      if (innerTokens[0]!.includes('=')) {
        return 'replay-risky'
      }

      if (
        classifyCommand(
          innerTokens[0]!,
          innerTokens.slice(1),
          depth + 1,
        ) !== 'replay-safe'
      ) {
        return 'replay-risky'
      }
    }

    return 'replay-safe'
  }

  if (command === 'git') {
    return isReplaySafeGitCommand(args) ? 'replay-safe' : 'replay-risky'
  }

  if (command === 'tea') {
    return isReadOnlyTeaActionsCommand(args) ? 'replay-safe' : 'replay-risky'
  }

  if (command === 'sed') {
    const hasInPlaceFlag = args.some(
      (arg) => arg === '-i' || arg === '--in-place' || arg.startsWith('-i'),
    )
    return hasInPlaceFlag ? 'replay-risky' : 'replay-safe'
  }

  return SAFE_TERMINAL_COMMANDS.has(command)
    ? 'replay-safe'
    : 'replay-risky'
}

export function getTerminalResumeSafety(
  input: Record<string, unknown>,
): ToolResumeSafety {
  if (terminalSerializedArgsError(input)) return 'replay-risky'
  const executable = typeof input.executable === 'string' ? input.executable : ''
  const args = normalizeTerminalArgs(input.args, executable)

  return classifyCommand(executable, args)
}

export function resolveReadOnlyNetworkTerminalCapability(
  input: Record<string, unknown>,
): ReadOnlyNetworkTerminalCapability | undefined {
  if (terminalSerializedArgsError(input)) return undefined
  const normalized = normalizeTerminalCommandShape(input)
  const executable = typeof normalized.executable === 'string' ? normalized.executable : ''
  const command = normalizeExecutableName(executable)
  const args = normalizeTerminalArgs(normalized.args, executable)
  if (
    command === 'kubectl'
    && (
      (!isAbsolute(executable) && executable === 'kubectl')
      || (isAbsolute(executable) && TRUSTED_KUBECTL_ABSOLUTE_PATHS.has(resolve(executable)))
    )
    && isReadOnlyKubectlCommand(args)
  ) return 'kubectl-readonly'
  if (
    command === 'tea'
    && isTrustedTeaExecutable(executable)
    && isReadOnlyTeaActionsCommand(args)
  ) return 'gitea-actions-readonly'
  return undefined
}

export function isReadOnlyNetworkTerminalCommand(input: Record<string, unknown>): boolean {
  return resolveReadOnlyNetworkTerminalCapability(input) !== undefined
}

async function normalizeTerminalInput(
  input: Record<string, unknown>,
  contextCwd: string | undefined,
): Promise<Record<string, unknown>> {
  const withCwd = await normalizeTerminalInputCwd(input, contextCwd)
  const normalizedCommand = normalizeTerminalCommandShape(withCwd)
  if (terminalSerializedArgsError(withCwd)) return { ...normalizedCommand, args: withCwd.args }
  if (typeof normalizedCommand.executable !== 'string') {
    return normalizedCommand
  }

  const args = normalizeTerminalArgs(
    normalizedCommand.args,
    normalizedCommand.executable,
  )
  if (normalizedCommand.args == null && args.length === 0) {
    return normalizedCommand
  }

  return { ...normalizedCommand, args }
}

function terminalRetryEffectIdentity(input: Record<string, unknown>, contextCwd?: string): string | undefined {
  const normalized = normalizeTerminalCommandShape(input)
  const executable = normalized.executable
  if (typeof executable !== 'string' || !executable || terminalSerializedArgsError(input)) return undefined
  const base = normalizeOptionalCwd(contextCwd) ?? process.cwd()
  const cwd = resolve(base, normalizeOptionalCwd(normalized.cwd) ?? '.')
  const network = requestsManagedLoopback(normalized) ? 'loopback' : requestsExternalNetwork(normalized) ? 'external' : 'none'
  return JSON.stringify([executable, normalizeTerminalArgs(normalized.args, executable), cwd, network, normalized.expectedClusterUid])
}

const NETWORK_REACH_FAILURE_PATTERN =
  /(getaddrinfo\s+E|\bENOTFOUND\b|\bEAI_AGAIN\b|\bENETUNREACH\b|Temporary failure in name resolution|Could not resolve host|Name or service not known|nodename nor servname provided|network is unreachable|no route to host|dial tcp: lookup)/i

const NETWORK_ISOLATION_RETRY_HINT =
  '\n[recovery:terminal-network-external-retry]\n[hint] This command ran inside a network-isolated sandbox (network: none), and the failure above is a network-reach error — the tool itself is available. If the command legitimately needs public network access (package install, dependency/registry fetch, crawler), retry the SAME terminal.run call with network: "external". That capability is approval-gated, keeps writes confined to the active workspace, and hides host home/credentials. Do not conclude the task is impossible before trying it.'

const READ_ONLY_FILESYSTEM_FAILURE_PATTERN = /(Read-only file system|\bEROFS\b)/i

const READ_ONLY_WORKSPACE_MUTATION_HINT =
  '\n[hint] Terminal commands in this sandbox mount the workspace read-only by design — only the terminal mount is read-only, not the workspace itself. To create or modify files use fs.write / fs.edit / fs.append / apply_patch, to move or rename use fs.move, and to delete a file use an apply_patch "*** Delete File" hunk. Do not conclude the filesystem or the task is blocked because an in-sandbox mutation command failed.'

export function decorateSandboxRestrictionFailure(
  output: string,
  runResult: {
    status: 'success' | 'error'
    stdout: string
    stderr: string
    executionPosture: ToolExecutionPosture
  },
): string {
  if (runResult.status !== 'error') return output
  const combined = `${runResult.stdout}\n${runResult.stderr}`
  let decorated = output
  if (
    runResult.executionPosture.network.isolated
    && NETWORK_REACH_FAILURE_PATTERN.test(combined)
  ) {
    decorated = `${decorated}${NETWORK_ISOLATION_RETRY_HINT}`
  }
  if (
    runResult.executionPosture.filesystem.readOnly
    && READ_ONLY_FILESYSTEM_FAILURE_PATTERN.test(combined)
  ) {
    decorated = `${decorated}${READ_ONLY_WORKSPACE_MUTATION_HINT}`
  }
  return decorated
}

const SHELL_EXECUTION_NAMES = new Set([
  'bash', 'dash', 'sh', 'zsh', 'fish', 'csh', 'tcsh',
])
const SHELL_CHILD_LAUNCH_FAILURE_PATTERN =
  /(?:^|\n)(?:[^/\s:\n]+\/)*(?:bash|dash|sh|zsh|fish|csh|tcsh):\s*(?:(?:[^:\n\d]+\s+)?\d+:\s*[^:\n]+:\s*\S[^\n]*|[^:\n]+:\s*(?:command not found|not found|No such file or directory|Permission denied))\s*$/imu

function hidesShellChildLaunchFailure(executable: string, stderr: string): boolean {
  const executableName = executable.replace(/\\/g, '/').split('/').at(-1)?.toLowerCase() ?? ''
  return SHELL_EXECUTION_NAMES.has(executableName)
    && SHELL_CHILD_LAUNCH_FAILURE_PATTERN.test(stderr.trim())
}

interface LocalTerminalProcessResult {
  producedBytes: number
  stdout: string
  stderr: string
  exitCode: number | null
  termSignal: NodeJS.Signals | null
  timedOut: boolean
  durationMs: number
}

const LEGACY_CONSOLE_ENCODINGS_BY_LANGUAGE: Record<string, string> = {
  ko: 'euc-kr',
  ja: 'shift_jis',
  zh: 'gbk',
}

export function decodeConsoleOutput(buffer: Buffer): string {
  if (buffer.byteLength === 0) return ''
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(buffer)
  } catch {
    const language = (() => {
      try {
        return Intl.DateTimeFormat().resolvedOptions().locale.split('-')[0] ?? ''
      } catch {
        return ''
      }
    })()
    const candidates = [
      LEGACY_CONSOLE_ENCODINGS_BY_LANGUAGE[language],
      'euc-kr',
      'shift_jis',
      'gbk',
      'windows-1252',
    ]
    for (const encoding of candidates) {
      if (!encoding) continue
      try {
        return new TextDecoder(encoding).decode(buffer)
      } catch {
      }
    }
    return buffer.toString('utf8')
  }
}

async function runLocalTerminalProcess(spec: {
  executable: string
  args: string[]
  cwd?: string
  timeoutMs: number
  signal?: AbortSignal
}): Promise<LocalTerminalProcessResult> {
  const start = Date.now()
  const stdout = new BoundedTerminalOutput()
  const stderr = new BoundedTerminalOutput()

  return new Promise((resolvePromise, reject) => {
    if (spec.signal?.aborted) {
      reject(getAbortError(spec.signal, `Command ${spec.executable} aborted`))
      return
    }

    const isolatedProcessGroup = process.platform !== 'win32'
    const child = spawn(spec.executable, spec.args, {
      cwd: spec.cwd,
      env: scrubChildEnv(process.env),
      detached: isolatedProcessGroup,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    })
    let settled = false
    let timedOut = false
    let aborted = false
    let terminationStarted = false
    let timeout: ReturnType<typeof setTimeout> | null = null
    let killTimer: ReturnType<typeof setTimeout> | null = null
    let settleTimer: ReturnType<typeof setTimeout> | null = null

    const clearTimers = () => {
      if (timeout) clearTimeout(timeout)
      if (killTimer) clearTimeout(killTimer)
      if (settleTimer) clearTimeout(settleTimer)
    }

    const signalProcessTree = (signal: NodeJS.Signals) => {
      if (isolatedProcessGroup && child.pid) {
        try {
          process.kill(-child.pid, signal)
          return
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code === 'ESRCH') return
        }
      }
      try {
        child.kill(signal)
      } catch {
      }
    }

    const settle = (exitCode: number | null, termSignal: NodeJS.Signals | null) => {
      if (settled) return
      settled = true
      clearTimers()
      spec.signal?.removeEventListener('abort', onAbort)
      if (aborted || spec.signal?.aborted) {
        reject(getAbortError(spec.signal, `Command ${spec.executable} aborted`))
        return
      }
      resolvePromise({
        producedBytes: stdout.byteLength + stderr.byteLength,
        stdout: stdout.read('stdout', decodeConsoleOutput),
        stderr: stderr.read('stderr', decodeConsoleOutput),
        exitCode,
        termSignal,
        timedOut,
        durationMs: Date.now() - start,
      })
    }

    const settleReject = (error: unknown) => {
      if (settled) return
      settled = true
      clearTimers()
      spec.signal?.removeEventListener('abort', onAbort)
      reject(error)
    }

    const beginTermination = () => {
      if (terminationStarted || settled) return
      terminationStarted = true
      signalProcessTree('SIGTERM')
      killTimer = setTimeout(() => {
        signalProcessTree('SIGKILL')
        settleTimer = setTimeout(() => {
          child.stdout.destroy()
          child.stderr.destroy()
          settle(null, 'SIGKILL')
        }, TERMINAL_KILL_SETTLE_MS)
        settleTimer.unref?.()
      }, TERMINAL_TERMINATE_GRACE_MS)
      killTimer.unref?.()
    }

    const onAbort = () => {
      if (aborted || settled) return
      aborted = true
      beginTermination()
    }

    timeout = setTimeout(() => {
      if (timedOut || settled) return
      timedOut = true
      beginTermination()
    }, spec.timeoutMs)
    timeout.unref?.()
    spec.signal?.addEventListener('abort', onAbort, { once: true })

    child.stdout.on('data', (chunk: Buffer) => stdout.append(chunk))
    child.stderr.on('data', (chunk: Buffer) => stderr.append(chunk))
    child.on('error', settleReject)
    child.on('close', settle)
  })
}

const MAX_TERMINAL_VALIDATION_INPUTS = 32
const MAX_TERMINAL_VALIDATION_PATH_LENGTH = 4096

function terminalValidationInputsError(input: Record<string, unknown>): ToolResult | null {
  const lists = [input.validationInputs, input.validationOptionalInputs].filter(paths => paths !== undefined)
  if (!lists.length) return null
  if (input.actionPurpose === 'validate' && lists.every((paths): paths is string[] => Array.isArray(paths)
    && paths.length <= MAX_TERMINAL_VALIDATION_INPUTS
    && paths.every(path => typeof path === 'string' && path.trim().length > 0
      && path.length <= MAX_TERMINAL_VALIDATION_PATH_LENGTH && !path.includes('\0')))
    && lists.reduce((total, paths) => total + paths.length, 0) <= MAX_TERMINAL_VALIDATION_INPUTS) return null
  return {
    status: 'error', code: 'INVALID_INPUT_PERMANENT', durationMs: 0,
    output: `validationInputs and validationOptionalInputs require actionPurpose "validate" and arrays with up to ${MAX_TERMINAL_VALIDATION_INPUTS} nonempty local file paths in total.`,
  }
}

export function createTerminalTool(options: TerminalToolOptions = {}): ToolDefinitionRuntime {
  const compatibilityFields = ['command', 'cmd', 'timeout_ms', 'timeout-ms', 'timeout'] as const
  const tool: ToolDefinitionRuntime = {
    name: 'terminal.run',
    unavailableReason: (context) => context.workspaceRoot?.trim()
      && !options.strictWorkspaceRunner && !options.strictWorkspaceWriteRunner
      && !options.strictReadOnlyNetworkRunner && !options.strictWorkspaceNetworkWriteRunner
      ? 'No strict-workspace terminal runner is configured on this host. Use available file observation tools for file read-back; command execution is unavailable in this boundary.'
      : undefined,
    description:
      'Execute one program through the configured terminal runner. Always pass `executable` as the program name and `args` as an argv array. Shell builtins such as `command`, pipelines (|), redirects (>), or `&&`/`;` chains require an explicit `bash -c "<script>"` wrapper. Common installed developer toolchains are projected read-only into an isolated sandbox PATH while host credentials remain hidden: invoke the intended tool directly once. If the result is `EXECUTABLE_NOT_FOUND_PERMANENT`, treat that tool as unavailable; do not scan `/`, probe unrelated directories, or repeat the same lookup. A depth-, count-, or line-bounded inventory such as `find -maxdepth`, `head`, or `--max-count` proves only the requested scope; never infer that deeper or omitted files do not exist. For a negative test or health-state command that intentionally exits non-zero, declare the acceptable codes in `expectedExitCodes`; do not hide the real result with `|| true` or a status echo. Use `timeoutMs` to bound observation instead of wrapping the command with shell `timeout` or a trailing status echo. For a watch/follow command where silence is a valid "no changes" result, use `timeoutOutcome: observation_complete`; reaching the deadline then succeeds even with no stdout. Use `success_if_output` only when captured stdout is required for a usable bounded-observation result. Both modes are for commands intentionally expected to remain running until the deadline; commands that must exit normally to prove completion must keep the default `error`. When the user asks for changes during the observation window, prefer the command\'s native changes-only/watch-only option so an initial state replay is not reported as a new change. If a before/after comparison genuinely requires a delay, call `sleep` directly with a finite duration; do not wrap it in a shell. After an observation completes, interpret its output (including explicit no-output completion) instead of adding another delay or repeating the same observation. Under ReadOnly autonomy, a strict workspace lets local commands run in a fail-closed read-only, no-network sandbox; audited remote observation capabilities may receive narrower read-only network access. A direct classified read-only Kubernetes inspection is automatically confined to the read-only network runner even if the call includes `network: external`; shell wrappers, mutations, and Secret value reads never receive that downgrade. To run curl or another API client against a development server previously started with process.start managed loopback ports and available to the same strict workspace, set network to `loopback`; only those capability-bound ports become reachable and external network access stays disabled. For a user-authorized generator, crawler, package installer, or integration command that must both write inside the active workspace and reach public network services, set network to `external`; this uses a workspace-confined bubblewrap sandbox with hidden host home/credentials and requires explicit approval unless a narrower audited read-only capability applies. Prefer dedicated tools when one fits: fs.read/fs.search for files, git.* for repo state, code.* for symbols, and webfetch for a simple GET. Reach for terminal.run only when no other tool covers the job. Legacy `command`/`cmd` inputs are accepted at runtime for compatibility but are intentionally omitted from the model schema.',
    inputContractHint: 'Long output is bounded automatically and the complete output stays readable with tool.output.read (offset/limit); there is no output-limit field here. Prefer a native output limit or narrower selector. An early-closing pipe can interrupt the producer and invalidate an exit-status check.',
    resumeSafety: 'replay-risky',
    resumeSafetyForInput: getTerminalResumeSafety,
    retryEffectIdentity: (input, context) => terminalRetryEffectIdentity(input, context.cwd),
    batchFailureCoupling: {
      groupKey: terminalBatchFailureCouplingKey,
      blocksSiblings: isTerminalInputTemplateFailure,
    },
    normalizeInput: (input, context) =>
      normalizeTerminalInput(input, context.cwd),
    observationCoverage: {
      covers: (observed, requested, context) => {
        if (rejectUnsupportedToolInputFields(tool, observed, compatibilityFields)
          || rejectUnsupportedToolInputFields(tool, requested, compatibilityFields)) return false
        if (terminalSerializedArgsError(observed) || terminalSerializedArgsError(requested)) return false
        const observedIdentity = terminalObservationIdentity(observed, context.cwd)
        return observedIdentity !== null
          && observedIdentity === terminalObservationIdentity(requested, context.cwd)
      },
    },
    validateInput: async (input, context) => {
      const unsupported = rejectUnsupportedToolInputFields(tool, input, compatibilityFields)
      if (unsupported) return unsupported
      const argsError = terminalSerializedArgsError(input) ?? terminalValidationInputsError(input)
      if (argsError) return argsError
      const placeholder = detectTerminalInputPlaceholder(input)
      if (placeholder) return terminalPlaceholderResult(placeholder.reason)
      const normalized = normalizeTerminalCommandShape(input)
      const executable = typeof normalized.executable === 'string' ? normalized.executable : ''
      const clusterGuard = prepareKubernetesTargetGuard(normalized, executable, normalizeTerminalArgs(normalized.args, executable))
      if (clusterGuard && 'status' in clusterGuard) return clusterGuard
      const missingArgumentsExecutable = executable
        ? detectMissingTerminalArguments(
            executable,
            normalizeTerminalArgs(normalized.args, executable),
          )
        : null
      if (missingArgumentsExecutable) {
        return terminalMissingArgumentsResult(missingArgumentsExecutable)
      }
      if (executable && detectTrailingShellStatusEcho(
        executable,
        normalizeTerminalArgs(normalized.args, executable),
      )) {
        return terminalTrailingStatusEchoResult()
      }
      const shellControl = executable
        ? detectDirectArgvShellControl(
            executable,
            normalizeTerminalArgs(normalized.args, executable),
          )
        : null
      if (shellControl) return terminalShellControlResult(shellControl)
      const scriptError = await shellScriptInputError(executable,
        normalizeTerminalArgs(normalized.args, executable),
        typeof normalized.cwd === 'string' ? resolve(context.cwd ?? process.cwd(), normalized.cwd) : context.cwd ?? process.cwd())
      if (scriptError) return scriptError
      const expectedExitContract = resolveTerminalExpectedExitCodes(normalized)
      const expectedExitError = terminalExpectedExitCodeInputError(normalized, expectedExitContract)
      if (expectedExitError) return expectedExitError
      const cwdResolution = await resolveTerminalCwd(normalized.cwd, context.cwd)
      return cwdResolution.error
        ? { ...cwdResolution.error, status: 'error', durationMs: 0 }
        : null
    },
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        executable: {
          type: 'string',
          description: 'Exact program to execute, such as `python3`, `go`, or `curl`. The runner does not parse a command line. For shell syntax, set this to `bash` and put `-c` plus the complete script in `args`; do not set it to `bash` merely to invoke another program.',
        },
        args: {
          type: 'array',
          items: { type: 'string' },
          description: 'Required argument vector passed verbatim to the executable, one array item per argv element. Use [] for a finite program needing no arguments; shells and interpreters need a script or command, for example bash with ["-c", "pwd"]. Redirects, pipelines, and shell operators are not interpreted unless the executable is an explicit shell with `-c`.',
        },
        cwd: { type: 'string', description: 'Working directory. Omit to use the active session cwd; do not invent placeholder paths.' },
        expectedClusterUid: {
          type: 'string',
          description: 'For direct kubectl: trusted expected kube-system namespace UID. Requires explicit --kubeconfig (absolute path) and --context in args. Verify identity before executing; stop on mismatch or failed verification. This is an additional guard, never permission to change a cluster. Use native rollout status/wait for readiness and bounded logs/events for diagnosis; a successful apply does not prove readiness.',
        },
        timeoutMs: { type: 'number', description: 'Timeout in milliseconds' },
        timeoutOutcome: {
          type: 'string',
          enum: ['error', 'success_if_output', 'observation_complete'],
          description: 'How an execution deadline is classified. Default `error`. Use `success_if_output` when captured stdout is required for a usable bounded-observation result. Use `observation_complete` for an intentional watch/follow window where no stdout validly means no observed changes.',
        },
        expectedExitCodes: terminalExpectedExitCodesSchema,
        validationInputs: {
          type: 'array',
          maxItems: MAX_TERMINAL_VALIDATION_INPUTS,
          items: { type: 'string', minLength: 1, maxLength: MAX_TERMINAL_VALIDATION_PATH_LENGTH },
          description: 'For validation of workspace changes, list the local files whose contents the check relies on, such as an interpreted test script or its configuration. Paths are relative to cwd or absolute within the workspace. The agent tracks their revisions. List inputs only. This field does not pass arguments to the executable.',
        },
        validationOptionalInputs: {
          type: 'array',
          maxItems: MAX_TERMINAL_VALIDATION_INPUTS,
          items: { type: 'string', minLength: 1, maxLength: MAX_TERMINAL_VALIDATION_PATH_LENGTH },
          description: 'For validation, list local files whose absence matters or whose contents the check uses when present. The agent tracks both absence and contents. Paths are relative to cwd or absolute within the workspace. This field does not pass arguments to the executable.',
        },
        network: {
          type: 'string',
          enum: ['none', 'loopback', 'external'],
          description: 'Optional network capability. `loopback` reaches only localhost ports exposed by process.start in this same session. Direct audited read-only Kubernetes or Gitea Actions run inspection is narrowed to a read-only host-network runner with only its exact daemon-owned credential file. Other `external` calls are approval-gated and run with public network plus write access confined to the active workspace; host home and credentials stay hidden.',
        },
        actionPurpose: {
          type: 'string',
          enum: ['observe', 'mutate', 'validate', 'unblock'],
          description: 'Semantic purpose of this command. Use `observe` for inspection, baseline samples and diagnostic output that you will interpret, even when they write temporary/workspace samples; `mutate` only when the intended result is a durable user-requested product/source/data/config/test artifact; `validate` for acceptance checks whose exit status certifies the result. Each selected check must pass again with the same arguments after changes. For sampled values, validate with explicit assertions; `unblock` for dependency or environment preparation. This declaration does not weaken filesystem or approval policy.',
        },
      },
      required: ['executable', 'args', 'actionPurpose'],
    },
    async execute(input: Record<string, unknown>, context): Promise<ToolResult> {
      const unsupported = rejectUnsupportedToolInputFields(tool, input, compatibilityFields)
      if (unsupported) return unsupported
      const argsError = terminalSerializedArgsError(input) ?? terminalValidationInputsError(input)
      if (argsError) return argsError
      const normalizedInput = normalizeTerminalCommandShape(input)
      const validating = normalizedInput.actionPurpose === 'validate'
      const expectedExitContract = resolveTerminalExpectedExitCodes(normalizedInput)
      const expectedExitInputError = terminalExpectedExitCodeInputError(
        normalizedInput,
        expectedExitContract,
      )
      if (expectedExitInputError) return expectedExitInputError
      const placeholder = detectTerminalInputPlaceholder(normalizedInput)
      if (placeholder) {
        return terminalPlaceholderResult(placeholder.reason)
      }
      const executable = typeof normalizedInput.executable === 'string'
        ? normalizedInput.executable
        : ''
      if (!executable) {
        return {
          output: 'Missing terminal executable. Provide executable/args or a simple cmd/command value.',
          status: 'error',
          durationMs: 0,
          code: 'INVALID_INPUT_PERMANENT',
        }
      }
      const args = normalizeTerminalArgs(normalizedInput.args, executable)
      const clusterGuard = prepareKubernetesTargetGuard(normalizedInput, executable, args)
      if (clusterGuard && 'status' in clusterGuard) return clusterGuard
      const scriptError = await shellScriptInputError(executable, args,
        typeof normalizedInput.cwd === 'string' ? resolve(context?.cwd ?? process.cwd(), normalizedInput.cwd) : context?.cwd ?? process.cwd())
      if (scriptError) return scriptError
      const missingArgumentsExecutable = detectMissingTerminalArguments(executable, args)
      if (missingArgumentsExecutable) {
        return terminalMissingArgumentsResult(missingArgumentsExecutable)
      }
      const shellControl = detectDirectArgvShellControl(executable, args)
      if (shellControl) {
        return terminalShellControlResult(shellControl)
      }
      if (
        isTrustedTeaExecutable(executable)
        && isTeaActionsRunMetadataSurface(args)
        && !isReadOnlyTeaActionsCommand(args)
      ) {
        return {
          output: 'This Gitea Actions metadata query is outside the credential-safe read-only contract. Use a local workspace remote alias such as `origin`, never a URL: `tea actions runs list --remote <alias> --limit 20 --output json` or `tea actions runs view <positive-id> --remote <same-alias> --output json`. Repository/login overrides, --jobs/action-log surfaces, management/debug flags, and non-JSON output are unavailable.',
          status: 'error',
          durationMs: 0,
          code: 'GITEA_ACTIONS_READ_CONTRACT_PERMANENT',
        }
      }
      const timeoutMs = resolveTerminalTimeoutMs(normalizedInput)

      const start = Date.now()
      let executionPosture = buildTerminalExecutionPosture(process.cwd())
      let localLaunchFailed = false
      try {
        throwIfAborted(context?.signal, `Command ${executable} aborted`)
        const cwdResolution = await resolveTerminalCwd(normalizedInput.cwd, context?.cwd)
        if (cwdResolution.error) {
          return {
            output: cwdResolution.error.output,
            status: 'error',
            durationMs: Date.now() - start,
            code: cwdResolution.error.code,
          }
        }
        const cwdBoundary = normalizeOptionalCwd(normalizedInput.cwd)
          ? 'tool_specific'
          : context?.cwd
            ? 'session_cwd'
            : 'process_cwd'
        executionPosture = buildTerminalExecutionPosture(
          cwdResolution.cwd ?? process.cwd(),
          cwdBoundary,
        )
        const strictWorkspaceRoot = context?.workspaceRoot?.trim() || undefined
        const managedLoopbackRequested = requestsManagedLoopback(normalizedInput)
        const externalNetworkRequested = requestsExternalNetwork(normalizedInput)
        if (managedLoopbackRequested && externalNetworkRequested) {
          return {
            output: 'Choose exactly one terminal network capability: loopback or external.',
            status: 'error',
            durationMs: Date.now() - start,
            code: 'INVALID_INPUT_PERMANENT',
          }
        }
        const managedLoopbackConnections = managedLoopbackRequested && strictWorkspaceRoot
          ? options.getManagedLoopbackConnections?.(
              context?.sessionId,
              context?.workspaceRoot,
            ) ?? []
          : []
        if (managedLoopbackRequested && strictWorkspaceRoot && managedLoopbackConnections.length === 0) {
          return {
            output: 'No running localhost service with managed loopback ports is available to this session or strict workspace. Start one with process.start network { mode: loopback, ports: [...] } first.',
            status: 'error',
            durationMs: Date.now() - start,
            code: 'MANAGED_LOOPBACK_UNAVAILABLE_PERMANENT',
          }
        }
        const readOnlyNetworkCapability = strictWorkspaceRoot
          ? resolveReadOnlyNetworkTerminalCapability(normalizedInput)
          : undefined
        const readOnlyNetworkCommand = readOnlyNetworkCapability !== undefined
        const workspaceWriteAuthorized = Boolean(
          context?.delegatedAgentPolicy
          && context.delegatedAgentPolicy.autonomy !== AutonomyLevel.ReadOnly,
        )
        const effectiveRunner = strictWorkspaceRoot
          ? readOnlyNetworkCommand
            ? options.strictReadOnlyNetworkRunner
            : externalNetworkRequested
              ? options.strictWorkspaceNetworkWriteRunner
              : managedLoopbackRequested
                ? options.strictWorkspaceRunner
                : workspaceWriteAuthorized
                  ? options.strictWorkspaceWriteRunner
                  : options.strictWorkspaceRunner
          : options.runner
        const workspaceReadOnlyExpected = !(
          (externalNetworkRequested && !readOnlyNetworkCommand)
          || (
            workspaceWriteAuthorized
            && !readOnlyNetworkCommand
            && !managedLoopbackRequested
          )
        )
        const effectiveCwdBoundary = strictWorkspaceRoot
          ? 'strict_workspace'
          : cwdBoundary
        if (strictWorkspaceRoot && !effectiveRunner) {
          return {
            output: 'Strict workspace terminal execution requires an active read-only workspace sandbox, but no supported sandbox runner is available on this host.',
            status: 'error',
            durationMs: Date.now() - start,
            code: 'SANDBOX_UNAVAILABLE',
            executionPosture: {
              sandbox: {
                requested: true,
                active: false,
                mode: 'host',
                fallbackReason: 'No strict-workspace terminal runner is configured.',
              },
              filesystem: {
                cwd: cwdResolution.cwd ?? strictWorkspaceRoot,
                boundary: effectiveCwdBoundary,
                isolated: false,
                readOnly: false,
                note: 'The command was not executed on the host.',
              },
              network: { isolated: false, mode: 'host' },
            },
          }
        }
        if (effectiveRunner) {
          const runSpec: TerminalRunSpec = {
            executable,
            args,
            cwd: cwdResolution.cwd,
            ...(strictWorkspaceRoot ? { workspaceRoot: strictWorkspaceRoot } : {}),
            timeoutMs,
            signal: context?.signal,
            cwdBoundary: effectiveCwdBoundary,
            ...(readOnlyNetworkCapability ? { capability: readOnlyNetworkCapability } : {}),
            ...(strictWorkspaceRoot && externalNetworkRequested && !readOnlyNetworkCommand
              ? { capability: 'workspace-network-write' as const }
              : {}),
            ...(strictWorkspaceRoot && managedLoopbackRequested ? {
              capability: 'managed-loopback' as const,
              managedLoopbackConnections,
            } : {}),
          }
          const sandboxMismatch = (posture: ToolExecutionPosture): boolean => Boolean(strictWorkspaceRoot && (
            !posture.sandbox.active || !posture.filesystem.isolated
            || posture.filesystem.readOnly !== workspaceReadOnlyExpected
            || (!readOnlyNetworkCommand && !externalNetworkRequested && !posture.network.isolated)
            || ((readOnlyNetworkCommand || externalNetworkRequested) && posture.network.mode !== 'host')
          ))
          if (clusterGuard) {
            const blocked = await verifyKubernetesTarget(clusterGuard, async (probeArgs, probeTimeout) => {
              const probe = await effectiveRunner.run({ ...runSpec, args: probeArgs, timeoutMs: probeTimeout })
              return sandboxMismatch(probe.executionPosture) ? { ...probe, status: 'error', code: 'SANDBOX_UNAVAILABLE' } : probe
            }, timeoutMs)
            if (blocked) return blocked
            throwIfAborted(context?.signal, 'Cluster command canceled after identity verification')
            runSpec.timeoutMs = Math.max(1, timeoutMs - (Date.now() - start))
            if (Date.now() - start >= timeoutMs) return { status: 'error', code: 'TIMEOUT_TRANSIENT', output: 'Identity verification consumed the execution deadline; requested command was not executed.', durationMs: Date.now() - start }
          }
          const runResult = await effectiveRunner.run(runSpec)
          if (sandboxMismatch(runResult.executionPosture)) {
            return {
              output: formatTerminalOutput(runResult.stderr.trim())
                || 'Strict workspace terminal sandbox did not become active; the command was not run on the host.',
              status: 'error',
              durationMs: runResult.durationMs,
              code: runResult.code ?? 'SANDBOX_UNAVAILABLE',
              executionPosture: runResult.executionPosture,
            }
          }
          const timedOut = isTerminalTimeoutCode(runResult.code)
          const acceptedTimeoutOutcome = timedOut
            ? acceptedTerminalTimeoutOutcome(normalizedInput, runResult.stdout)
            : null
          const resumeHint = readOnlyNetworkCapability === 'kubectl-readonly'
            ? 'run a narrower direct kubectl query with --field-selector, -l, -o jsonpath, or --tail; shell wrappers and pipelines are blocked in ReadOnly autonomy'
            : readOnlyNetworkCapability === 'gitea-actions-readonly'
              ? 'run tea actions runs list with a smaller --limit or view one exact numeric run id using the same local --remote alias (never a URL); --jobs/action-log surfaces, repository/login overrides, and management commands are blocked in ReadOnly autonomy'
              : undefined
          const output = acceptedTimeoutOutcome
            ? formatTerminalOutput(acceptedTimeoutOutput(runResult.stdout, timeoutMs, acceptedTimeoutOutcome), '', resumeHint)
            : formatTerminalOutput(runResult.stdout, runResult.stderr, resumeHint)
          if (
            acceptedTimeoutOutcome
          ) {
            return {
              output,
              status: 'success',
              durationMs: runResult.durationMs,
              metadata: acceptedTimeoutMetadata(
                timeoutMs,
                acceptedTimeoutOutcome,
                runResult.stdout,
              ),
              executionPosture: runResult.executionPosture,
            }
          }
          if (
            runResult.status === 'success'
            && hidesShellChildLaunchFailure(executable, runResult.stderr)
          ) {
            return {
              output,
              status: 'error',
              durationMs: runResult.durationMs,
              code: 'SHELL_CHILD_FAILURE_PERMANENT',
              ...(validating ? { metadata: { terminalCheckUnconfirmed: true } } : {}),
              executionPosture: runResult.executionPosture,
            }
          }
          if (!timedOut && runResult.exitCode === null) {
            return terminalUnconfirmedExitResult(decorateSandboxRestrictionFailure(output, runResult), runResult)
          }
          if (expectedExitContract.explicit) {
            if (!isOrdinaryTerminalRunnerExit(runResult)) {
              if (!timedOut && runResult.status === 'success') {
                return terminalUnconfirmedExitResult(output, runResult)
              }
            } else {
              return terminalExitContractResult({
                output,
                exitCode: runResult.exitCode,
                expectedExitCodes: expectedExitContract.codes,
                durationMs: runResult.durationMs,
                executionPosture: runResult.executionPosture,
              })
            }
          }
          return {
            output: decorateSandboxRestrictionFailure(output, runResult),
            status: runResult.status,
            durationMs: runResult.durationMs,
            ...(runResult.code ? { code: runResult.code } : {}),
            ...(timedOut
              ? { metadata: { timedOut: true } }
              : validating && isOrdinaryTerminalRunnerExit(runResult)
                ? { metadata: { exitCode: runResult.exitCode } }
                : validating && runResult.code === 'EXECUTABLE_NOT_FOUND_PERMANENT'
                  ? { metadata: { terminalCheckUnconfirmed: true } }
                  : {}),
            executionPosture: runResult.executionPosture,
          }
        }
        if (clusterGuard) {
          const blocked = await verifyKubernetesTarget(clusterGuard, (probeArgs, probeTimeout) => runLocalTerminalProcess({ executable, args: probeArgs, cwd: cwdResolution.cwd, timeoutMs: probeTimeout, signal: context?.signal }), timeoutMs)
          if (blocked) return blocked
          throwIfAborted(context?.signal, 'Cluster command canceled after identity verification')
          if (Date.now() - start >= timeoutMs) return { status: 'error', code: 'TIMEOUT_TRANSIENT', output: 'Identity verification consumed the execution deadline; requested command was not executed.', durationMs: Date.now() - start }
        }
        const runResult = await runLocalTerminalProcess({
          executable,
          args,
          cwd: cwdResolution.cwd,
          timeoutMs: clusterGuard ? Math.max(1, timeoutMs - (Date.now() - start)) : timeoutMs,
          signal: context?.signal,
        }).catch(error => {
          localLaunchFailed = true
          throw error
        })
        const output = formatTerminalOutput(runResult.stdout, runResult.stderr, undefined, runResult.producedBytes)
        if (runResult.timedOut) {
          const acceptedTimeoutOutcome = acceptedTerminalTimeoutOutcome(
            normalizedInput,
            runResult.stdout,
          )
          if (acceptedTimeoutOutcome) {
            return {
              output: formatTerminalOutput(acceptedTimeoutOutput(
                runResult.stdout,
                timeoutMs,
                acceptedTimeoutOutcome,
              ), '', 'run a more specific command', runResult.producedBytes),
              status: 'success',
              durationMs: runResult.durationMs,
              metadata: acceptedTimeoutMetadata(
                timeoutMs,
                acceptedTimeoutOutcome,
                runResult.stdout,
              ),
              executionPosture,
            }
          }
          return {
            output: output || `Command ${executable} timed out after ${timeoutMs}ms`,
            status: 'error',
            durationMs: runResult.durationMs,
            code: 'TIMEOUT_TRANSIENT',
            metadata: { timedOut: true },
            executionPosture,
          }
        }
        if (hidesShellChildLaunchFailure(executable, runResult.stderr)) {
          return {
            output,
            status: 'error',
            durationMs: runResult.durationMs,
            code: 'SHELL_CHILD_FAILURE_PERMANENT',
            ...(validating ? { metadata: { terminalCheckUnconfirmed: true } } : {}),
            executionPosture,
          }
        }
        if (runResult.exitCode === null) {
          return terminalUnconfirmedExitResult(output, {
            durationMs: runResult.durationMs,
            executionPosture,
            exitCode: runResult.exitCode,
            exitSignal: runResult.termSignal ?? undefined,
          })
        }
        if (expectedExitContract.explicit) {
          return terminalExitContractResult({
            output,
            exitCode: runResult.exitCode,
            expectedExitCodes: expectedExitContract.codes,
            durationMs: runResult.durationMs,
            executionPosture,
          })
        }
        if (runResult.exitCode !== 0) {
          const resolution = describeExecutableResolution(
            executable,
            resolveExecutableOnHost(executable, { cwd: cwdResolution.cwd, env: scrubChildEnv(process.env) }),
          )
          const failure = output
            || `Command ${executable} exited with code ${runResult.exitCode}`
          return {
            output: resolution ? `${failure}
${resolution}` : failure,
            status: 'error',
            durationMs: runResult.durationMs,
            code: 'EXIT_NONZERO_PERMANENT',
            metadata: { exitCode: runResult.exitCode },
            executionPosture,
          }
        }
        return {
          output,
          status: 'success',
          durationMs: runResult.durationMs,
          ...(validating ? { metadata: { exitCode: runResult.exitCode } } : {}),
          executionPosture,
        }
      } catch (err: unknown) {
        if (isAbortError(err) || context?.signal?.aborted) {
          throw getAbortError(context?.signal, `Command ${executable} aborted`)
        }
        const e = err as { stderr?: string; message?: string; code?: string | number; killed?: boolean }
        const code = e.killed
          ? 'TIMEOUT_TRANSIENT'
          : e.code === 'ENOENT'
            ? 'ENOENT_PERMANENT'
            : e.code === 'EACCES' || e.code === 'EPERM'
              ? 'EACCES_PERMANENT'
              : 'EXIT_NONZERO_PERMANENT'
        const output = formatTerminalOutput(e.stderr ?? e.message ?? String(err))
        return {
          output,
          status: 'error',
          durationMs: Date.now() - start,
          code,
          ...(e.killed
            ? { metadata: { timedOut: true } }
            : validating && localLaunchFailed ? { metadata: { terminalCheckUnconfirmed: true } } : {}),
          executionPosture,
        }
      }
    },
  }
  return tool
}
