import { readFileSync } from 'node:fs'

const ROOT_TUI_VALUE_OPTIONS = ['--url', '--model', '--provider', '--session'] as const
const ROOT_TUI_BOOLEAN_OPTIONS = new Set(['--json', '--interactive', '--continue', '-c'])
const ROOT_TUI_RESUME_OPTIONS = new Set(['--resume', '-r'])
const ROOT_PROMPT_VALUE_OPTIONS = ['--prompt', '-p'] as const
const ROOT_PROMPT_CONTEXT_VALUE_OPTIONS = [
  '--url',
  '--model',
  '--provider',
  '--session',
  '--session-id',
  '--max-tokens',
  '--output-format',
  '--autonomy',
  '--permission-mode',
  '--permissionMode',
  '--allowed-tools',
  '--allowedTools',
  '--disallowed-tools',
  '--disallowedTools',
  '--max-turns',
  '--append-system-prompt',
  '--appendSystemPrompt',
  '--json-schema',
  '--jsonSchema',
  '--input-format',
  '--inputFormat',
] as const
const ROOT_PROMPT_BOOLEAN_OPTIONS = new Set(['--continue', '-c'])
const ROOT_EXIT_OPTIONS = new Set(['--help', '-h', '--version', '-V'])

export function loadCliVersion(packageJsonUrl: URL = new URL('../package.json', import.meta.url)): string {
  const fromEnv = process.env.SEPILOT_VERSION?.trim()
  if (fromEnv) return fromEnv
  try {
    const raw = readFileSync(packageJsonUrl, 'utf8')
    const parsed = JSON.parse(raw) as { version?: string }
    return parsed.version?.trim() || '0.0.0'
  } catch {
    return '0.0.0'
  }
}

function isFlagToken(token: string | undefined): boolean {
  return token !== undefined && token.startsWith('-') && token !== '-'
}

export function expandRootShortFlags(argv: string[]): string[] {
  if (argv[0] !== undefined && !isFlagToken(argv[0])) return argv
  const expanded: string[] = []
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index]!
    if (token === '--') return [...expanded, ...argv.slice(index)]
    if (/^-[cp]{2}$/.test(token) && token[1] !== token[2]) expanded.push('-c', '-p')
    else expanded.push(token)
  }
  return expanded
}

export function readRootPromptValue(argv: string[]): string | undefined {
  return parseRootPromptArgs(argv)?.prompt
}

export function readRootResumeSession(argv: string[]): string | undefined {
  return parseRootPromptArgs(argv)?.resumeSession
}

const ROOT_PROMPT_RESUME_OPTIONS = new Set(['--resume', '-r'])

const CLAUDE_COMPAT_ACCEPTED_FLAGS = new Set([
  '--verbose',
  '--debug',
  '--include-partial-messages',
])

const CLAUDE_COMPAT_UNSUPPORTED_FLAGS: Record<string, { takesValue: boolean; instead: string }> = {
  '--dangerously-skip-permissions': { takesValue: false, instead: 'pass --autonomy autonomous to run without approvals' },
  '--system-prompt': { takesValue: true, instead: 'use --append-system-prompt; the daemon keeps its own system prompt (safety and tool rules)' },
  '--mcp-config': { takesValue: true, instead: 'import the servers once with sepilot mcp import <file>' },
  '--strict-mcp-config': { takesValue: false, instead: 'manage enabled servers with sepilot mcp enable/disable' },
  '--add-dir': { takesValue: true, instead: 'run from the workspace directory; extra directories are governed by policies.yaml' },
  '--settings': { takesValue: true, instead: 'use the daemon config.yaml and policies.yaml (see sepilot config)' },
  '--fallback-model': { takesValue: true, instead: 'configure provider fallback in the daemon config' },
  '--permission-prompt-tool': { takesValue: true, instead: 'answer approvals with sepilot approve/deny (printed on stderr)' },
  '--no-session-persistence': { takesValue: false, instead: 'sessions are always stored by the daemon; remove one with sepilot sessions delete <id>' },
  '--agents': { takesValue: true, instead: 'define agents as .claude/agents/*.md (or sepilot agents) so the daemon applies their tool limits' },
  '--setting-sources': { takesValue: true, instead: 'sepilot reads its own config.yaml and policies.yaml; import Claude settings with sepilot hooks|permissions import-claude' },
  '--replay-user-messages': { takesValue: false, instead: 'stream-json input turns are not echoed back; read them from your own input' },
}

export function readClaudeCompatFlags(argv: string[]): { verbose: boolean; debug: boolean; unsupported: Array<{ flag: string; instead: string }> } {
  const unsupported: Array<{ flag: string; instead: string }> = []
  for (const token of argv) {
    const flag = token.split('=')[0]!
    const entry = CLAUDE_COMPAT_UNSUPPORTED_FLAGS[flag]
    if (entry && !unsupported.some((item) => item.flag === flag)) unsupported.push({ flag, instead: entry.instead })
  }
  return { verbose: argv.includes('--verbose'), debug: argv.includes('--debug'), unsupported }
}

export function parseRootPromptArgs(argv: string[]): { prompt?: string; resumeSession?: string } | null {
  if (argv.some((token) => ROOT_EXIT_OPTIONS.has(token))) return null
  let hasPromptOption = false
  let sawPromptOnlyFlag = false
  let prompt: string | undefined
  let positional: string | undefined
  let resumeSession: string | undefined
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index]!
    const next = argv[index + 1]
    if (ROOT_PROMPT_VALUE_OPTIONS.includes(token as (typeof ROOT_PROMPT_VALUE_OPTIONS)[number])) {
      hasPromptOption = true
      if (next !== undefined && !isFlagToken(next)) {
        prompt = next
        index += 1
      }
      continue
    }
    const inlinePrompt = ROOT_PROMPT_VALUE_OPTIONS.find((flag) => token.startsWith(`${flag}=`))
    if (inlinePrompt) {
      hasPromptOption = true
      prompt = token.slice(inlinePrompt.length + 1)
      continue
    }
    if (ROOT_PROMPT_RESUME_OPTIONS.has(token)) {
      if (next !== undefined && !isFlagToken(next)) {
        resumeSession = next
        index += 1
      }
      continue
    }
    if (token.startsWith('--resume=')) {
      resumeSession = token.slice('--resume='.length)
      continue
    }
    if (ROOT_PROMPT_CONTEXT_VALUE_OPTIONS.includes(token as (typeof ROOT_PROMPT_CONTEXT_VALUE_OPTIONS)[number])) {
      index += 1
      continue
    }
    if (ROOT_PROMPT_CONTEXT_VALUE_OPTIONS.some((flag) => token.startsWith(`${flag}=`))) continue
    if (ROOT_PROMPT_BOOLEAN_OPTIONS.has(token)) {
      sawPromptOnlyFlag = true
      continue
    }
    if (ROOT_TUI_BOOLEAN_OPTIONS.has(token)) continue
    if (CLAUDE_COMPAT_ACCEPTED_FLAGS.has(token)) continue
    const compat = CLAUDE_COMPAT_UNSUPPORTED_FLAGS[token.split('=')[0]!]
    if (compat) {
      if (compat.takesValue && !token.includes('=') && next !== undefined && !isFlagToken(next)) index += 1
      continue
    }
    if ((hasPromptOption || sawPromptOnlyFlag) && !isFlagToken(token) && prompt === undefined && positional === undefined) {
      positional = token
      continue
    }
    return null
  }
  if (!hasPromptOption) return null
  const resolvedPrompt = prompt ?? positional
  return {
    ...(resolvedPrompt !== undefined ? { prompt: resolvedPrompt } : {}),
    ...(resumeSession !== undefined ? { resumeSession } : {}),
  }
}

export function readOptionValue(argv: string[], flag: string): string | undefined {
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index]
    if (token === flag) return argv[index + 1]
    if (token.startsWith(`${flag}=`)) return token.slice(flag.length + 1)
  }

  return undefined
}

export function readRepeatedOptionValues(argv: string[], flags: readonly string[]): string[] {
  const values: string[] = []
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index]
    for (const flag of flags) {
      if (token === flag && argv[index + 1] !== undefined) values.push(argv[index + 1]!)
      else if (token.startsWith(`${flag}=`)) values.push(token.slice(flag.length + 1))
    }
  }
  return values
}

export function shouldLaunchTui(argv: string[]): boolean {
  if (argv.some((token) => ROOT_EXIT_OPTIONS.has(token))) return false

  let skipNextValue = false
  let sawInitialPrompt = false

  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index]!
    const next = argv[index + 1]
    if (skipNextValue) {
      skipNextValue = false
      continue
    }

    if (ROOT_TUI_VALUE_OPTIONS.includes(token as (typeof ROOT_TUI_VALUE_OPTIONS)[number])) {
      skipNextValue = true
      continue
    }

    if (ROOT_TUI_VALUE_OPTIONS.some((flag) => token.startsWith(`${flag}=`))) {
      continue
    }

    if (ROOT_TUI_BOOLEAN_OPTIONS.has(token)) {
      continue
    }

    if (ROOT_TUI_RESUME_OPTIONS.has(token)) {
      skipNextValue = next !== undefined && !isFlagToken(next)
      continue
    }

    if (token.startsWith('--resume=')) continue

    if (isInitialPromptToken(token) && !sawInitialPrompt) {
      sawInitialPrompt = true
      continue
    }

    return false
  }

  return true
}

function isInitialPromptToken(token: string): boolean {
  return !isFlagToken(token) && /\s/.test(token.trim()) && token.trim().length > 0
}

export function nonInteractiveHint(options: { sessionId?: string; initialPrompt?: string }): string {
  const session = options.sessionId ? ` -r ${options.sessionId}` : ''
  const question = options.initialPrompt ? shellQuote(options.initialPrompt) : "'<question>'"
  return `For piped or scripted use, run: sepilot -p ${question}${session} (piped input is added to the question)`
}

function shellQuote(text: string): string {
  return /^[\w./:@%+,-]+$/.test(text) ? text : `'${text.replace(/'/g, `'\\''`)}'`
}

export function readTuiInitialPrompt(argv: string[]): string | undefined {
  if (!shouldLaunchTui(argv)) return undefined
  return argv.find(isInitialPromptToken)?.trim()
}

export function readTuiSessionArgs(argv: string[]): { sessionId?: string; resume: boolean } {
  let sessionId = readOptionValue(argv, '--session')
  let resume = false
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index]!
    const next = argv[index + 1]
    if (token === '--continue' || token === '-c') resume = true
    else if (token.startsWith('--resume=')) sessionId ??= token.slice('--resume='.length)
    else if (ROOT_TUI_RESUME_OPTIONS.has(token)) {
      if (next !== undefined && !isFlagToken(next)) {
        sessionId ??= next
        index += 1
      } else {
        resume = true
      }
    }
  }
  return { ...(sessionId ? { sessionId } : {}), resume: sessionId ? false : resume }
}

export function shouldRunRootPrompt(argv: string[]): boolean {
  return parseRootPromptArgs(argv) !== null
}
