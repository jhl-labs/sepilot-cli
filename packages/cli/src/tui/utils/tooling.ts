import { diffLines } from 'diff'
import type { ToolCallState } from '../types.js'
import { detectCliLocale, type CliLocale } from '../../utils/locale.js'

type StoredToolStatus = 'pending' | 'approved' | 'denied' | 'executing'

export interface DiffLine {
  prefix: '+' | '-' | ' '
  value: string
}

function splitPreservingLastLine(value: string): string[] {
  if (!value) return ['']
  const lines = value.split('\n')
  if (value.endsWith('\n')) {
    return lines.slice(0, -1)
  }
  return lines
}

export function previewTextLines(value: string): string[] {
  return splitPreservingLastLine(value)
}

export function truncatePreviewItems<T>(
  items: T[],
  maxItems: number,
): {
  visible: T[]
  omitted: number
} {
  if (maxItems <= 0) {
    return {
      visible: [],
      omitted: items.length,
    }
  }

  if (items.length <= maxItems) {
    return {
      visible: items,
      omitted: 0,
    }
  }

  const visibleCount = Math.max(0, maxItems - 1)
  return {
    visible: items.slice(0, visibleCount),
    omitted: items.length - visibleCount,
  }
}

export function formatToolInput(input?: Record<string, unknown>): string {
  return JSON.stringify(input ?? {}, null, 2)
}

export function toolDisplayName(name: string): string {
  const labels: Record<string, string> = {
    'fs.read': 'Read',
    'fs.write': 'Write',
    'fs.edit': 'Edit',
    'fs.append': 'Append to',
    'fs.list': 'List files',
    'fs.glob': 'Find files',
    'fs.search': 'Search contents',
    'apply_patch': 'Apply patch',
    'git.status': 'Git status',
    'git.diff': 'Review changes',
    'terminal.run': 'Run',
    'workspace.prepare': 'Prepare workspace',
    'process.list': 'Inspect processes',
    'process.start': 'Start process',
    'process.sessions': 'List managed processes',
    'process.read': 'Read process log',
    webfetch: 'Fetch page',
    'web.search': 'Search web',
    'web.fetch': 'Fetch page',
  }
  return labels[name] ?? name
}

function clipToolSummary(value: string): string {
  const line = value.replace(/\s+/gu, ' ').trim()
  return line.length > 120 ? `${line.slice(0, 119)}…` : line
}

export function summarizeToolInput(
  input?: Record<string, unknown>,
  toolName?: string,
): string {
  if (toolName === 'apply_patch' && typeof input?.patch === 'string') {
    const paths = [...new Set([...input.patch.matchAll(/^\*\*\* (?:Add|Update|Delete) File: (.+)\r?$/gmu)]
      .map((match) => match[1]!.trim()))]
    if (paths.length > 0) return clipToolSummary(`${paths.length} ${paths.length === 1 ? 'file' : 'files'} · ${paths.slice(0, 3).join(', ')}${paths.length > 3 ? ', …' : ''}`)
  }
  if (toolName === 'process.list' && typeof input?.port === 'number') return `TCP port ${input.port}`
  if (toolName === 'process.start') {
    const network = input?.network
    const ports = network && typeof network === 'object' && 'mode' in network && network.mode === 'loopback'
      && 'ports' in network && Array.isArray(network.ports)
      ? network.ports.filter(port => typeof port === 'number') : []
    const lifetime = input?.lifetime ?? (input?.ttlMs === 0 ? 'session' : undefined)
    return clipToolSummary([
      input?.reuseId ? 'reuse existing server' : null,
      ports.length > 0 ? `managed localhost ${ports.join(', ')}` : 'no managed localhost',
      lifetime === 'session' ? 'session lifetime' : null,
      `$ ${compactTerminalCommandLabel(input ?? {})}`,
    ].filter(Boolean).join(' · '))
  }
  if (toolName === 'process.read' && typeof input?.id === 'string') {
    return clipToolSummary(`session ${input.id}`)
  }
  if (toolName === 'terminal.run') {
    const summary = `$ ${compactTerminalCommandLabel(input ?? {})}`
    return summary.length > 120
      ? `${summary.slice(0, 119)}…`
      : summary
  }

  const path = typeof input?.path === 'string' ? input.path : ''
  if (path && toolName === 'fs.read') {
    const offset = typeof input?.offset === 'number'
      && Number.isInteger(input.offset)
      && input.offset > 0
      ? input.offset
      : null
    const limit = typeof input?.limit === 'number'
      && Number.isInteger(input.limit)
      && input.limit > 0
      ? input.limit
      : null
    if (offset !== null && limit !== null) {
      return `file ${path} lines ${offset}-${offset + limit - 1}`
    }
    if (offset !== null) {
      return `file ${path} from line ${offset}`
    }
  }
  if (path && toolName?.startsWith('fs.')) {
    return `file ${path}`
  }

  if (toolName === 'fs.list' || toolName === 'fs.glob' || toolName === 'fs.search') {
    return clipToolSummary([
      typeof input?.query === 'string' ? input.query : null,
      typeof input?.pattern === 'string' ? input.pattern : null,
      typeof input?.cwd === 'string' ? `in ${input.cwd}` : 'in current folder',
      input?.hidden === true ? 'including hidden files' : null,
      typeof input?.glob === 'string' ? `files ${input.glob}` : null,
    ].filter(Boolean).join(' · '))
  }

  if (!input || Object.keys(input).length === 0) return ''
  const fields = ['path', 'pattern', 'query', 'cwd', 'url', 'target', 'name']
    .flatMap((key) => typeof input[key] === 'string' ? [`${key}: ${input[key]}`] : [])
  if (fields.length > 0) return clipToolSummary(fields.join(' · '))
  const count = Object.keys(input).length
  return `${count} parameter${count === 1 ? '' : 's'} · Ctrl+O details`
}

export function toolFilePath(
  input?: Record<string, unknown>,
  toolName?: string,
): string | null {
  if (!toolName?.startsWith('fs.')) return null
  const path = input?.path
  return typeof path === 'string' && path.trim() ? path : null
}

function shouldExpandTool(name: string, status: ToolCallState['status']): boolean {
  return name === 'fs.edit'
    || name === 'fs.write'
    || name === 'terminal.run'
    || status === 'pending'
    || status === 'error'
}

export function buildStoredToolCallState(options: {
  id: string
  name: string
  input?: Record<string, unknown>
  status: ToolCallState['status']
  output?: string
  meta?: string
  approvalRequestId?: string
  approvalState?: ToolCallState['approvalState']
  resumeAvailable?: boolean
  editDiff?: string
}): ToolCallState {
  const input = options.input ?? {}
  return {
    id: options.id,
    name: options.name,
    arguments: formatToolInput(input),
    input,
    status: options.status,
    output: options.output,
    meta: options.meta,
    collapsed: !shouldExpandTool(options.name, options.status),
    approvalRequestId: options.approvalRequestId,
    approvalState: options.approvalState,
    resumeAvailable: options.resumeAvailable,
    editDiff: options.editDiff,
  }
}

export function mapStoredToolStatus(
  status: StoredToolStatus,
): ToolCallState['status'] {
  switch (status) {
    case 'pending':
      return 'pending'
    case 'denied':
      return 'error'
    default:
      return 'running'
  }
}

export function toolMetaFromStoredStatus(
  status: StoredToolStatus,
): string {
  switch (status) {
    case 'pending':
      return 'Awaiting approval'
    case 'approved':
      return 'Approved for execution'
    case 'denied':
      return 'Denied by policy'
    case 'executing':
      return 'Running now'
  }
}

export function splitTerminalOutput(output?: string): {
  stdout: string
  stderr: string
} {
  if (!output) {
    return { stdout: '', stderr: '' }
  }

  const marker = '\n[stderr]\n'
  const markerIndex = output.indexOf(marker)
  if (markerIndex === -1) {
    return { stdout: output, stderr: '' }
  }

  return {
    stdout: output.slice(0, markerIndex),
    stderr: output.slice(markerIndex + marker.length),
  }
}

const SHELL_WRAPPER_NAMES = new Set(['bash', 'sh', 'zsh', 'dash', 'ksh'])
const QUOTED_SEGMENT_KEEP_CHARS = 16

export function compactTerminalCommandLabel(input: Record<string, unknown>): string {
  const executable = typeof input.executable === 'string' ? input.executable : ''
  const args = Array.isArray(input.args) ? input.args.map((arg) => String(arg)) : []
  const scriptIndex = args.findIndex((arg) => arg === '-c' || arg === '-lc')
  const script = SHELL_WRAPPER_NAMES.has(commandBasename(executable)) && scriptIndex >= 0
    ? args[scriptIndex + 1]
    : undefined
  const label = script ?? terminalCommandLabel(input)
  return abbreviateQuotedSegments(label.replace(/\s+/g, ' ').trim())
}

export function abbreviateQuotedSegments(text: string): string {
  return text.replace(/'[^']*'|"(?:[^"\\]|\\.)*"/g, (segment) => {
    if (segment.length <= QUOTED_SEGMENT_KEEP_CHARS + 2) return segment
    const quote = segment[0]
    return `${quote}${segment.slice(1, QUOTED_SEGMENT_KEEP_CHARS - 1).trimEnd()}…${quote}`
  })
}

export function terminalCommandLabel(input: Record<string, unknown>): string {
  const executable = typeof input.executable === 'string' ? input.executable : ''
  const args = Array.isArray(input.args)
    ? input.args.map((arg) => String(arg))
    : []
  if (!executable) {
    const command = typeof input.command === 'string' ? input.command.trim() : ''
    if (command) {
      return command
    }

    return ['unknown', ...args].join(' ').trim()
  }
  return [executable, ...normalizeCommandLabelArgs(args, executable)].join(' ').trim()
}

function commandBasename(value: string): string {
  return (value.split(/[\\/]/).pop() ?? value).toLowerCase().replace(/\.exe$/i, '')
}

export function isShellWrapperExecutable(executable: string): boolean {
  return SHELL_WRAPPER_NAMES.has(commandBasename(executable))
}

function normalizeCommandLabelArgs(args: string[], executable: string): string[] {
  if (args.length === 0) {
    return args
  }

  if (commandBasename(args[0]!) === commandBasename(executable)) {
    return args.slice(1)
  }

  if (args.length !== 1) {
    return args
  }

  const onlyArg = args[0]!.trim()
  if (!onlyArg) {
    return args
  }

  const parts = onlyArg.split(/\s+/).filter(Boolean)
  if (parts.length <= 1) {
    return args
  }

  if (commandBasename(parts[0]!) === commandBasename(executable)) {
    return parts.slice(1)
  }

  return onlyArg.startsWith('-') ? parts : args
}

export function buildDiffLines(
  previousContent: string | null | undefined,
  nextContent: string,
): DiffLine[] {
  if (previousContent === undefined) {
    return previewTextLines(nextContent).map((line) => ({
      prefix: '+',
      value: line,
    }))
  }

  return diffLines(previousContent ?? '', nextContent).flatMap((part) => {
    const prefix: DiffLine['prefix'] = part.added
      ? '+'
      : part.removed
        ? '-'
        : ' '

    return previewTextLines(part.value).map((line) => ({
      prefix,
      value: line,
    }))
  })
}

const META_SEPARATOR = ' · '

function isExecutionPostureMeta(part: string): boolean {
  return /^(?:host execution, no sandbox|[\w-]+ sandbox)(?: \(.*\))?$/.test(part)
}

export function toolExecutionPostureMeta(meta: string | undefined): string | undefined {
  return meta?.split(META_SEPARATOR).find(isExecutionPostureMeta)
}

export function rowToolMeta(meta: string | undefined, status: string): string | undefined {
  if (!meta) return undefined
  const parts = meta.split(META_SEPARATOR)
    .filter((part) => !isExecutionPostureMeta(part))
    .filter((part) => !(status === 'success' && part === 'Execution finished'))
  return parts.length > 0 ? parts.join(META_SEPARATOR) : undefined
}

export function toolFailureDiagnosis(tool: ToolCallState, locale: CliLocale = detectCliLocale()) {
  if (tool.status !== 'error') return undefined
  const code = /^\[error: ([A-Z0-9_]+)\]/u.exec(tool.output?.trimStart() ?? '')?.[1]
  if (code === 'BLOCKED_LOCALHOST_PERMANENT') {
    return {
      code,
      cause: locale === 'ko'
        ? '현재 세션에서 접근할 수 있는 관리형 localhost 포트가 없습니다.'
        : 'No managed localhost port is available to this session for this URL.',
      next: locale === 'ko'
        ? 'process.sessions에서 포트와 실행 상태를 확인하세요. 종료됐다면 process.read로 로그를 확인하세요.'
        : 'Check the exposed port and process state with process.sessions. If it exited, read its log with process.read.',
    }
  }
  if (code === 'PROCESS_REUSE_MISMATCH_PERMANENT') {
    return {
      code,
      cause: locale === 'ko'
        ? '재사용 조건과 일치하는 실행 중인 관리형 서버를 찾지 못했습니다.'
        : 'No live managed server matched the reuse request.',
      next: locale === 'ko'
        ? 'process.sessions에서 세션 ID, 작업 디렉터리, 명령·인자, 수명, 노출 포트를 대조하세요.'
        : 'Compare the session ID, working directory, command and arguments, lifetime, and exposed ports with process.sessions.',
    }
  }
  return undefined
}

export function managedProcessObservation(tool: ToolCallState, locale: CliLocale = detectCliLocale()): string | undefined {
  if (tool.status !== 'success' || (tool.name !== 'process.start' && tool.name !== 'process.read')) return undefined
  let snapshot: { status?: unknown; exitCode?: unknown; signal?: unknown } | undefined
  try {
    const result = JSON.parse(tool.output ?? '') as {
      process?: typeof snapshot
      status?: unknown
      exitCode?: unknown
      signal?: unknown
    } | null
    snapshot = tool.name === 'process.read' ? result?.process : result ?? undefined
  } catch {
  }
  if (snapshot?.status === 'exited') {
    const result = typeof snapshot.exitCode === 'number'
      ? ` (${locale === 'ko' ? '종료 코드' : 'exit code'} ${snapshot.exitCode})`
      : typeof snapshot.signal === 'string' ? ` (${snapshot.signal})` : ''
    return `${locale === 'ko' ? '프로세스 종료 확인' : 'Process exited'}${result}`
  }
  if (tool.name === 'process.start') {
    return locale === 'ko' ? '서비스 준비 미확인' : 'Service readiness unverified'
  }
  if (snapshot?.status === 'running') {
    return locale === 'ko' ? '조회 시 실행 중' : 'Running when read'
  }
  return undefined
}
