import chalk from 'chalk'
import { resolveComposerAttachments } from '../tui/next/runtime/composer-attachments.js'
import { uploadAttachments } from '../utils/upload-attachments.js'
import { resolveModelRef } from '../utils/model-ref.js'
import { writeFile } from 'node:fs/promises'
import { extname } from 'node:path'
import {
  getPersonaPanelPreset,
  selectedChatSkillRefs,
  type DaemonChatBackgroundListResult,
  type DaemonChatBackgroundStartResult,
  type DaemonChatBackgroundStatusResult,
  PLAN_AGENT_ID,
} from '@sepilotd/api-client'
import { DaemonClient } from '../client/http.js'
import { ensureDaemon } from '../client/ensure-daemon.js'
import { DEFAULT_CLI_AGENT_MODE, buildCliChatOptions, parsePositiveIntegerCliOption } from '../chat-options.js'
import { output, getOutputFormat, exitWithError } from '../output/formatter.js'
import { claudeResultAliases, resultSubtype } from '../output/claude-result.js'
import { formatChatStreamFailure } from '../utils/chat-stream-error.js'
import {
  createCliPendingDecisionTracker,
  formatPendingDecisionAbortReason,
  formatPendingDecisionWaitNotice,
} from '../utils/pending-decision.js'
import {
  createAnswerOnlyCliChatStreamPrinter,
  createInteractiveCliChatStreamPrinter,
} from '../utils/chat-stream-printer.js'
import { apiErrorFields, printApiError, printStreamError } from '../utils/error-message.js'
import { composeHangul, stripBracketedPasteDelimiters } from '../tui/utils/hangul.js'
import { detectCliLocale } from '../utils/locale.js'
import {
  forwardDaemonStreamWithResumeRecovery,
  isTerminalCliDaemonChatEvent,
} from '../utils/stream-resume.js'
import { DEFAULT_CLI_STREAM_IDLE_MS, resolveCliStreamIdleMs } from '../utils/stream-idle.js'
import {
  openChatStreamWithConnectTimeout,
  resolveCliStreamConnectMs,
} from '../utils/stream-connect.js'
import { resolveCliSyncChatTimeoutMs } from '../utils/sync-chat-timeout.js'
import { isUnsuccessfulAgentResult } from '../utils/run-outcome.js'
import { runStructuredAsk } from './structured-ask.js'
import { validateAskOptionsBeforeDaemon } from './ask-preflight.js'
import { resolveSessionRef } from './session-ref.js'
import { combinePromptWithStdin, readPipedStdin, resolveStdinWaitMs } from '../utils/piped-stdin.js'
import { readStreamJsonUserMessages } from './stream-json-input.js'
import { parsePermissionMode, parseToolList, pickContinueSession, resolveHeadlessToolNames } from './headless-flags.js'
import { randomUUID } from 'node:crypto'
import { watchPendingInteractions } from './ask-pending-watch.js'

export { resolveCliStreamIdleMs } from '../utils/stream-idle.js'

export type BackgroundCommandSurface = 'ask' | 'assistant'
type BackgroundJobStatus = DaemonChatBackgroundListResult['jobs'][number]['status']

const BACKGROUND_JOB_STATUSES = new Set<BackgroundJobStatus>([
  'running',
  'completed',
  'failed',
  'cancelled',
])

interface BackgroundCommandHints {
  status: string
  list: string
  save: string
  wait: string
  cancel: string
}

function backgroundCommandHints(
  jobId: string,
  surface: BackgroundCommandSurface,
): BackgroundCommandHints {
  if (surface === 'assistant') {
    return {
      status: `sepilot assistant job ${jobId}`,
      list: 'sepilot assistant jobs',
      save: `sepilot assistant job ${jobId} --output <file>`,
      wait: `sepilot assistant job ${jobId} --wait`,
      cancel: `sepilot assistant cancel ${jobId}`,
    }
  }
  return {
    status: `sepilot ask --background-status ${jobId}`,
    list: 'sepilot ask --background-list',
    save: `sepilot ask --background-status ${jobId} --output <file>`,
    wait: `sepilot ask --background-status ${jobId} --wait`,
    cancel: `sepilot ask --background-cancel ${jobId}`,
  }
}

function normalizeBackgroundJobStatus(value?: string): BackgroundJobStatus | undefined {
  const normalized = value?.trim().toLowerCase()
  if (!normalized) return undefined
  if (!BACKGROUND_JOB_STATUSES.has(normalized as BackgroundJobStatus)) {
    throw new Error(
      `--status must be one of running, completed, failed, cancelled (got: ${value})`,
    )
  }
  return normalized as BackgroundJobStatus
}

function filterBackgroundJobList(
  result: DaemonChatBackgroundListResult,
  options: {
    status?: BackgroundJobStatus
    needsAction?: boolean
    limit?: number
  },
): DaemonChatBackgroundListResult {
  let jobs = result.jobs
  if (options.status) {
    jobs = jobs.filter((job) => job.status === options.status)
  }
  if (options.needsAction) {
    jobs = jobs.filter((job) => job.status === 'running' && Boolean(job.progress?.action))
  }
  if (options.limit !== undefined) {
    jobs = jobs.slice(0, options.limit)
  }
  return { jobs }
}

const ASK_COPY = {
  en: {
    expectsCodeWarn: (path: string, ext: string, issue: string) =>
      `Warning: --output ${path} expects code (${ext}) but the response looks like ${issue}.\n`,
    agentRanToolNote: '  The agent may have run a tool instead of writing code. File saved anyway — review before running.\n',
    outputIsDir: (path: string) => `--output path is a directory: ${path}`,
    outputNotWritable: (path: string) => `--output not writable: ${path} (permission denied)`,
    outputParentMissing: (path: string) => `--output parent directory missing: ${path}`,
    usage: (surface: BackgroundCommandSurface) => surface === 'assistant'
      ? 'Usage: sepilot assistant run "request" or echo "request" | sepilot assistant run\n'
      : 'Usage: sepilot -p "question", sepilot ask "question", or echo "question" | sepilot -p\n',
    resolveFailed: (id: string, msg: string) => `Failed to resolve /${id}: ${msg}\n`,
    outputWrittenTo: (path: string) => `Output written to ${path}`,
    outputWrittenToNewline: (path: string) => `Output written to ${path}\n`,
    interactiveIgnoredBackground: (surface: BackgroundCommandSurface) => surface === 'assistant'
      ? '--interactive ignored because assistant run detaches by default; use --foreground for rich progress.\n'
      : '--interactive ignored because --background runs detached.\n',
    interactiveIgnoredOutput: (path: string) =>
      `--interactive ignored because --output writes only the final answer to ${path}.\n`,
    interactiveIgnoredPipe: '--interactive ignored because stdout is not a terminal; using answer-only output.\n',
    interactiveIgnoredFormat: (format: string) =>
      `--interactive ignored because --output-format ${format} is machine-readable.\n`,
    errorPrefix: 'Error:',
    noResponse: 'No response',
    rerunHint: (session: string) => `Re-run with --session ${session} to retry.`,
    sessionHint: 'Pass --session <id> next time to make retries idempotent.',
    unknownPanelPreset: (id: string) => `Unknown panel preset: ${id}\n`,
    backgroundQueued: (jobId: string, sessionId: string, commands: BackgroundCommandHints) =>
      `Background chat queued\n  job: ${jobId}\n  session: ${sessionId}\n  check: ${commands.status}\n  list: ${commands.list}\n  save: ${commands.save}\n  cancel: ${commands.cancel}`,
    backgroundRunning: (jobId: string, sessionId: string) =>
      `Background chat running\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundWaitingApproval: (
      jobId: string,
      sessionId: string,
      toolName: string,
      preview: string | undefined,
      command: string,
      cancelCommand: string,
    ) =>
      `Background chat waiting for approval\n  job: ${jobId}\n  session: ${sessionId}\n  tool: ${toolName}${preview ? `\n  request: ${preview}` : ''}\n  run: ${command}\n  cancel: ${cancelCommand}`,
    backgroundWaitingQuestion: (
      jobId: string,
      sessionId: string,
      prompt: string | undefined,
      choices: string[] | undefined,
      command: string,
      cancelCommand: string,
    ) =>
      `Background chat waiting for an answer\n  job: ${jobId}\n  session: ${sessionId}${prompt ? `\n  question: ${prompt}` : ''}${choices?.length ? `\n  choices: ${choices.join(' · ')}` : ''}\n  run: ${command}\n  cancel: ${cancelCommand}`,
    backgroundFailed: (jobId: string, message: string) =>
      `Background chat failed (${jobId}): ${message}`,
    backgroundIncomplete: (jobId: string, sessionId: string, content: string, nextActions: string[]) =>
      `${content}\n\nBackground chat stopped incomplete (resumable)\n  job: ${jobId}\n  session: ${sessionId}${nextActions.length ? `\n  next: ${nextActions.join(' · ')}` : ''}`,
    backgroundCancelled: (jobId: string, sessionId: string) =>
      `Background chat cancelled\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundCancelAlreadyDone: (jobId: string, sessionId: string, status: string) =>
      `Background chat already ${status}\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundCompletedNoContent: (jobId: string, sessionId: string) =>
      `Background chat completed\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundListEmpty: 'No background chat jobs.',
    backgroundListHeader: 'Background chat jobs',
    backgroundListShow: (command: string) => `  show: ${command}`,
    backgroundListSave: (command: string) => `  save: ${command}`,
    backgroundListDecide: (approve: string, deny: string) => `  decide: ${approve}  OR  ${deny}`,
    backgroundListAnswer: (sessionId: string, questionId: string) =>
      `  answer: sepilot answer ${sessionId} ${questionId} <reply>`,
    backgroundListWait: (command: string) => `  wait: ${command}`,
    backgroundListCancel: (command: string) => `  cancel: ${command}`,
  },
  ko: {
    expectsCodeWarn: (path: string, ext: string, issue: string) =>
      `경고: --output ${path}은(는) 코드(${ext})를 기대하지만 응답이 ${issue}로 보입니다.\n`,
    agentRanToolNote: '  에이전트가 코드를 작성하는 대신 도구를 실행했을 수 있습니다. 파일은 그대로 저장됨 — 실행 전 검토하세요.\n',
    outputIsDir: (path: string) => `--output 경로가 디렉토리입니다: ${path}`,
    outputNotWritable: (path: string) => `--output 쓰기 불가: ${path} (권한 거부됨)`,
    outputParentMissing: (path: string) => `--output 상위 디렉토리 없음: ${path}`,
    usage: (surface: BackgroundCommandSurface) => surface === 'assistant'
      ? '사용법: sepilot assistant run "요청" 또는 echo "요청" | sepilot assistant run\n'
      : '사용법: sepilot -p "질문", sepilot ask "질문" 또는 echo "질문" | sepilot -p\n',
    resolveFailed: (id: string, msg: string) => `/${id} 해결 실패: ${msg}\n`,
    outputWrittenTo: (path: string) => `출력이 ${path}에 작성되었습니다`,
    outputWrittenToNewline: (path: string) => `출력이 ${path}에 작성되었습니다\n`,
    interactiveIgnoredBackground: (surface: BackgroundCommandSurface) => surface === 'assistant'
      ? '--interactive는 assistant run이 기본적으로 detached 실행되므로 무시됩니다. 진행 표시를 보려면 --foreground를 사용하세요.\n'
      : '--interactive는 --background가 detached로 실행되므로 무시됩니다.\n',
    interactiveIgnoredOutput: (path: string) =>
      `--interactive는 --output이 최종 답변만 ${path}에 쓰므로 무시됩니다.\n`,
    interactiveIgnoredPipe: '--interactive는 stdout이 터미널이 아니므로 무시됩니다. answer-only 출력으로 진행합니다.\n',
    interactiveIgnoredFormat: (format: string) =>
      `--interactive는 --output-format ${format}이 기계 판독 출력이므로 무시됩니다.\n`,
    errorPrefix: '오류:',
    noResponse: '응답 없음',
    rerunHint: (session: string) => `재시도하려면 --session ${session}로 다시 실행하세요.`,
    sessionHint: '재시도를 멱등하게 만들려면 다음에 --session <id>를 전달하세요.',
    unknownPanelPreset: (id: string) => `알 수 없는 패널 프리셋입니다: ${id}\n`,
    backgroundQueued: (jobId: string, sessionId: string, commands: BackgroundCommandHints) =>
      `백그라운드 채팅 작업 등록됨\n  job: ${jobId}\n  session: ${sessionId}\n  확인: ${commands.status}\n  목록: ${commands.list}\n  저장: ${commands.save}\n  취소: ${commands.cancel}`,
    backgroundRunning: (jobId: string, sessionId: string) =>
      `백그라운드 채팅 실행 중\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundWaitingApproval: (
      jobId: string,
      sessionId: string,
      toolName: string,
      preview: string | undefined,
      command: string,
      cancelCommand: string,
    ) =>
      `백그라운드 채팅이 승인을 기다리는 중\n  job: ${jobId}\n  session: ${sessionId}\n  tool: ${toolName}${preview ? `\n  요청: ${preview}` : ''}\n  실행: ${command}\n  취소: ${cancelCommand}`,
    backgroundWaitingQuestion: (
      jobId: string,
      sessionId: string,
      prompt: string | undefined,
      choices: string[] | undefined,
      command: string,
      cancelCommand: string,
    ) =>
      `백그라운드 채팅이 답변을 기다리는 중\n  job: ${jobId}\n  session: ${sessionId}${prompt ? `\n  질문: ${prompt}` : ''}${choices?.length ? `\n  선택지: ${choices.join(' · ')}` : ''}\n  실행: ${command}\n  취소: ${cancelCommand}`,
    backgroundFailed: (jobId: string, message: string) =>
      `백그라운드 채팅 실패 (${jobId}): ${message}`,
    backgroundIncomplete: (jobId: string, sessionId: string, content: string, nextActions: string[]) =>
      `${content}\n\n백그라운드 채팅이 미완료 상태로 멈췄습니다 (재개 가능)\n  job: ${jobId}\n  session: ${sessionId}${nextActions.length ? `\n  다음: ${nextActions.join(' · ')}` : ''}`,
    backgroundCancelled: (jobId: string, sessionId: string) =>
      `백그라운드 채팅 취소됨\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundCancelAlreadyDone: (jobId: string, sessionId: string, status: string) =>
      `백그라운드 채팅이 이미 ${status} 상태입니다\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundCompletedNoContent: (jobId: string, sessionId: string) =>
      `백그라운드 채팅 완료\n  job: ${jobId}\n  session: ${sessionId}`,
    backgroundListEmpty: '백그라운드 채팅 작업이 없습니다.',
    backgroundListHeader: '백그라운드 채팅 작업',
    backgroundListShow: (command: string) => `  보기: ${command}`,
    backgroundListSave: (command: string) => `  저장: ${command}`,
    backgroundListDecide: (approve: string, deny: string) => `  결정: ${approve}  OR  ${deny}`,
    backgroundListAnswer: (sessionId: string, questionId: string) =>
      `  답변: sepilot answer ${sessionId} ${questionId} <reply>`,
    backgroundListWait: (command: string) => `  대기: ${command}`,
    backgroundListCancel: (command: string) => `  취소: ${command}`,
  },
} as const

const CODE_EXTENSIONS = new Set([
  '.py', '.js', '.ts', '.tsx', '.jsx', '.go', '.rs', '.java', '.kt',
  '.rb', '.php', '.c', '.cpp', '.h', '.hpp', '.cs', '.swift', '.scala',
  '.sh', '.bash', '.zsh', '.fish', '.ps1',
  '.lua', '.pl', '.r', '.jl', '.dart', '.ex', '.exs',
])

function detectMarkdownNotCode(payload: string): string | null {
  const hasFence = /```/.test(payload)
  if (hasFence) return null
  const hasTableRow = /^\s*\|.*\|\s*$/m.test(payload)
  const hasTableSeparator = /^\s*\|?\s*[:\-]+\s*\|/m.test(payload)
  const hasHeading = /^#{1,6}\s/m.test(payload)
  if (hasTableRow && hasTableSeparator) return 'markdown table'
  if (hasHeading && !/^[a-z_]\w*\s*[=(:]/im.test(payload)) {
    return 'markdown heading without code'
  }
  return null
}

async function writeAskOutput(path: string, payload: string): Promise<void> {
  const copy = ASK_COPY[detectCliLocale()] ?? ASK_COPY.en
  const ext = extname(path).toLowerCase()
  if (CODE_EXTENSIONS.has(ext)) {
    const issue = detectMarkdownNotCode(payload)
    if (issue) {
      process.stderr.write(chalk.yellow(copy.expectsCodeWarn(path, ext, issue)))
      process.stderr.write(chalk.gray(copy.agentRanToolNote))
    }
  }
  try {
    await writeFile(path, payload, 'utf-8')
  } catch (err) {
    const code = (err as { code?: string }).code
    if (code === 'EISDIR') {
      exitWithError(copy.outputIsDir(path))
    }
    if (code === 'EACCES') {
      exitWithError(copy.outputNotWritable(path))
    }
    if (code === 'ENOENT') {
      exitWithError(copy.outputParentMissing(path))
    }
    throw err
  }
}

const ASK_SLASH_REGEX = /^\/([a-z0-9][a-z0-9-_]*)\b\s*([\s\S]*)$/i
const MODEL_STREAM_WAITING_THINKING = 'Still waiting for the model stream...'
const AGENT_PROGRESS_ACTION_PATTERN =
  /\b(?:analy[sz]e|audit|build|code|create|debug|design|develop|draft|fix|generate|implement|improve|inspect|investigate|migrate|plan|polish|refactor|repair|review|ship|test|trace|update|validate|write)\b|(?:분석|검사|검증|검토|계획|고쳐|구현|개발|개선|디버그|디자인|리뷰|만들|문서화|생성|설계|수정|작성|점검|추적|코딩|테스트)/iu
const AGENT_PROGRESS_OBJECT_PATTERN =
  /\b(?:agent|api|app|architecture|artifact|backend|bug|build|cli|client|codebase|component|database|docs?|file|files|front[- ]?end|games?|implementation|issue|layout|migration|output|package|page|plan|project|readme|repo|repository|result|screen|server|site|tests?|tool|ui|ux|web\s*(?:app|game|page|site|ui)?|website|workflow|workspace)\b|(?:agent|api|cli|ui|ux|결과|결과물|게임|계획|구현|도구|레포|레이아웃|마이그레이션|문서|백엔드|버그|빌드|사이트|산출물|서버|아키텍처|앱|에이전트|워크스페이스|웹|이슈|저장소|컴포넌트|코드베이스|클라이언트|테스트|파일|패키지|페이지|프로젝트|프론트|화면)/iu
const AGENT_PROGRESS_VISUAL_FEEDBACK_PATTERN =
  /\b(?:ui|ux|design|layout|screen|page|app|website|web\s*(?:app|page|site)?|mobile|desktop|responsive|button|text|visual)\b.{0,80}\b(?:bad|broken|ugly|off|wrong|messy|cramped|cluttered|unfinished|unpolished|overlap(?:ping)?|clipped|cut\s*off|overflow(?:ing)?|low\s*contrast|hard\s+to\s+read)\b|\b(?:bad|broken|ugly|off|wrong|messy|cramped|cluttered|unfinished|unpolished|overlap(?:ping)?|clipped|cut\s*off|overflow(?:ing)?|low\s*contrast|hard\s+to\s+read)\b.{0,80}\b(?:ui|ux|design|layout|screen|page|app|website|web\s*(?:app|page|site)?|mobile|desktop|responsive|button|text|visual)\b|(?:ui|ux|디자인|레이아웃|화면|페이지|앱|웹|모바일|데스크톱|반응형|버튼|텍스트|시각).{0,40}(?:엉망|구려|별로|깨져|깨짐|겹쳐|겹침|잘려|삐져|넘쳐|이상|안\s*맞|망가|대비가?\s*(?:낮|나쁘)|저대비|읽기\s*어려|미완성|어색)|(?:엉망|구려|별로|깨져|깨짐|겹쳐|겹침|잘려|삐져|넘쳐|이상|안\s*맞|망가|저대비|읽기\s*어려|미완성|어색).{0,40}(?:ui|ux|디자인|레이아웃|화면|페이지|앱|웹|모바일|데스크톱|반응형|버튼|텍스트|시각)/iu

export function parseAskSlashCommand(
  input: string,
): { commandId: string; args: string } | null {
  const match = input.match(ASK_SLASH_REGEX)
  if (!match) return null
  return { commandId: match[1], args: match[2].trim() }
}

export interface AskSlashResolution {
  input: string
  agent?: string
}

function isNotFoundError(err: unknown): boolean {
  if ((err as { status?: unknown } | null)?.status === 404) return true
  return err instanceof Error && /^404\b/.test(err.message)
}

export async function resolveAskSlashInput(
  client: Pick<DaemonClient, 'resolveUserCommand' | 'customCommands'>,
  slash: { commandId: string; args: string },
  input: string,
  cwd: string,
): Promise<AskSlashResolution> {
  try {
    const resolved = await client.resolveUserCommand(slash.commandId, slash.args)
    return { input: resolved.prompt, agent: resolved.agent }
  } catch (err) {
    if (!isNotFoundError(err)) throw err
    const markdownCommands = await client.customCommands({ cwd }).catch(() => [])
    if (markdownCommands.some((command) => command.id === slash.commandId)) return { input }
    throw err
  }
}

export function shouldAutoUseInteractiveAskProgress(
  input: string,
  requestedMode: string | undefined,
): boolean {
  const mode = requestedMode?.trim().toLowerCase()
  if (mode && mode !== 'auto' && mode !== 'react' && mode !== 'instant') {
    return true
  }
  if (AGENT_PROGRESS_VISUAL_FEEDBACK_PATTERN.test(input)) {
    return true
  }
  return AGENT_PROGRESS_ACTION_PATTERN.test(input)
    && AGENT_PROGRESS_OBJECT_PATTERN.test(input)
}

const FENCED_BLOCK_REGEX = /```(?:[a-zA-Z0-9_-]+)?\s*\n([\s\S]*?)\n?```/
export const DEFAULT_BACKGROUND_POLL_MS = 1500

export interface BackgroundChatStatusClient {
  backgroundChatStatus(jobId: string): Promise<DaemonChatBackgroundStatusResult>
}

interface AskCommandOptions {
  url?: string
  model?: string
  provider?: string
  persona?: string
  bot?: string
  mode?: string
  autonomy?: string
  permissionMode?: string
  resume?: string
  thinkingLevel?: string
  skill?: string[]
  maxTokens?: string | number
  panelPreset?: string
  output?: string
  session?: string
  stripFences?: boolean
  background?: boolean
  wait?: boolean
  backgroundList?: boolean
  backgroundListStatus?: string
  backgroundListNeedsAction?: boolean
  backgroundListLimit?: string | number
  backgroundStatus?: string
  backgroundAttach?: string
  backgroundCancel?: string
  pollMs?: string | number
  interactive?: boolean
  backgroundCommandSurface?: BackgroundCommandSurface
  allowedTools?: string | string[]
  disallowedTools?: string | string[]
  maxTurns?: string | number
  appendSystemPrompt?: string
  jsonSchema?: string
  inputFormat?: string
  continue?: boolean
}

export function stripCodeFences(content: string): string {
  const match = content.match(FENCED_BLOCK_REGEX)
  if (!match) return content
  return match[1].trim() + '\n'
}

export async function openChatStreamWithIdleTimeout(
  responsePromise: Promise<Response>,
  aborter: AbortController,
  timeoutMs: number,
): Promise<Response> {
  const effectiveTimeoutMs = Number.isFinite(timeoutMs) && timeoutMs > 0
    ? timeoutMs
    : DEFAULT_CLI_STREAM_IDLE_MS
  let timer: ReturnType<typeof setTimeout> | null = null
  const timeoutPromise = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      const error = new Error('stream-idle-timeout')
      aborter.abort(error)
      reject(error)
    }, effectiveTimeoutMs)
    timer.unref?.()
  })

  try {
    return await Promise.race([responsePromise, timeoutPromise])
  } finally {
    if (timer) {
      clearTimeout(timer)
    }
  }
}

export function isSubstantiveAskStreamEvent(event: unknown): boolean {
  if (!event || typeof event !== 'object') {
    return true
  }
  const candidate = event as { type?: unknown; content?: unknown; text?: unknown; state?: unknown; sessionId?: unknown }
  if (
    candidate.type === 'thinking'
    && (candidate.content === MODEL_STREAM_WAITING_THINKING || candidate.text === MODEL_STREAM_WAITING_THINKING)
  ) {
    return false
  }
  if (candidate.type === 'state_change') {
    return false
  }
  if (
    candidate.type === undefined
    && typeof candidate.sessionId === 'string'
    && Object.keys(candidate).every((key) => key === 'sessionId')
  ) {
    return false
  }
  return true
}

export function bindStreamTerminationSignals(
  aborter: AbortController,
  cancelRemoteRun?: () => void | Promise<void>,
): {
  interrupted: () => boolean
  exitCode: () => number | undefined
  waitForRemoteCancel: () => Promise<void>
  dispose: () => void
} {
  let receivedSignal: 'SIGINT' | 'SIGTERM' | undefined
  let remoteCancel = Promise.resolve()
  const onSignal = (signal: 'SIGINT' | 'SIGTERM') => {
    if (receivedSignal) return
    receivedSignal = signal
    aborter.abort(new Error(`cli-${signal.toLowerCase()}`))
    remoteCancel = Promise.resolve(cancelRemoteRun?.()).then(() => undefined, () => undefined)
  }
  const onSigint = () => onSignal('SIGINT')
  const onSigterm = () => onSignal('SIGTERM')
  process.once('SIGINT', onSigint)
  process.once('SIGTERM', onSigterm)
  return {
    interrupted: () => receivedSignal !== undefined,
    exitCode: () => receivedSignal === 'SIGINT' ? 130 : receivedSignal === 'SIGTERM' ? 143 : undefined,
    waitForRemoteCancel: () => remoteCancel,
    dispose: () => {
      process.off('SIGINT', onSigint)
      process.off('SIGTERM', onSigterm)
    },
  }
}

async function sleep(ms: number): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms))
}

export async function waitForBackgroundChat(
  client: BackgroundChatStatusClient,
  jobId: string,
  pollMs: number,
  onStatus?: (status: DaemonChatBackgroundStatusResult) => void,
): Promise<DaemonChatBackgroundStatusResult> {
  while (true) {
    const status = await client.backgroundChatStatus(jobId)
    onStatus?.(status)
    if (status.status !== 'running') return status
    await sleep(pollMs)
  }
}

export function isBackgroundUnsuccessfulStatus(
  status: DaemonChatBackgroundStatusResult,
): boolean {
  return status.status === 'failed' || status.status === 'cancelled'
}

export function emitStreamJsonRecord(record: unknown): void {
  process.stdout.write(`${JSON.stringify(record)}\n`)
}

export function isIncompleteAgentResult(content: string): boolean {
  return content.split(/\r?\n/).some((line) => line.trimStart().startsWith('INCOMPLETE:'))
}

export function daemonUnavailableResult(message: string, durationMs: number): Record<string, unknown> {
  return {
    type: 'result',
    subtype: 'error',
    durationMs,
    error: message,
    stopReason: {
      kind: 'error',
      code: 'daemon_unavailable',
      summary: message,
      resumable: false,
      nextActions: ['retry'],
    },
    ...claudeResultAliases({ failed: true, durationMs }),
  }
}

export async function flushStreamJsonRecord(record: unknown): Promise<void> {
  await new Promise<void>((resolve) => {
    const wrote = process.stdout.write(`${JSON.stringify(record)}\n`)
    if (wrote) resolve()
    else process.stdout.once('drain', resolve)
  })
}

export function emitBackgroundQueuedStreamJson(
  started: DaemonChatBackgroundStartResult,
): void {
  emitStreamJsonRecord({
    type: 'background_queued',
    jobId: started.jobId,
    sessionId: started.sessionId,
    status: started.status,
  })
}

export function emitBackgroundStatusStreamJson(
  status: DaemonChatBackgroundStatusResult,
): void {
  emitStreamJsonRecord({
    type: 'background_status',
    ...status,
  })
}

export async function emitBackgroundStreamJsonResult(
  result: DaemonChatBackgroundStartResult | DaemonChatBackgroundStatusResult,
  options: { startedAt?: number; failOnTerminalFailure?: boolean } = {},
): Promise<void> {
  const failed = options.failOnTerminalFailure
    && (result.status === 'failed' || result.status === 'cancelled')
  const durationMs = typeof options.startedAt === 'number' ? Date.now() - options.startedAt : undefined
  await flushStreamJsonRecord({
    type: 'result',
    subtype: failed ? 'error' : 'success',
    background: true,
    jobId: result.jobId,
    sessionId: result.sessionId,
    status: result.status,
    durationMs,
    messageId: 'messageId' in result ? result.messageId : undefined,
    content: 'content' in result ? result.content : undefined,
    progress: 'progress' in result ? result.progress : undefined,
    error: 'error' in result ? result.error : undefined,
    createdAt: 'createdAt' in result ? result.createdAt : undefined,
    updatedAt: 'updatedAt' in result ? result.updatedAt : undefined,
    ...claudeResultAliases({
      failed: Boolean(failed),
      content: 'content' in result ? result.content : undefined,
      sessionId: result.sessionId,
      durationMs,
    }),
  })
}

async function emitBackgroundJobListStreamJson(
  result: DaemonChatBackgroundListResult,
): Promise<void> {
  emitStreamJsonRecord({
    type: 'background_list',
    jobs: result.jobs,
  })
  await flushStreamJsonRecord({
    type: 'result',
    subtype: 'success',
    background: true,
    jobs: result.jobs,
  })
}

function truncateBackgroundDetail(text: string | undefined, limit = 180): string | undefined {
  if (!text) return undefined
  return text.length > limit ? `${text.slice(0, limit - 3).trimEnd()}...` : text
}

function truncateBackgroundChoices(choices: string[] | undefined): string[] | undefined {
  if (!choices?.length) return undefined
  return choices.slice(0, 8).map((choice) => truncateBackgroundDetail(choice, 80) ?? '')
}

function formatBackgroundActionSummary(
  status: Pick<DaemonChatBackgroundStatusResult, 'progress'>,
): string {
  const action = status.progress?.action
  if (!action) return ''
  if (action.type === 'approval') return ` action=approval:${action.requestId}`
  return ` action=question:${action.questionId}`
}

function renderBackgroundActionRequired(
  status: DaemonChatBackgroundStatusResult,
  surface: BackgroundCommandSurface,
): string | null {
  const copy = ASK_COPY[detectCliLocale()] ?? ASK_COPY.en
  const action = status.progress?.action
  if (!action) return null
  const cancel = backgroundCommandHints(status.jobId, surface).cancel
  if (action.type === 'approval') {
    const approve = `sepilot approve ${action.requestId} --session ${status.sessionId} --scope run`
    const deny = `sepilot deny ${action.requestId} --session ${status.sessionId}`
    const preview = truncateBackgroundDetail(action.preview ?? status.progress?.detail)
    return copy.backgroundWaitingApproval(
      status.jobId,
      status.sessionId,
      action.toolName,
      preview,
      `${approve}  OR  ${deny}`,
      cancel,
    )
  }
  const answer = `sepilot answer ${status.sessionId} ${action.questionId} <reply>`
  return copy.backgroundWaitingQuestion(
    status.jobId,
    status.sessionId,
    truncateBackgroundDetail(status.progress?.detail),
    truncateBackgroundChoices(action.choices),
    answer,
    cancel,
  )
}

export function createBackgroundActionNotifier(
  surface: BackgroundCommandSurface = 'ask',
): (status: DaemonChatBackgroundStatusResult) => void {
  let lastActionKey: string | undefined
  let lastProgressLabel: string | undefined
  return (status) => {
    const action = status.progress?.action
    if (!action) {
      const label = status.progress?.label?.replace(/[\r\n\x00-\x1f\x7f]/g, ' ').trim().slice(0, 160)
      if (status.status === 'running' && label && label !== lastProgressLabel) {
        lastProgressLabel = label
        process.stderr.write(chalk.gray(`  ${label}\n`))
      }
      return
    }
    const key = action.type === 'approval'
      ? `approval:${action.requestId}`
      : `question:${action.questionId}`
    if (key === lastActionKey) return
    lastActionKey = key
    const message = renderBackgroundActionRequired(status, surface)
    if (message) {
      process.stderr.write(chalk.yellow(`${message}\n`))
    }
  }
}

function renderBackgroundStatus(
  status: DaemonChatBackgroundStatusResult,
  surface: BackgroundCommandSurface,
): string {
  const copy = ASK_COPY[detectCliLocale()] ?? ASK_COPY.en
  if (status.status === 'failed') {
    if (status.stopReason?.kind === 'incomplete' && status.content?.trim()) {
      return copy.backgroundIncomplete(
        status.jobId,
        status.sessionId,
        status.content.trim(),
        status.stopReason.nextActions ?? [],
      )
    }
    return copy.backgroundFailed(status.jobId, status.error?.message ?? 'unknown error')
  }
  if (status.status === 'cancelled') {
    return copy.backgroundCancelled(status.jobId, status.sessionId)
  }
  if (status.status === 'completed') {
    return status.content?.trim()
      || copy.backgroundCompletedNoContent(status.jobId, status.sessionId)
  }
  const action = renderBackgroundActionRequired(status, surface)
  if (action) return action
  return copy.backgroundRunning(status.jobId, status.sessionId)
}

function renderBackgroundCancelStatus(
  status: DaemonChatBackgroundStatusResult,
): string {
  const copy = ASK_COPY[detectCliLocale()] ?? ASK_COPY.en
  if (status.status === 'cancelled') {
    return copy.backgroundCancelled(status.jobId, status.sessionId)
  }
  if (status.status === 'running') {
    return copy.backgroundRunning(status.jobId, status.sessionId)
  }
  return copy.backgroundCancelAlreadyDone(status.jobId, status.sessionId, status.status)
}

function renderBackgroundListFollowUp(
  job: DaemonChatBackgroundListResult['jobs'][number],
  copy: (typeof ASK_COPY)[keyof typeof ASK_COPY],
  surface: BackgroundCommandSurface,
): string[] {
  const commands = backgroundCommandHints(job.jobId, surface)
  if (job.status !== 'running') {
    return job.status === 'completed'
      ? [
          copy.backgroundListShow(commands.status),
          copy.backgroundListSave(commands.save),
        ]
      : [
          copy.backgroundListShow(commands.status),
        ]
  }
  const action = job.progress?.action
  if (action?.type === 'approval') {
    const approve = `sepilot approve ${action.requestId} --session ${job.sessionId} --scope run`
    const deny = `sepilot deny ${action.requestId} --session ${job.sessionId}`
    return [
      copy.backgroundListDecide(approve, deny),
      copy.backgroundListCancel(commands.cancel),
    ]
  }
  if (action?.type === 'question') {
    return [
      copy.backgroundListAnswer(job.sessionId, action.questionId),
      copy.backgroundListCancel(commands.cancel),
    ]
  }
  return [
    copy.backgroundListWait(commands.wait),
    copy.backgroundListCancel(commands.cancel),
  ]
}

function renderBackgroundJobList(
  result: DaemonChatBackgroundListResult,
  surface: BackgroundCommandSurface,
): string {
  const copy = ASK_COPY[detectCliLocale()] ?? ASK_COPY.en
  if (result.jobs.length === 0) return copy.backgroundListEmpty
  return [
    copy.backgroundListHeader,
    ...result.jobs.flatMap((job) => {
      const error = job.error?.message ? ` error=${truncateBackgroundDetail(job.error.message, 120)}` : ''
      const action = formatBackgroundActionSummary(job)
      return [
        `- ${job.jobId} ${job.status} session=${job.sessionId} updated=${job.updatedAt}${action}${error}`,
        ...renderBackgroundListFollowUp(job, copy, surface),
      ]
    }),
  ].join('\n')
}

async function emitBackgroundStatus(
  status: DaemonChatBackgroundStatusResult,
  options: Pick<AskCommandOptions, 'output' | 'stripFences' | 'backgroundCommandSurface'>,
): Promise<void> {
  const copy = ASK_COPY[detectCliLocale()] ?? ASK_COPY.en
  if (options.output && status.content) {
    await writeAskOutput(
      options.output,
      options.stripFences ? stripCodeFences(status.content) : status.content,
    )
    process.stderr.write(chalk.green(copy.outputWrittenToNewline(options.output)))
    return
  }
  console.log(renderBackgroundStatus(status, options.backgroundCommandSurface ?? 'ask'))
}

export function streamJsonLineFor(event: unknown): unknown {
  if (!event || typeof event !== 'object') return event
  const record = event as Record<string, unknown>
  if (typeof record.type === 'string') return event
  if (Object.keys(record).length === 0) return null
  if (typeof record.sessionId === 'string' && Object.keys(record).length === 1) {
    return { type: 'session', sessionId: record.sessionId }
  }
  return event
}

async function runAskStreamJson(
  client: DaemonClient,
  input: string,
  options: AskCommandOptions,
  chatOptions: ReturnType<typeof buildCliChatOptions>,
): Promise<{ sessionId?: string; interrupted: boolean }> {
  const startedAt = Date.now()
  let sessionId = options.session
  let content = ''
  let usage: unknown
  let stopReason: unknown
  let hadError = false

  const emit = (event: unknown): void => {
    emitStreamJsonRecord(event)
  }

  const STREAM_IDLE_MS = resolveCliStreamIdleMs()
  const STREAM_CONNECT_MS = resolveCliStreamConnectMs()
  const aborter = new AbortController()
  const termination = bindStreamTerminationSignals(aborter, async () => {
    if (sessionId) await client.cancelActiveRun(sessionId)
  })
  let lastTick = Date.now()
  const pendingDecisions = createCliPendingDecisionTracker()
  const watchdog = setInterval(() => {
    if (pendingDecisions.pending()) return
    if (Date.now() - lastTick > STREAM_IDLE_MS) {
      aborter.abort(new Error('stream-idle-timeout'))
    }
  }, Math.min(5000, STREAM_IDLE_MS / 4))

  const tick = (event: unknown): void => {
    pendingDecisions.note(event)
    if (isSubstantiveAskStreamEvent(event)) {
      lastTick = Date.now()
    }
    if (event && typeof event === 'object') {
      const record = event as Record<string, unknown>
      if (typeof record.sessionId === 'string') sessionId = record.sessionId
      if (record.type === 'text_delta' && typeof record.text === 'string') {
        content += record.text
      }
      if (record.type === 'content' && typeof record.content === 'string') {
        content += record.content
      }
      if (record.type === 'message' && typeof record.content === 'string') {
        content = record.content
      }
      if (record.type === 'done') {
        usage = record.usage
        stopReason = record.stopReason
      }
      if (record.type === 'error') hadError = true
    }
    const line = streamJsonLineFor(event)
    if (line) emit(line)
  }

  try {
    const res = await openChatStreamWithConnectTimeout(
      client.chatStream(input, options.session, chatOptions, { signal: aborter.signal }),
      {
        timeoutMs: STREAM_CONNECT_MS,
        abort: (error) => aborter.abort(error),
      },
    )
    if (!res.ok || !res.body) {
      hadError = true
      emit({ type: 'error', error: await formatChatStreamFailure(res) })
    } else {
      await forwardDaemonStreamWithResumeRecovery(res, {
        aborter,
        getSessionId: () => sessionId,
        onEvent: tick,
        openResumeStream: (resumeSessionId) => client.resumeSessionStream(
          resumeSessionId,
          undefined,
          { signal: aborter.signal },
        ),
        isTerminalEvent: isTerminalCliDaemonChatEvent,
        quiet: true,
        streamIdleMs: STREAM_IDLE_MS,
      })
    }
  } catch (err) {
    hadError = true
    if (!termination.interrupted()) {
      emit({ type: 'error', error: err instanceof Error ? err.message : String(err) })
    }
  } finally {
    clearInterval(watchdog)
    await termination.waitForRemoteCancel()
    termination.dispose()
  }

  const incomplete = termination.interrupted() || isUnsuccessfulAgentResult({ content, stopReason })
  const durationMs = Date.now() - startedAt
  await flushStreamJsonRecord({
    type: 'result',
    subtype: resultSubtype(hadError || incomplete, stopReason),
    sessionId,
    durationMs,
    usage,
    stopReason,
    content,
    ...claudeResultAliases({ failed: hadError || incomplete, content, sessionId, durationMs, usage }),
  })
  if (termination.interrupted()) process.exitCode = termination.exitCode()
  else if (hadError || incomplete) process.exitCode = 1
  return { sessionId, interrupted: termination.interrupted() }
}

export async function askCommand(question: string | undefined, initialOptions: AskCommandOptions) {
  let options = initialOptions
  if (options.resume && !options.session) options = { ...options, session: options.resume }
  const copy = ASK_COPY[detectCliLocale()] ?? ASK_COPY.en
  const backgroundCommandSurface = options.backgroundCommandSurface ?? 'ask'
  const quiet = !process.stdout.isTTY
  const outputFormat = getOutputFormat()
  const warnIgnoredInteractive = (message: string) => {
    if (options.interactive) {
      process.stderr.write(chalk.yellow(message))
    }
  }
  let input = question
  const client = new DaemonClient(options.url)

  let maxTokens: number | undefined
  let maxTurns: number | undefined
  try {
    ({ maxTokens, maxTurns } = await validateAskOptionsBeforeDaemon(options, {
      outputFormat,
      hasPromptArgument: Boolean(input),
    }))
  } catch (err) {
    exitWithError(err instanceof Error ? err.message : String(err))
  }

  const daemonStartedAt = Date.now()
  try {
    await ensureDaemon(client, { url: options.url })
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err)
    process.stderr.write(chalk.red(`${message}\n`))
    if (outputFormat === 'stream-json' || outputFormat === 'json') {
      const record = daemonUnavailableResult(message, Date.now() - daemonStartedAt)
      if (outputFormat === 'stream-json') await flushStreamJsonRecord(record)
      else process.stdout.write(`${JSON.stringify(record, null, 2)}\n`)
    }
    process.exitCode = 1
    return
  }

  if (initialOptions.resume && !initialOptions.session) {
    try {
      const ref = await resolveSessionRef(client, initialOptions.resume)
      options = { ...options, session: ref.id }
      if (!ref.exists) {
        process.stderr.write(chalk.yellow(`No session ${ref.id} yet; starting a new one under that id.\n`))
      }
    } catch (err) {
      exitWithError(err instanceof Error ? err.message : String(err))
    }
  }

  if (options.backgroundAttach) {
    const jobId = options.backgroundAttach
    let lastId: number | undefined
    let endStatus: string | undefined
    let wroteText = false
    try {
      for await (const frame of client.streamBackgroundChatEvents(jobId)) {
        if (frame.id) lastId = Number(frame.id)
        if (outputFormat === 'stream-json') {
          process.stdout.write(`${JSON.stringify(frame)}\n`)
        } else if (frame.event === 'text_delta') {
          const text = (frame.data as { text?: unknown }).text
          if (typeof text === 'string') {
            process.stdout.write(text)
            wroteText = true
          }
        } else if (frame.event === 'tool_call' && !quiet) {
          const name = (frame.data as { toolCall?: { name?: unknown } }).toolCall?.name
          if (typeof name === 'string') process.stderr.write(chalk.dim(`\n· ${name}\n`))
        } else if (frame.event === 'background_status' && !quiet) {
          const data = frame.data as { status?: string; sessionId?: string }
          process.stderr.write(chalk.dim(`Attached to ${jobId} (${data.status ?? 'unknown'}, session ${data.sessionId ?? '?'})\n`))
        } else if (frame.event === 'background_gap' && !quiet) {
          process.stderr.write(chalk.yellow('Earlier output is no longer retained; the full transcript is in the session.\n'))
        }
        if (frame.event === 'background_end') {
          endStatus = (frame.data as { status?: string }).status
        }
      }
    } catch (err) {
      if (wroteText) process.stdout.write('\n')
      if (printApiError(err, { hint: `Check the job id: ${jobId}` })) process.exit(1)
      const cursor = lastId ? ` (last event ${lastId})` : ''
      exitWithError(`${copy.errorPrefix} ${err instanceof Error ? err.message : String(err)}${cursor}. The job keeps running; attach again, or check it with sepilot ask --background-status ${jobId}.`)
    }
    if (wroteText && outputFormat !== 'stream-json') process.stdout.write('\n')
    if (!quiet && outputFormat !== 'stream-json') process.stderr.write(chalk.dim(`Job ${jobId} ${endStatus ?? 'ended'}.\n`))
    if (endStatus === 'failed' || endStatus === 'cancelled') process.exit(1)
    return
  }

  if (options.backgroundStatus) {
    try {
      const pollMs =
        parsePositiveIntegerCliOption(options.pollMs, '--poll-ms')
        ?? DEFAULT_BACKGROUND_POLL_MS
      const textActionNotifier = outputFormat === 'json' || outputFormat === 'stream-json'
        ? undefined
        : createBackgroundActionNotifier(backgroundCommandSurface)
      const status = options.wait
        ? await waitForBackgroundChat(
            client,
            options.backgroundStatus,
            pollMs,
            outputFormat === 'stream-json' ? emitBackgroundStatusStreamJson : textActionNotifier,
          )
        : await client.backgroundChatStatus(options.backgroundStatus)
      if (outputFormat === 'json') {
        output(status)
      } else if (outputFormat === 'stream-json') {
        if (!options.wait) emitBackgroundStatusStreamJson(status)
        await emitBackgroundStreamJsonResult(status, {
          failOnTerminalFailure: options.wait
            ? isBackgroundUnsuccessfulStatus(status)
            : status.status === 'failed',
        })
      } else {
        await emitBackgroundStatus(status, options)
      }
      if (status.status === 'failed' || (options.wait && status.status === 'cancelled')) process.exit(1)
    } catch (err) {
      if (printApiError(err, { hint: `Check the job id: ${options.backgroundStatus}` })) {
        process.exit(1)
      }
      exitWithError(`${copy.errorPrefix} ${err instanceof Error ? err.message : String(err)}`)
    }
    return
  }

  if (options.backgroundCancel) {
    try {
      const status = await client.cancelBackgroundChat(options.backgroundCancel)
      if (outputFormat === 'json') {
        output(status)
      } else if (outputFormat === 'stream-json') {
        emitBackgroundStatusStreamJson(status)
        await emitBackgroundStreamJsonResult(status)
      } else {
        console.log(renderBackgroundCancelStatus(status))
      }
    } catch (err) {
      if (printApiError(err, { hint: `Check the job id: ${options.backgroundCancel}` })) {
        process.exit(1)
      }
      exitWithError(`${copy.errorPrefix} ${err instanceof Error ? err.message : String(err)}`)
    }
    return
  }

  if (options.backgroundList) {
    let status: BackgroundJobStatus | undefined
    let limit: number | undefined
    try {
      status = normalizeBackgroundJobStatus(options.backgroundListStatus)
      limit = parsePositiveIntegerCliOption(options.backgroundListLimit, '--limit')
    } catch (err) {
      process.stderr.write(chalk.red(`${err instanceof Error ? err.message : err}\n`))
      process.exit(1)
    }
    try {
      const result = filterBackgroundJobList(await client.backgroundChatJobs(), {
        status,
        needsAction: options.backgroundListNeedsAction,
        limit,
      })
      if (outputFormat === 'json') {
        output(result)
      } else if (outputFormat === 'stream-json') {
        await emitBackgroundJobListStreamJson(result)
      } else {
        console.log(renderBackgroundJobList(result, backgroundCommandSurface))
      }
    } catch (err) {
      if (printApiError(err, { hint: 'Check daemon availability and retry.' })) {
        process.exit(1)
      }
      exitWithError(`${copy.errorPrefix} ${err instanceof Error ? err.message : String(err)}`)
    }
    return
  }

  let streamedInput: AsyncIterator<string> | undefined
  if (options.inputFormat !== undefined) {
    streamedInput = readStreamJsonUserMessages(process.stdin)[Symbol.asyncIterator]()
    try {
      const first = await streamedInput.next()
      if (!first.done) input = first.value
    } catch (err) {
      process.stderr.write(chalk.red(`${err instanceof Error ? err.message : String(err)}\n`))
      process.exit(1)
    }
  }

  if (input && !streamedInput && !process.stdin.isTTY) {
    const piped = await readPipedStdin(process.stdin, resolveStdinWaitMs())
    if (piped.timedOut && !quiet) {
      process.stderr.write(chalk.dim('stdin sent nothing yet; continuing with the prompt argument only.\n'))
    }
    input = combinePromptWithStdin(input, piped.text)
  }

  if (!input && !streamedInput && !process.stdin.isTTY) {
    input = await new Promise<string>((resolve) => {
      let data = ''
      process.stdin.setEncoding('utf-8')
      process.stdin.on('data', (chunk) => { data += chunk })
      process.stdin.on('end', () => resolve(data.trim()))
    })
  }

  if (!input?.trim()) {
    const usage = copy.usage(backgroundCommandSurface)
    if (getOutputFormat() !== 'text') {
      output({ ok: false, error: usage.trim(), type: 'result', subtype: 'error', ...claudeResultAliases({ failed: true }) })
      process.exitCode = 1
      return
    }
    process.stderr.write(chalk.red(usage))
    process.exit(1)
  }
  input = composeHangul(stripBracketedPasteDelimiters(input))

  let resolvedAgent: string | undefined
  const slash = parseAskSlashCommand(input)
  if (slash) {
    try {
      const resolved = await resolveAskSlashInput(client, slash, input, process.cwd())
      input = resolved.input
      resolvedAgent = resolved.agent
    } catch (err) {
      exitWithError(copy.resolveFailed(slash.commandId, err instanceof Error ? err.message : String(err)).trimEnd())
    }
  }

  let toolSelection: ReturnType<typeof resolveHeadlessToolNames>
  try {
    const allowed = parseToolList(options.allowedTools)
    const disallowed = parseToolList(options.disallowedTools)
    if (allowed.length > 0 || disallowed.length > 0) {
      const needsCatalog = [...allowed, ...disallowed].some((pattern) => pattern.endsWith('*'))
      toolSelection = resolveHeadlessToolNames({
        allowed,
        disallowed,
        catalog: needsCatalog ? await client.toolCatalog() : [],
      })
    }
    if (options.continue && !options.session) {
      const listed = await client.sessions(undefined, { perPage: 20, workspaceRoot: process.cwd() })
      const recent = pickContinueSession(listed.items ?? [], process.cwd())
      if (!recent) throw new Error('--continue: no previous session in this directory. Start one without --continue.')
      options = { ...options, session: recent.id }
    }
    const permissionMode = parsePermissionMode(options.permissionMode)
    if (permissionMode === 'acceptEdits') {
      options = { ...options, autonomy: 'accept-edits' }
    }
    if (permissionMode === 'plan') {
      const session = options.session ?? randomUUID()
      await client.setSessionAgent(session, PLAN_AGENT_ID)
      options = { ...options, session }
    }
  } catch (err) {
    exitWithError(err instanceof Error ? err.message : String(err))
  }

  const panelPreset = options.panelPreset
    ? getPersonaPanelPreset(options.panelPreset)
    : undefined
  if (options.panelPreset && !panelPreset) {
    process.stderr.write(chalk.red(copy.unknownPanelPreset(options.panelPreset)))
    process.exit(1)
  }

  if (options.model?.includes('/') && !options.provider) {
    const providers = await client.providers().catch(() => [])
    options = { ...options, ...resolveModelRef(options.model, providers) }
  }

  const requestedMode = options.mode ?? (panelPreset ? 'persona-panel' : options.bot ? undefined : resolvedAgent ?? DEFAULT_CLI_AGENT_MODE)
  let chatOptions: ReturnType<typeof buildCliChatOptions>
  try {
    chatOptions = buildCliChatOptions({
      model: options.model,
      provider: options.provider,
      persona: options.persona,
      bot: options.bot,
      mode: requestedMode,
      personaIds: panelPreset ? [...panelPreset.personaIds] : undefined,
      skillRefs: options.skill?.length
        ? selectedChatSkillRefs(options.skill)
        : undefined,
      thinkingLevel: options.thinkingLevel,
      maxTokens,
      autonomy: options.autonomy,
    })
  } catch (err) {
    process.stderr.write(chalk.red(`${err instanceof Error ? err.message : err}\n`))
    process.exit(1)
  }
  if (requestedMode && chatOptions && !chatOptions.mode) {
    chatOptions.mode = requestedMode as typeof chatOptions.mode
  }
  if (chatOptions && toolSelection?.toolNames !== undefined) chatOptions.toolNames = toolSelection.toolNames
  if (chatOptions && toolSelection?.deniedToolNames?.length) chatOptions.deniedToolNames = toolSelection.deniedToolNames
  const appendSystemPrompt = options.appendSystemPrompt?.trim()
  if (chatOptions && appendSystemPrompt) chatOptions.appendSystemPrompt = appendSystemPrompt
  if (chatOptions && maxTurns !== undefined) {
    chatOptions.maxIterations = maxTurns
    chatOptions.hardMaxIterations = true
  }
  const mentionedFiles = input.includes('@') ? await resolveComposerAttachments(input) : []
  if (chatOptions && mentionedFiles.length > 0) {
    try {
      const uploaded = await uploadAttachments(client, mentionedFiles)
      for (const notice of uploaded.notices) process.stderr.write(`${notice}\n`)
      chatOptions.fileIds = [...(chatOptions.fileIds ?? []), ...uploaded.fileIds]
    } catch (err) {
      exitWithError(`Could not attach ${mentionedFiles.map(({ path }) => `@${path}`).join(', ')}: ${err instanceof Error ? err.message : String(err)}`)
    }
  }

  if (options.jsonSchema !== undefined) {
    process.exitCode = await runStructuredAsk({
      client,
      input,
      sessionId: options.session,
      chatOptions,
      rawSchema: options.jsonSchema,
      outputFormat,
      outputPath: options.output,
    })
    return
  }

  if (options.background) {
    warnIgnoredInteractive(copy.interactiveIgnoredBackground(backgroundCommandSurface))
    try {
      const startedAt = Date.now()
      const started = await client.startBackgroundChat(input, options.session, chatOptions)
      if (outputFormat === 'json' && !options.wait) {
        output(started)
        return
      }
      if (outputFormat === 'stream-json') {
        emitBackgroundQueuedStreamJson(started)
      }
      if (!options.wait) {
        if (outputFormat === 'stream-json') {
          await emitBackgroundStreamJsonResult(started, { startedAt })
          return
        }
        console.log(copy.backgroundQueued(
          started.jobId,
          started.sessionId,
          backgroundCommandHints(started.jobId, backgroundCommandSurface),
        ))
        return
      }
      if (outputFormat !== 'json' && outputFormat !== 'stream-json') {
        process.stderr.write(chalk.gray(`${copy.backgroundQueued(
          started.jobId,
          started.sessionId,
          backgroundCommandHints(started.jobId, backgroundCommandSurface),
        )}\n`))
      }
      const pollMs =
        parsePositiveIntegerCliOption(options.pollMs, '--poll-ms')
        ?? DEFAULT_BACKGROUND_POLL_MS
      const textActionNotifier = outputFormat === 'json' || outputFormat === 'stream-json'
        ? undefined
        : createBackgroundActionNotifier(backgroundCommandSurface)
      const status = await waitForBackgroundChat(
        client,
        started.jobId,
        pollMs,
        outputFormat === 'stream-json' ? emitBackgroundStatusStreamJson : textActionNotifier,
      )
      if (outputFormat === 'json') {
        output(status)
      } else if (outputFormat === 'stream-json') {
        await emitBackgroundStreamJsonResult(status, {
          startedAt,
          failOnTerminalFailure: true,
        })
      } else {
        await emitBackgroundStatus(status, options)
      }
      if (isBackgroundUnsuccessfulStatus(status)) process.exit(1)
    } catch (err) {
      const errorOptions = options.session
        ? { hint: copy.rerunHint(options.session) }
        : undefined
      if (printApiError(err, errorOptions)) {
        process.exit(1)
      }
      exitWithError(`${copy.errorPrefix} ${err instanceof Error ? err.message : String(err)}`)
    }
    return
  }

  if (outputFormat === 'stream-json') {
    warnIgnoredInteractive(copy.interactiveIgnoredFormat('stream-json'))
    let turn = await runAskStreamJson(client, input, options, chatOptions)
    while (streamedInput && !turn.interrupted) {
      let next: IteratorResult<string>
      try {
        next = await streamedInput.next()
      } catch (err) {
        await flushStreamJsonRecord({ type: 'error', error: err instanceof Error ? err.message : String(err) })
        process.exitCode = 1
        break
      }
      if (next.done) break
      turn = await runAskStreamJson(client, next.value, { ...options, session: turn.sessionId ?? options.session }, chatOptions)
    }
    return
  }

  if (outputFormat === 'json') {
    warnIgnoredInteractive(copy.interactiveIgnoredFormat('json'))
    const jsonStartedAt = Date.now()
    const sessionId = options.session ?? randomUUID()
    const pending = watchPendingInteractions(client, sessionId)
    const aborter = new AbortController()
    const termination = bindStreamTerminationSignals(aborter, async () => {
      await client.cancelActiveRun(sessionId)
    })
    let runReturned = false
    try {
      const data = {
        data: await client.chat(input, sessionId, chatOptions, {
          timeoutMs: resolveCliSyncChatTimeoutMs(),
          signal: aborter.signal,
        }).finally(() => pending.stop()),
      }
      runReturned = true
      if (options.output && data.data?.content) {
        const payload = options.stripFences
          ? stripCodeFences(data.data.content)
          : JSON.stringify(data.data, null, 2)
        await writeAskOutput(options.output, payload)
        process.stderr.write(chalk.green(copy.outputWrittenToNewline(options.output)))
      } else {
        const failed = isUnsuccessfulAgentResult(data.data)
        output({
          ...data.data,
          type: 'result',
          subtype: resultSubtype(failed, data.data.stopReason),
          ...claudeResultAliases({
            failed,
            content: data.data.content,
            sessionId: data.data.sessionId,
            durationMs: Date.now() - jsonStartedAt,
            usage: data.data.usage,
          }),
        })
      }
      if (isUnsuccessfulAgentResult(data.data)) process.exitCode = 1
      if (termination.interrupted()) process.exitCode = termination.exitCode()
    } catch (err) {
      if (runReturned) {
        if (printApiError(err)) process.exit(1)
        exitWithError(`${copy.errorPrefix} ${err instanceof Error ? err.message : String(err)}`)
      }
      const interrupted = termination.interrupted()
      if (interrupted) await termination.waitForRemoteCancel()
      const code = interrupted ? (termination.exitCode() ?? 130) : 1
      const fields = interrupted
        ? { error: `Interrupted (${code === 143 ? 'SIGTERM' : 'SIGINT'})` }
        : apiErrorFields(err)
      output({
        ok: false,
        ...fields,
        type: 'result',
        subtype: 'error',
        sessionId,
        ...claudeResultAliases({ failed: true, sessionId }),
      })
      process.exitCode = code
    } finally {
      termination.dispose()
    }
    return
  }

  let activeSessionId = options.session
  try {
    const useInteractivePrinter = Boolean(
      (options.interactive || shouldAutoUseInteractiveAskProgress(input, requestedMode))
        && !quiet
        && !options.output,
    )
    if (options.interactive && !useInteractivePrinter) {
      warnIgnoredInteractive(
        options.output
          ? copy.interactiveIgnoredOutput(options.output)
          : copy.interactiveIgnoredPipe,
      )
    }
    const printer = useInteractivePrinter
      ? createInteractiveCliChatStreamPrinter({
          approvalHintMode: 'cli',
          questionHintMode: 'cli',
          showArtifacts: true,
          showStateChanges: true,
          showDiagnostics: Boolean(options.interactive),
          onSessionId: (sessionId) => {
            activeSessionId = sessionId
          },
        })
      : createAnswerOnlyCliChatStreamPrinter({
          quiet,
          suppressContent: Boolean(options.output),
          approvalHintMode: 'cli',
          questionHintMode: 'cli',
          onSessionId: (sessionId) => {
            activeSessionId = sessionId
          },
        })
    const STREAM_IDLE_MS = resolveCliStreamIdleMs()
    const STREAM_CONNECT_MS = resolveCliStreamConnectMs()
    const aborter = new AbortController()
    const termination = bindStreamTerminationSignals(aborter, async () => {
      if (activeSessionId) await client.cancelActiveRun(activeSessionId)
    })
    let lastTick = Date.now()
    const pendingDecisions = createCliPendingDecisionTracker()
    let lastPendingNoticeAt = 0
    const PENDING_NOTICE_MS = 30_000
    const watchdog = setInterval(() => {
      const pending = pendingDecisions.pending()
      if (pending) {
        const now = Date.now()
        if (now - Math.max(lastPendingNoticeAt, pending.since) >= PENDING_NOTICE_MS) {
          lastPendingNoticeAt = now
          process.stderr.write(
            chalk.yellow(
              `\n${formatPendingDecisionWaitNotice(pending, now - pending.since, activeSessionId)}\n`,
            ),
          )
        }
        return
      }
      if (Date.now() - lastTick > STREAM_IDLE_MS) {
        aborter.abort(new Error('stream-idle-timeout'))
      }
    }, Math.min(5000, STREAM_IDLE_MS / 4))
    const tick = (event: unknown) => {
      pendingDecisions.note(event)
      if (isSubstantiveAskStreamEvent(event)) {
        lastTick = Date.now()
      }
      return printer.handleEvent(event as Parameters<typeof printer.handleEvent>[0])
    }
    try {
      const res = await openChatStreamWithConnectTimeout(
        client.chatStream(input, options.session, chatOptions, { signal: aborter.signal }),
        {
          timeoutMs: STREAM_CONNECT_MS,
          abort: (error) => aborter.abort(error),
        },
      )
      if (!res.ok || !res.body) {
        throw new Error(await formatChatStreamFailure(res))
      } else {
        await forwardDaemonStreamWithResumeRecovery(res, {
          aborter,
          getSessionId: () => activeSessionId,
          onEvent: tick,
          openResumeStream: (sessionId) => client.resumeSessionStream(
            sessionId,
            undefined,
            { signal: aborter.signal },
          ),
          isTerminalEvent: isTerminalCliDaemonChatEvent,
          quiet,
          streamIdleMs: STREAM_IDLE_MS,
        })
      }
    } catch (error) {
      if (termination.interrupted()) {
        process.exitCode = termination.exitCode()
        return
      }
      throw error
    } finally {
      clearInterval(watchdog)
      await termination.waitForRemoteCancel()
      termination.dispose()
    }
    if (termination.interrupted()) {
      process.exitCode = termination.exitCode()
      return
    }

    const fullContent = printer.getContent()

    const unresolvedDecision = pendingDecisions.pending()
    if (unresolvedDecision) {
      process.stderr.write(
        chalk.yellow(`\n${formatPendingDecisionAbortReason(unresolvedDecision, activeSessionId)}\n`),
      )
      process.exit(1)
    }

    if (printer.hadError()) {
      process.exit(1)
    }

    if (options.output && fullContent) {
      const payload = options.stripFences
        ? stripCodeFences(fullContent)
        : fullContent
      await writeAskOutput(options.output, payload)
      if (!quiet) process.stderr.write(chalk.green(copy.outputWrittenToNewline(options.output)))
      return
    }
    if (!options.output && !fullContent) {
      exitWithError(copy.noResponse)
    }
  } catch (err) {
    if (printStreamError(err, { sessionId: activeSessionId })) {
      process.exit(1)
    }
    const errorOptions = activeSessionId
      ? { hint: copy.rerunHint(activeSessionId) }
      : undefined
    if (printApiError(err, errorOptions)) {
      process.exit(1)
    }
    exitWithError(`${copy.errorPrefix} ${err instanceof Error ? err.message : String(err)}`)
  }
}

export const __testables = {
  bindStreamTerminationSignals,
}
