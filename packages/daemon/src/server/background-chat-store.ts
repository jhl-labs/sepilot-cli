import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import type { RunStopReason } from '@sepilotd/core'
import { dirname, join } from 'node:path'
import type { SessionEvent } from '@sepilotd/core'

export type BackgroundChatStatus = 'running' | 'completed' | 'failed' | 'cancelled'

export interface BackgroundChatJob {
  jobId: string
  sessionId: string
  status: BackgroundChatStatus
  messageId?: string
  content?: string
  progress?: BackgroundChatProgress
  error?: {
    code?: string
    message: string
  }
  stopReason?: RunStopReason
  createdAt: string
  updatedAt: string
}

type BackgroundChatJobUpdate = Partial<Omit<BackgroundChatJob, 'jobId' | 'createdAt'>>
type BackgroundChatTerminalUpdate = BackgroundChatJobUpdate & {
  status: Exclude<BackgroundChatStatus, 'running'>
  updatedAt: string
}

export interface BackgroundChatProgress {
  eventType: string
  label: string
  detail?: string
  action?: BackgroundChatProgressAction
  eventCount: number
  updatedAt: string
  partialContent?: string
  todos?: BackgroundChatTodo[]
}

export interface BackgroundChatTodo {
  content: string
  status: string
  owner?: string
  waitingOn?: string[]
}

export const BACKGROUND_CHAT_TODO_LIMIT = 20
const BACKGROUND_CHAT_TODO_TEXT_LIMIT = 120
const BACKGROUND_CHAT_TODO_STATUS_LIMIT = 32
const BACKGROUND_CHAT_TODO_OWNER_LIMIT = 64
const BACKGROUND_CHAT_TODO_WAITING_LIMIT = 5

export function boundBackgroundChatTodos(value: unknown): BackgroundChatTodo[] | undefined {
  if (!Array.isArray(value)) return undefined
  const todos = value
    .filter(
      (item): item is BackgroundChatTodo =>
        Boolean(item) &&
        typeof (item as BackgroundChatTodo).content === 'string' &&
        typeof (item as BackgroundChatTodo).status === 'string',
    )
    .slice(0, BACKGROUND_CHAT_TODO_LIMIT)
    .map((item) => {
      const owner = typeof item.owner === 'string' ? item.owner.slice(0, BACKGROUND_CHAT_TODO_OWNER_LIMIT) : ''
      const waitingOn = Array.isArray(item.waitingOn)
        ? item.waitingOn
            .filter((entry): entry is string => typeof entry === 'string' && entry.length > 0)
            .slice(0, BACKGROUND_CHAT_TODO_WAITING_LIMIT)
            .map((entry) => entry.slice(0, BACKGROUND_CHAT_TODO_TEXT_LIMIT))
        : []
      return {
        content: item.content.slice(0, BACKGROUND_CHAT_TODO_TEXT_LIMIT),
        status: item.status.slice(0, BACKGROUND_CHAT_TODO_STATUS_LIMIT),
        ...(owner ? { owner } : {}),
        ...(waitingOn.length > 0 ? { waitingOn } : {}),
      }
    })
  return todos.length > 0 ? todos : undefined
}

export type BackgroundChatProgressAction =
  | { type: 'approval'; requestId: string; toolName: string; preview?: string }
  | { type: 'question'; questionId: string; choices?: string[] }

type PersistedBackgroundChatJob = Omit<BackgroundChatJob, 'content'>

function cloneProgressAction(
  action: BackgroundChatProgressAction | undefined,
): BackgroundChatProgressAction | undefined {
  if (!action) return undefined
  if (action.type === 'approval') {
    return { ...action }
  }
  return {
    ...action,
    choices: action.choices ? [...action.choices] : undefined,
  }
}

function cloneProgress(progress: BackgroundChatProgress | undefined): BackgroundChatProgress | undefined {
  if (!progress) return undefined
  return {
    ...progress,
    action: cloneProgressAction(progress.action),
    todos: progress.todos?.map((todo) => ({ ...todo })),
  }
}

function cloneJob(job: BackgroundChatJob): BackgroundChatJob {
  return {
    ...job,
    progress: cloneProgress(job.progress),
    error: job.error ? { ...job.error } : undefined,
  }
}

function toPersistedJob(job: BackgroundChatJob): PersistedBackgroundChatJob {
  const { content: _content, ...persisted } = job
  return {
    ...persisted,
    error: persisted.error ? { ...persisted.error } : undefined,
  }
}

function parseStopReason(value: unknown): RunStopReason | undefined {
  if (!value || typeof value !== 'object') return undefined
  const candidate = value as Partial<RunStopReason>
  if (typeof candidate.kind !== 'string' || typeof candidate.code !== 'string') return undefined
  return {
    kind: candidate.kind,
    code: candidate.code,
    summary: typeof candidate.summary === 'string' ? candidate.summary : undefined,
    detail: candidate.detail && typeof candidate.detail === 'object' ? { ...candidate.detail } : undefined,
    resumable: candidate.resumable === true,
    nextActions: Array.isArray(candidate.nextActions)
      ? candidate.nextActions.filter((entry): entry is RunStopReason['nextActions'][number] => typeof entry === 'string')
      : [],
  }
}

function parsePersistedJobs(parsed: unknown): BackgroundChatJob[] {
  if (!parsed || typeof parsed !== 'object') return []
  const items = Array.isArray((parsed as { jobs?: unknown }).jobs)
    ? (parsed as { jobs: unknown[] }).jobs
    : []
  const jobs: BackgroundChatJob[] = []
  for (const item of items) {
    if (!item || typeof item !== 'object') continue
    const candidate = item as Partial<PersistedBackgroundChatJob>
    if (
      typeof candidate.jobId !== 'string' ||
      typeof candidate.sessionId !== 'string' ||
      (candidate.status !== 'running' &&
        candidate.status !== 'completed' &&
        candidate.status !== 'failed' &&
        candidate.status !== 'cancelled') ||
      typeof candidate.createdAt !== 'string' ||
      typeof candidate.updatedAt !== 'string'
    ) {
      continue
    }
    jobs.push({
      jobId: candidate.jobId,
      sessionId: candidate.sessionId,
      status: candidate.status,
      messageId: typeof candidate.messageId === 'string' ? candidate.messageId : undefined,
      progress: parseProgress(candidate.progress),
      error:
        candidate.error && typeof candidate.error === 'object'
          ? {
              code: typeof candidate.error.code === 'string' ? candidate.error.code : undefined,
              message:
                typeof candidate.error.message === 'string'
                  ? candidate.error.message
                  : 'Background chat failed.',
            }
          : undefined,
      stopReason: parseStopReason(candidate.stopReason),
      createdAt: candidate.createdAt,
      updatedAt: candidate.updatedAt,
    })
  }
  return jobs
}

function parseProgress(value: unknown): BackgroundChatProgress | undefined {
  if (!value || typeof value !== 'object') return undefined
  const progress = value as Partial<BackgroundChatProgress>
  if (
    typeof progress.eventType !== 'string' ||
    typeof progress.label !== 'string' ||
    typeof progress.eventCount !== 'number' ||
    typeof progress.updatedAt !== 'string'
  ) {
    return undefined
  }
  const action = parseProgressAction(progress.action)
  const todos = boundBackgroundChatTodos(progress.todos)
  return {
    eventType: progress.eventType.slice(0, 80),
    label: progress.label.slice(0, 160),
    ...(typeof progress.detail === 'string' ? { detail: progress.detail.slice(0, 240) } : {}),
    ...(action ? { action } : {}),
    ...(typeof progress.partialContent === 'string'
      ? { partialContent: progress.partialContent.slice(0, PARTIAL_CONTENT_LIMIT) }
      : {}),
    ...(todos ? { todos } : {}),
    eventCount: Math.max(0, Math.floor(progress.eventCount)),
    updatedAt: progress.updatedAt,
  }
}

function parseProgressAction(value: unknown): BackgroundChatProgressAction | undefined {
  if (!value || typeof value !== 'object') return undefined
  const candidate = value as Partial<BackgroundChatProgressAction>
  if (
    candidate.type === 'approval' &&
    typeof candidate.requestId === 'string' &&
    typeof candidate.toolName === 'string'
  ) {
    return {
      type: 'approval',
      requestId: candidate.requestId.slice(0, 120),
      toolName: candidate.toolName.slice(0, 120),
      ...(typeof candidate.preview === 'string' ? { preview: candidate.preview.slice(0, 240) } : {}),
    }
  }
  if (
    candidate.type === 'question' &&
    typeof candidate.questionId === 'string'
  ) {
    return {
      type: 'question',
      questionId: candidate.questionId.slice(0, 120),
      ...(Array.isArray(candidate.choices)
        ? {
            choices: candidate.choices
              .filter((choice): choice is string => typeof choice === 'string')
              .slice(0, 8)
              .map((choice) => choice.slice(0, 120)),
          }
        : {}),
    }
  }
  return undefined
}

export interface BackgroundChatJobStore {
  init(): Promise<void>
  takeInterruptedOnLoad?(): BackgroundChatJob[]
  get(jobId: string): Promise<BackgroundChatJob | undefined>
  sealIfAbsent(jobId: string): Promise<BackgroundChatJob | undefined>
  createIfAbsent(job: BackgroundChatJob): Promise<{ job: BackgroundChatJob; created: boolean }>
  finishRunning(jobId: string, update: BackgroundChatTerminalUpdate): Promise<{ job?: BackgroundChatJob; applied: boolean }>
  touchRunning(jobId: string, updatedAt?: string): Promise<BackgroundChatJob | undefined>
  updateProgress(
    jobId: string,
    progress: BackgroundChatProgress,
  ): Promise<BackgroundChatJob | undefined>
  updateTodos(jobId: string, todos: BackgroundChatTodo[]): Promise<BackgroundChatJob | undefined>
  delete(jobId: string): Promise<void>
  entries(): Promise<BackgroundChatJob[]>
  cleanup(now?: number): Promise<void>
}

export interface BackgroundChatJobStoreOptions {
  dataDir?: string
  terminalRetentionMs?: number
  runningRetentionMs?: number
  now?: () => number
}

export interface BackgroundChatSessionReader {
  getEvents(sessionId: string): Promise<SessionEvent[]>
}

const HOUR_MS = 60 * 60 * 1000
const DEFAULT_TERMINAL_RETENTION_MS = 24 * HOUR_MS
const DEFAULT_RUNNING_RETENTION_MS = 15 * 60 * 1000
const PARTIAL_CONTENT_LIMIT = 32_000

export class BackgroundChatAdmissionSealedError extends Error {}

export class JsonBackgroundChatJobStore implements BackgroundChatJobStore {
  private readonly filePath?: string
  private readonly terminalRetentionMs: number
  private readonly runningRetentionMs: number
  private readonly now: () => number
  private jobs = new Map<string, BackgroundChatJob>()
  private sealedReceiptIds = new Set<string>()
  private readonly pendingCreates = new Map<string, Promise<BackgroundChatJob>>()
  private interruptedOnLoad: BackgroundChatJob[] = []
  private initialized = false
  private initPromise?: Promise<void>
  private writeQueue = Promise.resolve()
  private writeSequence = 0

  constructor(options: BackgroundChatJobStoreOptions = {}) {
    this.filePath = options.dataDir
      ? join(options.dataDir, 'sessions', 'background-chat-jobs.json')
      : undefined
    this.terminalRetentionMs = options.terminalRetentionMs ?? DEFAULT_TERMINAL_RETENTION_MS
    this.runningRetentionMs = options.runningRetentionMs ?? DEFAULT_RUNNING_RETENTION_MS
    this.now = options.now ?? (() => Date.now())
  }

  async init(): Promise<void> {
    if (this.initialized) return
    if (!this.initPromise) {
      this.initPromise = this.load().then(
        () => {
          this.initialized = true
        },
        (error) => {
          this.initPromise = undefined
          throw error
        },
      )
    }
    await this.initPromise
  }

  private async load(): Promise<void> {
    if (!this.filePath) return
    try {
      const snapshot = JSON.parse(await readFile(this.filePath, 'utf-8')) as { sealedReceiptIds?: unknown }
      const sealed = snapshot?.sealedReceiptIds
      if (sealed !== undefined) {
        if (!Array.isArray(sealed) || sealed.some(id => typeof id !== 'string' || !/^idem-[a-f0-9]{32}$/.test(id))) {
          throw new Error('Invalid sealed background chat receipt IDs')
        }
        this.sealedReceiptIds = new Set(sealed)
      }
      const nowIso = new Date(this.now()).toISOString()
      for (const job of parsePersistedJobs(snapshot)) {
        if (job.status !== 'running') {
          this.jobs.set(job.jobId, job)
          continue
        }
        const interrupted: BackgroundChatJob = {
          ...job,
          status: 'failed',
          error: {
            code: 'BACKGROUND_CHAT_INTERRUPTED',
            message: `Background chat was interrupted by daemon restart before completion. Its session keeps every completed step; continue from the last checkpoint with \`sepilot sessions resume ${job.sessionId}\` (POST /api/v1/sessions/${job.sessionId}/resume).`,
          },
          updatedAt: nowIso,
        }
        this.jobs.set(job.jobId, interrupted)
        this.interruptedOnLoad.push(cloneJob(interrupted))
      }
      await this.writeSnapshot()
    } catch (error) {
      if ((error as { code?: unknown }).code !== 'ENOENT') throw error
    }
  }

  takeInterruptedOnLoad(): BackgroundChatJob[] {
    const jobs = this.interruptedOnLoad
    this.interruptedOnLoad = []
    return jobs
  }

  async get(jobId: string): Promise<BackgroundChatJob | undefined> {
    await this.init()
    const pending = this.pendingCreates.get(jobId)
    if (pending) {
      try { await pending } catch (error) {
        if (!(error instanceof BackgroundChatAdmissionSealedError)) throw error
      }
    }
    const job = this.jobs.get(jobId)
    return job ? cloneJob(job) : undefined
  }

  async sealIfAbsent(jobId: string): Promise<BackgroundChatJob | undefined> {
    await this.init()
    return this.enqueueWrite(async () => {
      const job = this.jobs.get(jobId)
      if (job) return cloneJob(job)
      if (this.sealedReceiptIds.has(jobId)) return undefined
      const sealed = new Set(this.sealedReceiptIds).add(jobId)
      await this.writeSnapshot(this.jobs.values(), sealed)
      this.sealedReceiptIds = sealed
      return undefined
    })
  }

  async createIfAbsent(job: BackgroundChatJob): Promise<{ job: BackgroundChatJob; created: boolean }> {
    await this.init()
    const { jobId } = job
    const existing = this.jobs.get(jobId)
    if (existing) return { job: cloneJob(existing), created: false }
    const pending = this.pendingCreates.get(jobId)
    if (pending) return { job: cloneJob(await pending), created: false }

    const candidate = cloneJob(job)
    const write = this.enqueueWrite(async () => {
      if (this.sealedReceiptIds.has(jobId)) throw new BackgroundChatAdmissionSealedError()
      await this.saveJob(candidate)
      return candidate
    })
    this.pendingCreates.set(jobId, write)
    try {
      return { job: cloneJob(await write), created: true }
    } finally {
      this.pendingCreates.delete(jobId)
    }
  }

  finishRunning(jobId: string, update: BackgroundChatTerminalUpdate): Promise<{ job?: BackgroundChatJob; applied: boolean }> {
    return this.updateRunning(jobId, update)
  }

  async touchRunning(
    jobId: string,
    updatedAt = new Date(this.now()).toISOString(),
  ): Promise<BackgroundChatJob | undefined> {
    const { job } = await this.updateRunning(jobId, { updatedAt })
    return job
  }

  async updateProgress(
    jobId: string,
    progress: BackgroundChatProgress,
  ): Promise<BackgroundChatJob | undefined> {
    const { job } = await this.updateRunning(jobId, (current) => ({
      progress: { ...progress, todos: progress.todos ?? current.progress?.todos },
      updatedAt: progress.updatedAt,
    }))
    return job
  }

  private async updateRunning(
    jobId: string,
    update: BackgroundChatJobUpdate | ((job: BackgroundChatJob) => BackgroundChatJobUpdate),
  ): Promise<{ job?: BackgroundChatJob; applied: boolean }> {
    await this.init()
    const pending = this.pendingCreates.get(jobId)
    if (pending) await pending
    return this.enqueueWrite(async () => {
      const job = this.jobs.get(jobId)
      if (!job || job.status !== 'running') return { job: job && cloneJob(job), applied: false }
      const changes = typeof update === 'function' ? update(job) : update
      const next = cloneJob({ ...job, ...changes })
      await this.saveJob(next)
      return { job: cloneJob(next), applied: true }
    })
  }

  async updateTodos(
    jobId: string,
    todos: BackgroundChatTodo[],
  ): Promise<BackgroundChatJob | undefined> {
    const bounded = boundBackgroundChatTodos(todos)
    const { job } = await this.updateRunning(jobId, (current) => {
      const updatedAt = new Date(this.now()).toISOString()
      const progress = current.progress ?? {
        eventType: 'state_board',
        label: 'Planning',
        eventCount: 0,
      }
      return {
        progress: { ...progress, todos: bounded, updatedAt },
        updatedAt,
      }
    })
    return job
  }

  async delete(jobId: string): Promise<void> {
    await this.init()
    await this.enqueueWrite(async () => {
      const jobs = new Map(this.jobs)
      if (!jobs.delete(jobId)) return
      await this.writeSnapshot(jobs.values())
      this.jobs = jobs
    })
  }

  async entries(): Promise<BackgroundChatJob[]> {
    await this.init()
    return [...this.jobs.values()].map(cloneJob)
  }

  async cleanup(now = this.now()): Promise<void> {
    await this.init()
    await this.enqueueWrite(async () => {
      let jobs: Map<string, BackgroundChatJob> | undefined
      for (const [jobId, job] of this.jobs.entries()) {
        const updatedAt = Date.parse(job.updatedAt)
        const createdAt = Date.parse(job.createdAt)
        if (
          job.status !== 'running' &&
          Number.isFinite(updatedAt) &&
          now - updatedAt > this.terminalRetentionMs
        ) {
          (jobs ??= new Map(this.jobs)).delete(jobId)
          continue
        }
        const lastHeartbeat = Number.isFinite(updatedAt) ? updatedAt : createdAt
        if (
          job.status === 'running' &&
          Number.isFinite(lastHeartbeat) &&
          now - lastHeartbeat > this.runningRetentionMs
        ) {
          (jobs ??= new Map(this.jobs)).set(jobId, {
            ...job,
            status: 'failed',
            error: {
              code: 'BACKGROUND_CHAT_STALE',
              message: 'Background chat job stopped reporting progress (no heartbeat) and is presumed lost.',
            },
            updatedAt: new Date(now).toISOString(),
          })
        }
      }
      if (!jobs) return
      await this.writeSnapshot(jobs.values())
      this.jobs = jobs
    })
  }

  private async saveJob(job: BackgroundChatJob): Promise<void> {
    const jobs = new Map(this.jobs)
    jobs.set(job.jobId, job)
    await this.writeSnapshot(jobs.values())
    this.jobs = jobs
  }

  private enqueueWrite<T>(operation: () => Promise<T>): Promise<T> {
    const write = this.writeQueue.then(operation)
    this.writeQueue = write.then(() => undefined, () => undefined)
    return write
  }

  private async writeSnapshot(jobs = this.jobs.values(), seals = this.sealedReceiptIds): Promise<void> {
    if (!this.filePath) return
    await mkdir(dirname(this.filePath), { recursive: true })
    const payload = JSON.stringify(
      {
        version: 1,
        jobs: Array.from(jobs, toPersistedJob),
        ...(seals.size ? { sealedReceiptIds: [...seals] } : {}),
      },
      null,
      2,
    )
    this.writeSequence += 1
    const tmpPath = `${this.filePath}.${process.pid}.${Date.now()}.${this.writeSequence}.tmp`
    await writeFile(tmpPath, `${payload}\n`, { mode: 0o600 })
    await rename(tmpPath, this.filePath)
  }
}

export async function hydrateBackgroundChatJobContent(
  job: BackgroundChatJob,
  sessions?: BackgroundChatSessionReader | null,
): Promise<BackgroundChatJob> {
  if (job.status !== 'completed' || job.content || !job.messageId || !sessions?.getEvents) {
    return cloneJob(job)
  }
  try {
    const events = await sessions.getEvents(job.sessionId)
    const assistant = events.find(
      (event) =>
        event.type === 'assistant_message' &&
        event.id === job.messageId &&
        typeof event.content === 'string',
    )
    return assistant && assistant.type === 'assistant_message'
      ? { ...cloneJob(job), content: assistant.content }
      : cloneJob(job)
  } catch {
    return cloneJob(job)
  }
}
