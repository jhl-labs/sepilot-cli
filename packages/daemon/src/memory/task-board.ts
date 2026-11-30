import { appendFile, mkdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import type { TodoItem } from '@sepilotd/core'
import { createLogger } from '../logger.js'

const log = createLogger('task-board')

export type TaskStatus = 'pending' | 'in_progress' | 'completed' | 'blocked' | 'cancelled'

export interface ProjectTask {
  id: string
  content: string
  status: TaskStatus
  owner?: string
  blockedBy?: string[]
  updatedAt: string
}

export interface TaskBoardWriteEvent {
  projectHash: string
  path: string
  changed: ProjectTask[]
}

export type TaskBoardBroadcaster = (event: TaskBoardWriteEvent) => void

const OPEN_STATUSES = new Set<TaskStatus>(['pending', 'in_progress', 'blocked'])

const SAFE_PROJECT_HASH = /^[a-z0-9_-]+$/

function assertSafeProjectHash(projectHash: string): void {
  if (!SAFE_PROJECT_HASH.test(projectHash)) {
    throw new Error(`Unsafe projectHash for task-board filename: ${JSON.stringify(projectHash)}`)
  }
}

function isTaskStatus(value: unknown): value is TaskStatus {
  return (
    value === 'pending'
    || value === 'in_progress'
    || value === 'completed'
    || value === 'blocked'
    || value === 'cancelled'
  )
}

export class TaskBoardStore {
  constructor(
    private readonly stateDir: string,
    private readonly broadcast?: TaskBoardBroadcaster,
  ) {}

  filePath(projectHash: string): string {
    assertSafeProjectHash(projectHash)
    return join(this.stateDir, `${projectHash}.tasks.jsonl`)
  }

  async loadTasks(projectHash: string): Promise<ProjectTask[]> {
    const raw = await this.readRaw(projectHash)
    if (!raw) return []
    const latest = new Map<string, ProjectTask>()
    for (const line of raw.split('\n')) {
      const trimmed = line.trim()
      if (!trimmed) continue
      let parsed: unknown
      try {
        parsed = JSON.parse(trimmed)
      } catch {
        continue
      }
      const task = this.coerceTask(parsed)
      if (task) latest.set(task.id, task)
    }
    return [...latest.values()]
  }

  async loadOpenTasks(projectHash: string): Promise<ProjectTask[]> {
    return (await this.loadTasks(projectHash)).filter((task) => OPEN_STATUSES.has(task.status))
  }

  async upsertTasks(
    projectHash: string,
    items: Array<Pick<ProjectTask, 'id' | 'content' | 'status' | 'owner' | 'blockedBy'>>,
    now: () => string = () => new Date().toISOString(),
  ): Promise<ProjectTask[]> {
    const current = new Map((await this.loadTasks(projectHash)).map((task) => [task.id, task]))
    const changed: ProjectTask[] = []
    for (const item of items) {
      if (!item.id || !isTaskStatus(item.status)) continue
      const existing = current.get(item.id)
      const blockedBy = item.blockedBy?.length ? [...item.blockedBy] : undefined
      if (
        existing
        && existing.content === item.content
        && existing.status === item.status
        && existing.owner === item.owner
        && (existing.blockedBy ?? []).join('\0') === (blockedBy ?? []).join('\0')
      ) continue
      changed.push({
        id: item.id,
        content: item.content,
        status: item.status,
        ...(item.owner ? { owner: item.owner } : {}),
        ...(blockedBy ? { blockedBy } : {}),
        updatedAt: now(),
      })
    }
    if (changed.length === 0) return []
    await mkdir(this.stateDir, { recursive: true })
    const payload = changed.map((task) => JSON.stringify(task)).join('\n') + '\n'
    await appendFile(this.filePath(projectHash), payload, 'utf-8')
    this.emit(projectHash, changed)
    return changed
  }

  private coerceTask(value: unknown): ProjectTask | null {
    if (typeof value !== 'object' || value === null) return null
    const { id, content, status, updatedAt, owner, blockedBy } = value as Record<string, unknown>
    if (typeof id !== 'string' || typeof content !== 'string') return null
    if (!isTaskStatus(status)) return null
    const blockers = Array.isArray(blockedBy) ? blockedBy.filter((entry): entry is string => typeof entry === 'string') : []
    return {
      id,
      content,
      status,
      ...(typeof owner === 'string' && owner ? { owner } : {}),
      ...(blockers.length > 0 ? { blockedBy: blockers } : {}),
      updatedAt: typeof updatedAt === 'string' ? updatedAt : '',
    }
  }

  private async readRaw(projectHash: string): Promise<string | undefined> {
    try {
      return await readFile(this.filePath(projectHash), 'utf-8')
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return undefined
      throw error
    }
  }

  private emit(projectHash: string, changed: ProjectTask[]): void {
    if (!this.broadcast) return
    try {
      this.broadcast({ projectHash, path: this.filePath(projectHash), changed })
    } catch (error) {
      log.warn('task-board broadcast failed', { projectHash, error: String(error) })
    }
  }
}

export function projectTasksToTodoItems(tasks: ProjectTask[]): TodoItem[] {
  const kept = tasks.filter((task) => task.status !== 'cancelled')
  const keptIds = new Set(kept.map((task) => task.id))
  return kept.map((task) => {
    const blockedBy = task.blockedBy?.filter((id) => keptIds.has(id)) ?? []
    return {
      id: task.id,
      content: task.content,
      status: task.status,
      ...(task.owner ? { owner: task.owner } : {}),
      ...(blockedBy.length > 0 ? { blockedBy } : {}),
    }
  })
}
