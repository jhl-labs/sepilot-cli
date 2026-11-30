import { mkdir, readFile, readdir, rm, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import type { ApiError, ToolCall, ToolExecutionPosture, ToolResultMetadata } from '@sepilotd/core'
import type { ToolResult } from '../../tools/registry.js'
import { createLogger } from '../../logger.js'
import { isNodeFsError } from '../../utils/fs-error.js'
import { writeFileAtomic } from '../../utils/atomic-write.js'
import { assertSafeId, isSafeId, isUuid } from '../../utils/safe-id.js'

const log = createLogger('tool-executions')

export const LIVE_RECOVERY_ATTACHMENTS = Symbol('live recovery attachments')

export class ToolJournalPersistenceError extends Error {
  constructor(
    tool: string,
    cause: unknown,
    private readonly source: 'tool_result_journal' | 'approval_checkpoint',
  ) {
    const record = source === 'tool_result_journal' ? 'tool result' : 'approval checkpoint'
    super(`Could not save the ${record} for ${tool}. Restore journal storage and resume from the saved checkpoint.`, { cause })
    this.name = 'ToolJournalPersistenceError'
  }

  toApiError(): ApiError {
    return { code: 'INTERNAL_ERROR', message: this.message, details: { source: this.source } }
  }
}

export class ToolResultJournalError extends ToolJournalPersistenceError {
  constructor(tool: string, cause: unknown) {
    super(tool, cause, 'tool_result_journal')
    this.name = 'ToolResultJournalError'
  }
}

export interface ToolExecutionResultSnapshot {
  output: string
  status: 'success' | 'error'
  durationMs: number
  code?: string
  recovery?: 'journal' | 'probe'
  executionPosture?: ToolExecutionPosture
  metadata?: ToolResultMetadata
}

export interface ToolExecutionRecord {
  executionId: string
  sessionId: string
  toolCallId: string
  tool: string
  input: Record<string, unknown>
  checkpointInput?: Record<string, unknown>
  startedAt: string
  completedAt?: string
  status: 'running' | 'completed'
  result?: ToolExecutionResultSnapshot
  parallel?: true
  [LIVE_RECOVERY_ATTACHMENTS]?: Pick<ToolResult, 'contentParts' | 'images'>
}

export function matchesToolExecution(
  record: ToolExecutionRecord | null | undefined,
  sessionId: string,
  executionId: string | undefined,
  call: ToolCall,
): record is ToolExecutionRecord {
  return !!record && !!executionId && record.sessionId === sessionId && record.executionId === executionId
    && record.toolCallId === call.id && record.tool === call.name
    && isDeepStrictEqual(record.checkpointInput ?? record.input, call.arguments)
}

export function matchesCompletedParallelToolExecution(
  record: ToolExecutionRecord | null | undefined,
  sessionId: string,
  executionId: string,
  call: ToolCall,
): record is ToolExecutionRecord {
  return matchesToolExecution(record, sessionId, executionId, call)
    && record.parallel === true && record.status === 'completed' && !!record.result
}

export function supportsToolExecutionEvidence(record: ToolExecutionRecord, hasRecoveryProbe: boolean): boolean {
  return record.result?.recovery !== 'probe' || hasRecoveryProbe
}

export interface ToolExecutionPruneResult {
  deletedRecords: number
  skippedRunningRecords: number
  unavailableRecords: number
}

export type ToolExecutionSummary =
  | {
      status: 'running' | 'completed'
      sessionId: string
      executionId: string
      startedAt: string
      completedAt?: string
    }
  | {
      status: 'unavailable'
      sessionId: string
    }

export class ToolExecutionStore {
  constructor(private readonly executionDir: string) {}

  async init(): Promise<void> {
    await mkdir(this.executionDir, { recursive: true })
  }

  async save(record: ToolExecutionRecord): Promise<void> {
    await this.init()
    if (record.parallel) {
      assertSafeId(record.sessionId, 'session ID')
      if (record.status !== 'completed' || !record.result || !isUuid(record.executionId)) {
        throw new Error('Invalid parallel tool completion')
      }
      await mkdir(this.parallelDir(record.sessionId), { recursive: true })
    }
    await writeFileAtomic(
      this.filePath(record.sessionId, record.parallel ? record.executionId : undefined),
      JSON.stringify(record, null, 2),
    )
  }

  async get(sessionId: string, parallelExecutionId?: string): Promise<ToolExecutionRecord | null> {
    if (parallelExecutionId !== undefined && (!isSafeId(sessionId) || !isUuid(parallelExecutionId))) return null
    const path = this.filePath(sessionId, parallelExecutionId)
    let raw: string
    try {
      raw = await readFile(path, 'utf-8')
    } catch (err) {
      if (isNodeFsError(err, 'ENOENT')) {
        return null
      }
      log.warn('tool execution record unreadable', {
        sessionId,
        path,
        error: err instanceof Error ? err.message : String(err),
      })
      return null
    }
    try {
      return JSON.parse(raw) as ToolExecutionRecord
    } catch (err) {
      log.warn('tool execution record unparseable; clearActive will be a no-op', {
        sessionId,
        path,
        error: err instanceof Error ? err.message : String(err),
      })
      return null
    }
  }

  async clearActive(sessionId: string): Promise<void> {
    const record = await this.get(sessionId)
    if (!record || record.status === 'completed') {
      return
    }

    await rm(this.filePath(sessionId), { force: true })
  }

  async delete(sessionId: string): Promise<void> {
    assertSafeId(sessionId, 'session ID')
    await Promise.all([
      rm(this.filePath(sessionId), { force: true }),
      rm(this.parallelDir(sessionId), { recursive: true, force: true }),
    ])
  }

  async list(): Promise<ToolExecutionSummary[]> {
    await this.init()
    const summaries: ToolExecutionSummary[] = []
    for (const { sessionId, parallelExecutionId } of await this.listRecordKeys()) {
      const record = await this.get(sessionId, parallelExecutionId)
      summaries.push(record
        ? {
            status: record.status,
            sessionId,
            executionId: record.executionId,
            startedAt: record.startedAt,
            completedAt: record.completedAt,
          }
        : {
            status: 'unavailable',
            sessionId,
          })
    }
    return summaries.sort((left, right) => left.sessionId.localeCompare(right.sessionId))
  }

  async pruneOlderThan(
    maxAgeMs: number,
    now = new Date(),
    options: { includeRunning?: boolean } = {},
  ): Promise<ToolExecutionPruneResult> {
    await this.init()
    const cutoffMs = now.getTime() - maxAgeMs
    const result: ToolExecutionPruneResult = {
      deletedRecords: 0,
      skippedRunningRecords: 0,
      unavailableRecords: 0,
    }

    for (const { sessionId, parallelExecutionId } of await this.listRecordKeys()) {
      const record = await this.get(sessionId, parallelExecutionId)
      if (record?.status === 'running' && options.includeRunning !== true) {
        result.skippedRunningRecords += 1
        continue
      }
      if (!record) {
        result.unavailableRecords += 1
      }
      const path = this.filePath(sessionId, parallelExecutionId)
      const timestampMs = record
        ? Date.parse(record.completedAt ?? record.startedAt)
        : await this.fileModifiedAtMs(path)
      if (!Number.isFinite(timestampMs) || timestampMs > cutoffMs) {
        continue
      }

      await rm(path, { force: true })
      result.deletedRecords += 1
    }

    return result
  }

  private parallelDir(sessionId: string): string {
    return join(this.executionDir, '.parallel', sessionId)
  }

  private filePath(sessionId: string, parallelExecutionId?: string): string {
    return parallelExecutionId === undefined
      ? join(this.executionDir, `${sessionId}.json`)
      : join(this.parallelDir(sessionId), `${parallelExecutionId}.json`)
  }

  private async listRecordKeys(): Promise<Array<{ sessionId: string; parallelExecutionId?: string }>> {
    const keys: Array<{ sessionId: string; parallelExecutionId?: string }> = []
    for (const entry of await this.readEntries(this.executionDir)) {
      if (entry.endsWith('.json')) keys.push({ sessionId: entry.slice(0, -5) })
    }
    for (const sessionId of await this.readEntries(join(this.executionDir, '.parallel'))) {
      if (!isSafeId(sessionId)) continue
      for (const entry of await this.readEntries(this.parallelDir(sessionId))) {
        const parallelExecutionId = entry.endsWith('.json') ? entry.slice(0, -5) : undefined
        if (isUuid(parallelExecutionId)) keys.push({ sessionId, parallelExecutionId })
      }
    }
    return keys
  }

  private async readEntries(dir = this.executionDir): Promise<string[]> {
    try {
      return await readdir(dir)
    } catch (err) {
      if (isNodeFsError(err, 'ENOENT')) {
        return []
      }
      throw err
    }
  }

  private async fileModifiedAtMs(path: string): Promise<number> {
    try {
      return (await stat(path)).mtimeMs
    } catch {
      return Number.NaN
    }
  }
}
