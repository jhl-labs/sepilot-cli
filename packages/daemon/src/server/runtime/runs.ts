import { mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import type {
  ActiveSkillExecutionPolicy,
  AgentRunContract,
  Message,
  TokenUsage,
  ToolCall,
} from '@sepilotd/core'
import { createLogger } from '../../logger.js'
import { isNodeFsError } from '../../utils/fs-error.js'
import { isUuid } from '../../utils/safe-id.js'
import { writeFileAtomic } from '../../utils/atomic-write.js'
import type { AgentEvidenceLedger, AgentState as GraphAgentState } from '../../agent/graph/types.js'
import type { UserActionRequired } from '../../agent/user-action-required-output.js'

const log = createLogger('run-checkpoints')

export type RunResumeStage = 'thinking' | 'acting' | 'observing'

export interface PendingToolExecutionSnapshot {
  toolCalls: ToolCall[]
  startIndex: number
  batchSize?: number
  currentExecutionId?: string
  parallelExecutionIds?: Record<string, string>
  awaitingApprovalRequestId?: string
  userActionRequired?: UserActionRequired
  supersededBySteering?: true
}

export function selectParallelToolExecutionIds(
  attempts: ReadonlyMap<string, string>,
  calls: readonly ToolCall[],
): Record<string, string> | undefined {
  const selected = calls.flatMap(call => {
    const id = attempts.get(call.id)
    return id ? [[call.id, id]] : []
  })
  return selected.length > 0 ? Object.fromEntries(selected) : undefined
}

export function pendingToolReplayCount(pending: PendingToolExecutionSnapshot): number {
  if (pending.batchSize !== undefined) return pending.batchSize
  return pending.currentExecutionId ? 1 : pending.toolCalls.length - pending.startIndex
}

export function assertPendingToolExecutionRange(pending: PendingToolExecutionSnapshot): void {
  const { toolCalls, startIndex, currentExecutionId, userActionRequired, supersededBySteering, awaitingApprovalRequestId } = pending
  if (supersededBySteering !== undefined && supersededBySteering !== true) {
    throw new Error('Pending tool checkpoint has an invalid steering state')
  }
  if (userActionRequired !== undefined && (!userActionRequired || typeof userActionRequired.reason !== 'string'
    || !userActionRequired.reason.trim() || userActionRequired.reason.length > 2000 || startIndex < 1
    || (userActionRequired.code !== undefined && (typeof userActionRequired.code !== 'string' || userActionRequired.code.length > 100))
    || (userActionRequired.detail !== undefined && (typeof userActionRequired.detail !== 'string' || userActionRequired.detail.length > 1000)))) {
    throw new Error('Pending tool checkpoint has an invalid user prerequisite')
  }
  if (!Array.isArray(toolCalls) || !Number.isSafeInteger(startIndex) || startIndex < 0 || startIndex > toolCalls.length
    || (startIndex === toolCalls.length && !userActionRequired && !supersededBySteering)) {
    throw new Error('Pending tool checkpoint has an invalid start index')
  }
  const count = pendingToolReplayCount(pending)
  if (!Number.isSafeInteger(count) || count < 0 || count > toolCalls.length - startIndex
    || (currentExecutionId !== undefined && (typeof currentExecutionId !== 'string' || !currentExecutionId || count === 0))) {
    throw new Error('Pending tool checkpoint has an invalid replay range')
  }
  if (awaitingApprovalRequestId !== undefined && (
    typeof awaitingApprovalRequestId !== 'string' || !awaitingApprovalRequestId
    || toolCalls[startIndex]?.id !== awaitingApprovalRequestId || count !== 0 || userActionRequired !== undefined
  )) {
    throw new Error('Pending tool checkpoint has an invalid approval handoff')
  }
  const attempts = pending.parallelExecutionIds
  if (attempts === undefined) return
  if (typeof attempts !== 'object' || attempts === null || Array.isArray(attempts)) {
    throw new Error('Pending parallel tool attempts are malformed')
  }
  const entries = Object.entries(attempts)
  const started = toolCalls.slice(startIndex, startIndex + count)
  const ids = entries.map(([, id]) => id)
  if (
    entries.some(([callId, id]) => !isUuid(id) || id === currentExecutionId
      || started.filter(call => call.id === callId).length !== 1)
    || new Set(ids).size !== ids.length
    || (currentExecutionId !== undefined && Object.hasOwn(attempts, started[0]!.id))
  ) {
    throw new Error('Pending parallel tool attempts do not match the started calls')
  }
}

export interface SessionRunCheckpoint {
  deadlineAt?: number
  autonomy?: import('@sepilotd/core').AutonomyLevel
  sessionId: string
  userMessageId?: string
  provider: string
  model: string
  mode?: string
  modeControlState?: import('@sepilotd/core').AgentContext['modeControlState']
  systemPrompt?: string
  cwd?: string
  workspaceRoot?: string
  workspaceIsolation?: 'policy' | 'strict'
  scopeTags?: string[]
  executionSkillIds?: string[]
  skillToolNames?: string[]
  memoryPolicy?: { read: boolean; write: boolean; automaticRead?: boolean; automaticWrite?: boolean }
  toolAllowlist?: string[]
  delegationToolAllowlist?: string[]
  skillExecutionPolicies?: ActiveSkillExecutionPolicy[]
  requireToolApproval?: boolean
  messages: Message[]
  totalUsage: TokenUsage
  iteration: number
  maxIterations: number
  thinkingLevel?: string
  thinkingLevelSource?: import('../../providers/thinking-policy.js').ThinkingLevelSource
  textDeltaMode?: 'buffered' | 'live'
  stage: RunResumeStage
  checkpointedAt: string
  pendingToolExecution?: PendingToolExecutionSnapshot
  graphState?: GraphAgentState
  workspaceEvidence?: AgentEvidenceLedger
  workspaceBaselines?: import('../../agent/workspace-mutation/tracker.js').WorkspaceFileBaseline[]
  runContract?: AgentRunContract
}

export type RunCheckpointClaim =
  | {
      status: 'claimed'
      checkpoint: SessionRunCheckpoint
      release: () => Promise<void>
    }
  | {
      status: 'busy'
    }
  | {
      status: 'missing'
    }
  | {
      status: 'unavailable'
      issue: RunCheckpointIssue
    }

export interface RunCheckpointIssue {
  status: 'corrupt' | 'unreadable'
  message: string
  path: string
}

export type RunCheckpointInspection =
  | {
      status: 'available'
      checkpoint: SessionRunCheckpoint
    }
  | {
      status: 'missing'
    }
  | {
      status: 'unavailable'
      issue: RunCheckpointIssue
    }

export type RunCheckpointSummary =
  | {
      status: 'available'
      sessionId: string
      checkpointedAt: string
      stage: RunResumeStage
      locked: boolean
    }
  | {
      status: 'unavailable'
      sessionId: string
      locked: boolean
      issue: RunCheckpointIssue
    }

export interface RunCheckpointPruneResult {
  deletedCheckpoints: number
  deletedClaims: number
  skippedClaimedCheckpoints: number
  unavailableCheckpoints: number
}

export class RunCheckpointStore {
  private initPromise: Promise<void> | null = null

  constructor(private readonly checkpointDir: string) {}

  async init(): Promise<void> {
    this.initPromise ??= this.initialize()
    await this.initPromise
  }

  private async initialize(): Promise<void> {
    await mkdir(this.checkpointDir, { recursive: true })
    await this.clearStaleClaims()
  }

  async save(checkpoint: SessionRunCheckpoint): Promise<void> {
    await this.init()
    await writeFileAtomic(
      this.filePath(checkpoint.sessionId),
      JSON.stringify(checkpoint, null, 2),
    )
  }

  async get(sessionId: string): Promise<SessionRunCheckpoint | null> {
    const inspection = await this.inspect(sessionId)
    return inspection.status === 'available' ? inspection.checkpoint : null
  }

  async inspect(sessionId: string): Promise<RunCheckpointInspection> {
    await this.init()
    const path = this.filePath(sessionId)
    let raw: string
    try {
      raw = await readFile(path, 'utf-8')
    } catch (err) {
      if (isNodeFsError(err, 'ENOENT')) {
        return { status: 'missing' }
      }
      log.warn('run checkpoint unreadable', {
        sessionId,
        path,
        error: err instanceof Error ? err.message : String(err),
      })
      return {
        status: 'unavailable',
        issue: {
          status: 'unreadable',
          message: 'Run checkpoint could not be read',
          path,
        },
      }
    }
    try {
      const checkpoint = JSON.parse(raw) as SessionRunCheckpoint
      if (checkpoint.pendingToolExecution !== undefined) {
        assertPendingToolExecutionRange(checkpoint.pendingToolExecution)
      }
      return {
        status: 'available',
        checkpoint,
      }
    } catch (err) {
      log.warn('run checkpoint unparseable; treating as no resume available', {
        sessionId,
        path,
        error: err instanceof Error ? err.message : String(err),
      })
      return {
        status: 'unavailable',
        issue: {
          status: 'corrupt',
          message: 'Run checkpoint could not be parsed',
          path,
        },
      }
    }
  }

  async claim(sessionId: string): Promise<RunCheckpointClaim> {
    await this.init()
    const lockPath = this.lockFilePath(sessionId)
    try {
      await writeFile(
        lockPath,
        JSON.stringify({
          sessionId,
          claimedAt: new Date().toISOString(),
          pid: process.pid,
        }),
        { encoding: 'utf-8', flag: 'wx' },
      )
    } catch (err) {
      if (isNodeFsError(err, 'EEXIST')) {
        return { status: 'busy' }
      }
      throw err
    }

    let released = false
    const release = async () => {
      if (released) {
        return
      }
      released = true
      await rm(lockPath, { force: true })
    }

    const inspection = await this.inspect(sessionId)
    if (inspection.status === 'missing') {
      await release()
      return { status: 'missing' }
    }
    if (inspection.status === 'unavailable') {
      await release()
      return {
        status: 'unavailable',
        issue: inspection.issue,
      }
    }

    return {
      status: 'claimed',
      checkpoint: inspection.checkpoint,
      release,
    }
  }

  async has(sessionId: string): Promise<boolean> {
    return (await this.get(sessionId)) !== null
  }

  async delete(sessionId: string, options: { preserveClaim?: boolean } = {}): Promise<void> {
    await this.init()
    await rm(this.filePath(sessionId), { force: true })
    if (!options.preserveClaim) await rm(this.lockFilePath(sessionId), { force: true })
  }

  async list(): Promise<RunCheckpointSummary[]> {
    await this.init()
    const entries = await this.readEntries()
    const entrySet = new Set(entries)
    const summaries: RunCheckpointSummary[] = []

    for (const entry of entries) {
      if (!entry.endsWith('.json')) {
        continue
      }
      const sessionId = entry.slice(0, -'.json'.length)
      const locked = entrySet.has(`${sessionId}.lock`)
      const inspection = await this.inspect(sessionId)
      if (inspection.status === 'available') {
        summaries.push({
          status: 'available',
          sessionId,
          checkpointedAt: inspection.checkpoint.checkpointedAt,
          stage: inspection.checkpoint.stage,
          locked,
        })
      } else if (inspection.status === 'unavailable') {
        summaries.push({
          status: 'unavailable',
          sessionId,
          locked,
          issue: inspection.issue,
        })
      }
    }

    return summaries.sort((left, right) => left.sessionId.localeCompare(right.sessionId))
  }

  async pruneOlderThan(
    maxAgeMs: number,
    now = new Date(),
  ): Promise<RunCheckpointPruneResult> {
    await this.init()
    const cutoffMs = now.getTime() - maxAgeMs
    const entries = await this.readEntries()
    const entrySet = new Set(entries)
    const result: RunCheckpointPruneResult = {
      deletedCheckpoints: 0,
      deletedClaims: 0,
      skippedClaimedCheckpoints: 0,
      unavailableCheckpoints: 0,
    }

    for (const entry of entries) {
      if (!entry.endsWith('.json')) {
        continue
      }
      const sessionId = entry.slice(0, -'.json'.length)
      if (entrySet.has(`${sessionId}.lock`)) {
        result.skippedClaimedCheckpoints += 1
        continue
      }

      const inspection = await this.inspect(sessionId)
      const timestampMs = inspection.status === 'available'
        ? Date.parse(inspection.checkpoint.checkpointedAt)
        : await this.fileModifiedAtMs(this.filePath(sessionId))
      if (inspection.status === 'unavailable') {
        result.unavailableCheckpoints += 1
      }
      if (!Number.isFinite(timestampMs) || timestampMs > cutoffMs) {
        continue
      }

      await this.delete(sessionId)
      result.deletedCheckpoints += 1
    }

    for (const entry of entries) {
      if (!entry.endsWith('.lock')) {
        continue
      }
      const sessionId = entry.slice(0, -'.lock'.length)
      if (entrySet.has(`${sessionId}.json`)) {
        continue
      }
      const timestampMs = await this.fileModifiedAtMs(this.lockFilePath(sessionId))
      if (!Number.isFinite(timestampMs) || timestampMs > cutoffMs) {
        continue
      }
      await rm(this.lockFilePath(sessionId), { force: true })
      result.deletedClaims += 1
    }

    return result
  }

  private filePath(sessionId: string): string {
    return join(this.checkpointDir, `${sessionId}.json`)
  }

  private lockFilePath(sessionId: string): string {
    return join(this.checkpointDir, `${sessionId}.lock`)
  }

  private async readEntries(): Promise<string[]> {
    try {
      return await readdir(this.checkpointDir)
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

  private async clearStaleClaims(): Promise<void> {
    const entries = await this.readEntries()

    await Promise.all(
      entries
        .filter((entry) => entry.endsWith('.lock'))
        .map(async (entry) => {
          const path = join(this.checkpointDir, entry)
          await rm(path, { force: true })
          log.warn('cleared stale run checkpoint claim after startup', { path })
        }),
    )
  }
}
