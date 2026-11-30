import { isApprovalParkedError } from '../server/runtime/approvals.js'
import { nextRetryAt, DEFAULT_RETRY_POLICY, type RunStopReason, type TokenUsage } from '@sepilotd/core'
import { schedulerMisfirePolicyFromMetadata } from '@sepilotd/api-client'
import { createLogger } from '../logger.js'
import type { AdmittedRun, JobStore, ReadyOccurrence, RunSettlement, ScheduledJob, ScheduledRunSkip, SchedulerJobTransition } from './job-store.js'
import { nextScheduledRun } from './time-parser.js'

const log = createLogger('scheduler:engine')
const ADMISSION_SCAN_SLACK = 16
const ZERO_USAGE: TokenUsage = { inputTokens: 0, outputTokens: 0 }

export interface JobExecutionResult {
  output?: string
  usage?: TokenUsage | null
  outcome?: 'complete' | 'incomplete'
  failureReason?: string
  stopReason?: RunStopReason
}

export interface JobExecutionContext {
  runId: string
  signal?: AbortSignal
  suppressDelivery?: boolean
  forceReport?: boolean
}

export type JobExecutor = (
  job: ScheduledJob,
  context?: JobExecutionContext,
) => Promise<string | void | JobExecutionResult | null>

export interface SchedulerEngineOptions {
  store: JobStore
  executor: JobExecutor
  activeManualJobIds?: () => readonly string[]
  tickMs?: number
  maxConcurrent?: number
  missedGraceMs?: number
  staleRunningMs?: number
  gcAfterDays?: number
  maxBackoffMs?: number
  defaultTimezone?: string
  maxConsecutiveFailures?: number
  enabled?: () => boolean
  dailyTokenBudget?: () => number | null | undefined
  onEvent?: (event: SchedulerEngineEvent) => void
}

export type SchedulerEngineEvent =
  | { type: 'picked'; jobId: string; runId: string; latencyMs: number }
  | { type: 'completed'; jobId: string; runId: string; durationMs: number }
  | { type: 'failed'; jobId: string; runId: string; reason: string; durationMs: number; willRetry: boolean }
  | { type: 'missed'; jobId: string; missedByMs: number }
  | { type: 'auto-disabled'; jobId: string; runId: string; reason: string; consecutiveFailures: number; threshold: number }
  | { type: 'budget-exhausted'; dateKey: string; usedTokens: number; budgetTokens: number }
  | { type: 'interrupted'; jobId: string; runId: string; reason: string; retryAt: number }

export interface SchedulerShutdownResult {
  drained: number
  interrupted: number
}

interface ActiveSchedulerRun {
  job: ScheduledJob
  runId: string
  controller: AbortController
  promise: Promise<void>
  interrupted: boolean
}

export const SCHEDULER_SHUTDOWN_INTERRUPTED =
  'daemon graceful shutdown interrupted the running job; it will retry after restart'

export function schedulerLocalDateKey(now = Date.now()): string {
  const date = new Date(now)
  const year = date.getFullYear()
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

function normalizeTokenUsage(usage: TokenUsage | null | undefined): TokenUsage {
  const rawInputTokens = usage?.inputTokens
  const rawOutputTokens = usage?.outputTokens
  const inputTokens = typeof rawInputTokens === 'number' && Number.isFinite(rawInputTokens)
    ? Math.max(0, Math.floor(rawInputTokens))
    : 0
  const outputTokens = typeof rawOutputTokens === 'number' && Number.isFinite(rawOutputTokens)
    ? Math.max(0, Math.floor(rawOutputTokens))
    : 0
  return { inputTokens, outputTokens }
}

function tokenTotal(usage: TokenUsage): number {
  return usage.inputTokens + usage.outputTokens
}

export function normalizeJobExecutionResult(
  result: string | void | JobExecutionResult | null,
): {
  output: string | void
  usage: TokenUsage
  outcome: 'complete' | 'incomplete'
  failureReason?: string
  stopReason?: RunStopReason
} {
  if (typeof result === 'string' || result == null) {
    return {
      output: result ?? undefined,
      usage: { ...ZERO_USAGE },
      outcome: 'complete',
    }
  }
  return {
    output: typeof result.output === 'string' ? result.output : undefined,
    usage: normalizeTokenUsage(result.usage),
    outcome: result.outcome === 'incomplete' ? 'incomplete' : 'complete',
    ...(result.outcome === 'incomplete' && result.failureReason?.trim()
      ? { failureReason: result.failureReason.trim() }
      : {}),
    ...(result.stopReason ? { stopReason: result.stopReason } : {}),
  }
}

export function schedulerExecutionFailure(error: unknown): ReturnType<typeof normalizeJobExecutionResult> {
  return { output: undefined, usage: ZERO_USAGE, outcome: 'incomplete',
    failureReason: error instanceof Error ? error.message : String(error) }
}

interface SchedulerExecutionSettlement extends RunSettlement {
  status: 'success' | 'failed'
  reason: string | null
  durationMs: number
}

export function settleSchedulerRun(
  store: JobStore, run: AdmittedRun, result: ReturnType<typeof normalizeJobExecutionResult>,
  policy: { maxBackoffMs?: number; maxConsecutiveFailures?: number; defaultTimezone?: string },
): SchedulerExecutionSettlement | null {
  const finishedAt = Date.now()
  const durationMs = finishedAt - run.startedAt
  const outputExcerpt = typeof result.output === 'string' && result.output.trim() ? result.output : null
  const reason = result.outcome === 'incomplete' ? (result.failureReason ?? 'Scheduled agent reported an incomplete result.') : null
  const status = reason === null ? 'success' : 'failed'
  const decide = (job: ScheduledJob): SchedulerJobTransition => {
    if (run.attemptNo === 0) return { kind: 'advance', at: job.nextRunAt, error: reason }
    if (reason !== null) {
      const retryAt = nextRetryAt(finishedAt, run.attemptNo, {
        maxAttempts: job.maxAttempts,
        backoffMs: job.retryBackoffMs,
        maxBackoffMs: policy.maxBackoffMs ?? DEFAULT_RETRY_POLICY.maxBackoffMs,
      })
      if (retryAt !== null) return { kind: 'retry', at: retryAt, attempt: run.attemptNo, reason }
    }
    if (job.kind === 'oneshot') return reason === null ? { kind: 'complete' } : { kind: 'fail', reason }
    if (!job.cron) return { kind: 'fail', reason: 'recurring job has no cron expression' }
    try {
      const at = nextScheduledRun(job.cron, finishedAt, job.timezone ?? policy.defaultTimezone, job.metadata)
      const streak = job.consecutiveFailures + 1
      const disable = job.enabled && reason !== null
        && policy.maxConsecutiveFailures !== undefined && streak >= policy.maxConsecutiveFailures
      return { kind: 'advance', at, error: reason, ...(disable ? { disableAtFailures: streak } : {}) }
    } catch (error) {
      return { kind: 'fail', reason: error instanceof Error ? error.message : String(error) }
    }
  }

  const commit = (): SchedulerExecutionSettlement | null => {
    const stored = store.settleRun(run.job.id, run.runId, status, {
      finishedAt, durationMs, outputExcerpt, error: reason, stopReason: result.stopReason,
    }, decide)
    return stored && { ...stored, status, reason, durationMs }
  }
  try {
    return commit()
  } catch (error) {
    const code = error && typeof error === 'object' && 'code' in error ? error.code : undefined
    if (typeof code !== 'string' || !/^SQLITE_(BUSY|LOCKED)(_|$)/.test(code)) throw error
    return commit()
  }
}

export class SchedulerEngine {
  private timer: NodeJS.Timeout | null = null
  private gcTimer: NodeJS.Timeout | null = null
  private staleTimer: NodeJS.Timeout | null = null
  private acceptingRuns = false
  private admissionCursor: ReadyOccurrence | undefined
  private readonly activeRuns = new Map<string, ActiveSchedulerRun>()
  private shutdownPromise: Promise<SchedulerShutdownResult> | null = null
  private readonly tickMs: number
  private readonly maxConcurrent: number
  private readonly missedGraceMs: number
  private readonly staleRunningMs: number
  private readonly gcAfterDays: number
  private readonly maxBackoffMs: number
  private readonly maxConsecutiveFailures: number
  private readonly defaultTimezone: string | undefined

  constructor(private readonly opts: SchedulerEngineOptions) {
    this.tickMs = opts.tickMs ?? 1000
    this.maxConcurrent = opts.maxConcurrent ?? 4
    this.missedGraceMs = opts.missedGraceMs ?? 3600_000
    this.staleRunningMs = opts.staleRunningMs ?? 5 * 60_000
    this.gcAfterDays = opts.gcAfterDays ?? 7
    this.maxBackoffMs = opts.maxBackoffMs ?? DEFAULT_RETRY_POLICY.maxBackoffMs
    this.maxConsecutiveFailures = Math.max(1, opts.maxConsecutiveFailures ?? 5)
    this.defaultTimezone = opts.defaultTimezone
  }

  get activeRunCount(): number {
    return this.activeRuns.size
  }

  start(): void {
    if (this.timer) return
    this.acceptingRuns = true
    this.shutdownPromise = null
    this.reapStaleRunning(false)
    this.reanchorFailedRecurring()
    this.gcExpiredHistory()
    this.timer = setInterval(() => {
      void this.tick().catch((error) => {
        log.error(
          `scheduler tick failed; the next interval will retry: ${error instanceof Error ? error.message : String(error)}`,
        )
      })
    }, this.tickMs)
    this.timer.unref?.()
    this.staleTimer = setInterval(() => {
      try {
        this.reapStaleRunning(true)
      } catch (error) {
        log.error(
          `scheduler stale-run maintenance failed; the next interval will retry: ${error instanceof Error ? error.message : String(error)}`,
        )
      }
    }, this.staleRunningMs)
    this.staleTimer.unref?.()
    this.gcTimer = setInterval(() => {
      try {
        this.gcExpiredHistory()
      } catch (error) {
        log.error(
          `scheduler history GC failed; the next interval will retry: ${error instanceof Error ? error.message : String(error)}`,
        )
      }
    }, 86_400_000)
    this.gcTimer.unref?.()
  }

  stop(): void {
    this.acceptingRuns = false
    this.admissionCursor = undefined
    if (this.timer) clearInterval(this.timer)
    if (this.gcTimer) clearInterval(this.gcTimer)
    if (this.staleTimer) clearInterval(this.staleTimer)
    this.timer = null
    this.gcTimer = null
    this.staleTimer = null
  }

  shutdown(graceMs = 10_000): Promise<SchedulerShutdownResult> {
    if (this.shutdownPromise) return this.shutdownPromise
    this.stop()
    this.shutdownPromise = this.drainActiveRuns(Math.max(0, Math.floor(graceMs)))
    return this.shutdownPromise
  }

  private async drainActiveRuns(graceMs: number): Promise<SchedulerShutdownResult> {
    const snapshot = [...this.activeRuns.values()]
    if (snapshot.length === 0) return { drained: 0, interrupted: 0 }

    let timer: NodeJS.Timeout | undefined
    const drained = Promise.allSettled(snapshot.map((run) => run.promise)).then(() => true)
    const deadline = new Promise<false>((resolve) => {
      timer = setTimeout(() => resolve(false), graceMs)
    })
    const completed = graceMs > 0 ? await Promise.race([drained, deadline]) : false
    if (timer) clearTimeout(timer)
    if (completed) return { drained: snapshot.length, interrupted: 0 }

    let interrupted = 0
    for (const run of snapshot) {
      if (this.activeRuns.get(run.runId) !== run) continue
      run.interrupted = true
      const retryAt = Date.now()
      if (
        this.opts.store.releaseInterruptedRun(
          run.job.id,
          run.runId,
          retryAt,
          SCHEDULER_SHUTDOWN_INTERRUPTED,
        )
      ) {
        interrupted++
        this.emit({
          type: 'interrupted',
          jobId: run.job.id,
          runId: run.runId,
          reason: SCHEDULER_SHUTDOWN_INTERRUPTED,
          retryAt,
        })
      }
      run.controller.abort(new Error(SCHEDULER_SHUTDOWN_INTERRUPTED))
    }
    if (interrupted > 0) {
      log.warn(`interrupted ${interrupted} scheduler job(s) after ${graceMs}ms graceful drain`)
    }
    return { drained: snapshot.length - interrupted, interrupted }
  }

  private emit(event: SchedulerEngineEvent): void {
    if (!this.opts.onEvent) return
    try {
      this.opts.onEvent(event)
    } catch (err) {
      log.error(`scheduler onEvent subscriber failed: ${err instanceof Error ? err.message : err}`)
    }
  }

  private gcExpiredHistory(): void {
    const removed = this.opts.store.gc(this.gcAfterDays * 86_400_000)
    const removedRuns = this.opts.store.gcRuns(this.gcAfterDays * 86_400_000)
    if (removed > 0 || removedRuns > 0) {
      log.info(`gc removed ${removed} terminal jobs, ${removedRuns} run records`)
    }
  }

  private timezoneFor(job: ScheduledJob): string | undefined {
    return job.timezone ?? this.defaultTimezone
  }

  private reapStaleRunning(reanchorRecurring: boolean): void {
    const recovered = this.opts.store.cleanupStaleRunning(this.staleRunningMs, [
      ...new Set([
        ...[...this.activeRuns.values()].map(run => run.job.id),
        ...(this.opts.activeManualJobIds?.() ?? []),
      ]),
    ])
    if (recovered <= 0) return
    log.warn(`recovered ${recovered} stale-running jobs`)
    if (reanchorRecurring) this.reanchorFailedRecurring()
  }

  private currentDailyTokenBudget(): number | undefined {
    const configured = this.opts.dailyTokenBudget?.()
    if (configured == null) return undefined
    if (!Number.isFinite(configured) || configured <= 0) return undefined
    return Math.floor(configured)
  }

  private dailyBudgetAllowsRun(): boolean {
    const budgetTokens = this.currentDailyTokenBudget()
    if (budgetTokens == null) return true

    const dateKey = schedulerLocalDateKey()
    const usage = this.opts.store.getSchedulerDailyUsage(dateKey)
    const usedTokens = tokenTotal(usage)
    if (usedTokens < budgetTokens) return true

    if (this.opts.store.markSchedulerDailyBudgetNotified(dateKey)) {
      this.emit({
        type: 'budget-exhausted',
        dateKey,
        usedTokens,
        budgetTokens,
      })
      log.warn(`scheduler daily token budget exhausted for ${dateKey}: ${usedTokens}/${budgetTokens}`)
    }
    return false
  }

  private recordSchedulerUsage(usage: TokenUsage): void {
    if (tokenTotal(usage) <= 0) return
    try {
      this.opts.store.addSchedulerDailyUsage(schedulerLocalDateKey(), usage)
    } catch (err) {
      log.warn(`failed to record scheduler token usage: ${err instanceof Error ? err.message : err}`)
    }
  }

  private reanchorFailedRecurring(): void {
    const now = Date.now()
    let rearmed = 0
    for (const job of this.opts.store.list({ status: ['failed'] })) {
      if (job.kind !== 'recurring' || !job.enabled || !job.cron) continue
      try {
        const next = nextScheduledRun(job.cron, now, this.timezoneFor(job), job.metadata)
        this.opts.store.reanchorRecurring(job.id, next)
        rearmed++
      } catch (err) {
        log.warn(`could not re-arm recurring job ${job.id} (${job.cron}): ${err instanceof Error ? err.message : err}`)
      }
    }
    if (rearmed > 0) log.info(`re-armed ${rearmed} recurring job(s) that were left in a failed state`)
  }

  private async tick(): Promise<void> {
    if (!this.acceptingRuns) return
    if (this.opts.enabled?.() === false) return
    const slots = this.maxConcurrent - this.activeRuns.size
    if (slots <= 0) return
    if (!this.dailyBudgetAllowsRun()) return
    const now = Date.now()
    const scanLimit = slots + ADMISSION_SCAN_SLACK
    const ready = this.opts.store.listReady(now, scanLimit, this.admissionCursor)
    let remaining = slots
    const admissionErrors: string[] = []
    for (const { id } of ready) {
      if (!this.acceptingRuns || remaining === 0) break
      const startedAt = Date.now()
      let admitted: AdmittedRun | ScheduledRunSkip | null
      try {
        admitted = this.opts.store.admitRun(id, startedAt, {
          trigger: 'scheduled',
          skip: job => this.shouldSkip(job, startedAt),
        })
      } catch (error) {
        admissionErrors.push(`${id}: ${error instanceof Error ? error.message : String(error)}`)
        continue
      }
      if (admitted?.kind === 'started') {
        remaining--
        this.runJob(admitted)
      } else if (admitted?.kind === 'missed') {
        const missedByMs = startedAt - admitted.scheduledAt
        this.emit({ type: 'missed', jobId: id, missedByMs })
        log.warn(`missed oneshot job ${id} (${missedByMs}ms past grace)`)
      }
    }
    if (admissionErrors.length > 0) {
      log.error(`scheduler could not persist ${admissionErrors.length} run admission(s); first failure: ${admissionErrors[0]}`)
    }
    this.admissionCursor = this.acceptingRuns && remaining > 0 && ready.length === scanLimit ? ready.at(-1) : undefined
  }

  private shouldSkip(job: ScheduledJob, now: number): ScheduledRunSkip | null {
    if (job.kind !== 'oneshot' || job.attempt !== 0) return null
    let graceMs = this.missedGraceMs
    try {
      const policy = schedulerMisfirePolicyFromMetadata(job.metadata)
      if (policy?.policy === 'run_once') graceMs = policy.maxLatenessMs
    } catch {
      return { kind: 'invalid', reason: 'Invalid scheduler offline recovery policy; review this task before retrying.' }
    }
    return job.runAt !== null && job.nextRunAt === job.runAt && now - job.runAt > graceMs
      ? { kind: 'missed', scheduledAt: job.runAt } : null
  }

  private runJob(run: AdmittedRun): void {
    const { job, runId, startedAt } = run
    const controller = new AbortController()
    const activeRun: ActiveSchedulerRun = {
      job,
      runId,
      controller,
      promise: Promise.resolve(),
      interrupted: false,
    }

    const execution = Promise.resolve()
      .then(() => {
        if (!activeRun.interrupted) return this.opts.executor(job, { runId, signal: controller.signal })
      })
      .then((result) => {
        if (!activeRun.interrupted) this.finishExecution(run, normalizeJobExecutionResult(result))
      }, (err: unknown) => {
        if (activeRun.interrupted) return
        if (isApprovalParkedError(err)) {
          const reason = err.message
          const retryAt = Date.now() + this.maxBackoffMs
          activeRun.interrupted = true
          if (this.opts.store.releaseInterruptedRun(job.id, runId, retryAt, reason)) {
            this.emit({ type: 'interrupted', jobId: job.id, runId, reason, retryAt })
          }
          return
        }
        this.finishExecution(run, schedulerExecutionFailure(err))
      })
      .catch((error: unknown) => {
        log.error(`scheduler could not persist result for job ${job.id}, run ${runId}: ${error instanceof Error ? error.message : String(error)}`)
      })
      .finally(() => {
        if (this.activeRuns.get(runId) === activeRun) this.activeRuns.delete(runId)
      })
    activeRun.promise = execution
    this.activeRuns.set(runId, activeRun)
    this.emit({ type: 'picked', jobId: job.id, runId, latencyMs: startedAt - job.nextRunAt })
  }

  private finishExecution(run: AdmittedRun, result: ReturnType<typeof normalizeJobExecutionResult>): void {
    const { job, runId } = run
    const settled = settleSchedulerRun(this.opts.store, run, result, {
      maxBackoffMs: this.maxBackoffMs, maxConsecutiveFailures: this.maxConsecutiveFailures,
      defaultTimezone: this.defaultTimezone,
    })
    if (!settled) return
    const { reason, durationMs, transition } = settled
    this.recordSchedulerUsage(result.usage)
    if (reason === null) {
      this.emit({ type: 'completed', jobId: job.id, runId, durationMs })
      return
    }
    if (transition?.kind === 'advance' && transition.disableAtFailures !== undefined) {
      this.emit({
        type: 'auto-disabled', jobId: job.id, runId, reason,
        consecutiveFailures: transition.disableAtFailures, threshold: this.maxConsecutiveFailures,
      })
      log.error(`auto-disabled recurring job ${job.id} after ${transition.disableAtFailures} consecutive failures: ${reason}`)
    }
    this.emit({ type: 'failed', jobId: job.id, runId, durationMs, reason, willRetry: transition?.kind === 'retry' })
    if (transition?.kind === 'retry') {
      log.warn(`job ${job.id} failed (attempt ${run.attemptNo}/${job.maxAttempts}); retrying at ${new Date(transition.at).toISOString()}: ${reason}`)
    } else if (transition) {
      log.error(`job ${job.id} failed permanently (attempt ${run.attemptNo}/${job.maxAttempts}): ${reason}`)
    }
  }
}
