import type { AutonomyLevel, IChannel, TokenUsage } from '@sepilotd/core'
import {
  scheduledAgentSkillRefsFromMetadata,
  type ScheduledAgentSkillRef,
} from '@sepilotd/api-client'
import { createLogger } from '../logger.js'
import { schedulerDeliveryIsCurrent, schedulerDeliveryRevision, type JobStore, type ScheduledJob } from './job-store.js'
import type { JobExecutionResult, JobExecutor } from './engine.js'
import type { ChannelAgentExecutor } from '../channels/agent-executor.js'
import type { ChannelSessionResolver } from '../channels/session-resolver.js'
import { channelSafeAgentResponse } from '../channels/safe-response.js'
import type { ProviderRegistry } from '../providers/registry.js'
import type { SchedulerDeliveryOutbox } from './delivery-outbox.js'
import { isGeekNewsInsightsJob, runGeekNewsInsightsJob } from './geeknews.js'
import { schedulerSessionIdForJob, schedulerSessionIdForRun } from './session-id.js'
import { ScheduledDeliveryTracker } from './delivery-control.js'
import { createScheduledAgentTerminationTracker, scheduledAgentExecutionResult } from './agent-outcome.js'
import { safeSchedulerDeliveryError } from './delivery-error.js'
import { scheduledInstructionWithSources } from './app-sources.js'
import { scriptMonitorConfigFromMetadata, type ScriptMonitorRunResult } from './script-monitor.js'

const log = createLogger('scheduler:executor')

function channelIdFromSessionKey(channelType: string, channelTarget: string): string {
  const prefix = `${channelType}:`
  return channelTarget.startsWith(prefix) ? channelTarget.slice(prefix.length) : channelTarget
}

export interface ChannelLookup {
  get(channelType: string): IChannel | undefined
}

export interface SchedulerExecutorDeps {
  jobStore?: JobStore
  channelRegistry: ChannelLookup
  channelAgentExecutor: ChannelAgentExecutor
  sessionResolver: ChannelSessionResolver
  providerRegistry: Pick<ProviderRegistry, 'getDefault'>
  runHeadlessAgent: (
    instruction: string,
    opts: {
      sessionId: string
      run?: { jobId: string; runId: string }
      agentSessionId?: string
      onAgentSessionReady?: () => void
      parentSessionId: string | null
      channelContext?: { channel: string; chatKey: string; triggerMessageId?: string }
      skillRefs?: ScheduledAgentSkillRef[]
      signal?: AbortSignal
      suppressDelivery?: boolean
    },
  ) => Promise<string | void | JobExecutionResult | null>
  runInternalJob: (kind: string, job: ScheduledJob, context?: { runId?: string }) => Promise<void>
  runScriptMonitor?: (
    job: ScheduledJob,
    context?: { runId?: string; signal?: AbortSignal; suppressDelivery?: boolean; forceReport?: boolean },
  ) => Promise<ScriptMonitorRunResult>
  onJobProgress?: (job: ScheduledJob, message: string) => Promise<void> | void
  deliveryOutbox?: SchedulerDeliveryOutbox
  autonomy: AutonomyLevel
  grantUnattendedApproval?: (schedulerSessionId: string) => void
}

function normalizeExecutorResult(result: string | void | JobExecutionResult | null): {
  output: string | void
  usage: TokenUsage
  outcome: 'complete' | 'incomplete'
  failureReason?: string
} {
  if (typeof result === 'string' || result == null) {
    return {
      output: result ?? undefined,
      usage: { inputTokens: 0, outputTokens: 0 },
      outcome: 'complete',
    }
  }
  return {
    output: typeof result.output === 'string' ? result.output : undefined,
    usage: {
      inputTokens: Math.max(0, Math.floor(result.usage?.inputTokens ?? 0)),
      outputTokens: Math.max(0, Math.floor(result.usage?.outputTokens ?? 0)),
    },
    outcome: result.outcome === 'incomplete' ? 'incomplete' : 'complete',
    ...(result.outcome === 'incomplete' && result.failureReason
      ? { failureReason: result.failureReason }
      : {}),
  }
}

function hasUsage(usage: TokenUsage): boolean {
  return usage.inputTokens + usage.outputTokens > 0
}

function resultWithUsage(
  output: string | void,
  usage: TokenUsage,
  incomplete?: { failureReason?: string },
): string | void | JobExecutionResult {
  if (!hasUsage(usage) && !incomplete) return output
  return {
    ...(typeof output === 'string' ? { output } : {}),
    ...(hasUsage(usage) ? { usage } : {}),
    ...(incomplete
      ? {
          outcome: 'incomplete' as const,
          ...(incomplete.failureReason ? { failureReason: incomplete.failureReason } : {}),
        }
      : {}),
  }
}

function deliveryIdempotencyKey(job: ScheduledJob, runId: string | null): string {
  return [
    'scheduler-delivery',
    job.id,
    runId ?? String(job.nextRunAt),
    job.channelType ?? '',
    job.channelTarget ?? '',
    job.replyToMessageId ?? '',
  ].join(':')
}

function commitMetadata(
  deps: SchedulerExecutorDeps,
  job: ScheduledJob,
  metadata: Record<string, unknown> | null | undefined,
): void {
  if (metadata === undefined) return
  if (!deps.jobStore) throw new Error('scheduler job metadata commit requires a job store')
  if (!schedulerDeliveryIsCurrent(deps.jobStore, job)) return
  deps.jobStore.updateMetadata(job.id, metadata)
}

async function deliverOrQueueChannelMessage(
  deps: SchedulerExecutorDeps,
  job: ScheduledJob,
  channel: IChannel | undefined,
  channelId: string,
  text: string,
  runId: string | null,
  metadata?: Record<string, unknown> | null,
): Promise<string> {
  if (!schedulerDeliveryIsCurrent(deps.jobStore, job)) return text
  try {
    if (!channel) throw new Error(`channel ${job.channelType ?? 'unknown'} unavailable`)
    await channel.sendMessage(
      { id: channelId, type: 'channel' },
      {
        text,
        format: 'markdown',
        ...(job.replyToMessageId ? { replyTo: job.replyToMessageId } : {}),
      },
    )
    commitMetadata(deps, job, metadata)
    log.info('scheduled job dispatched', {
      jobId: job.id,
      channelType: job.channelType,
      channelTarget: job.channelTarget,
      channelId,
      chars: text.length,
      replyTo: job.replyToMessageId ?? null,
    })
    return text
  } catch (err) {
    if (!schedulerDeliveryIsCurrent(deps.jobStore, job)) return text
    const message = safeSchedulerDeliveryError(err)
    if (deps.deliveryOutbox && job.channelType && job.channelTarget) {
      const queued = deps.deliveryOutbox.enqueue({
        jobId: job.id,
        jobRevision: job[schedulerDeliveryRevision],
        runId,
        idempotencyKey: deliveryIdempotencyKey(job, runId),
        channelType: job.channelType,
        channelId,
        channelTarget: job.channelTarget,
        replyToMessageId: job.replyToMessageId,
        text,
        format: 'markdown',
        commitJobMetadata: metadata,
      })
      log.warn(
        `scheduled job ${job.id} dispatch to ${job.channelType} failed; queued delivery ${queued.id} for retry: ${message}`,
      )
      return `Delivery queued for retry after the scheduled agent produced output: ${message}\n\n${text}`
    }

    log.warn(
      `scheduled job ${job.id} dispatch to ${job.channelType} failed: ${message}`,
    )
    return `Delivery failed after the scheduled agent produced output: ${message}\n\n${text}`
  }
}

async function notifyJobProgress(
  deps: SchedulerExecutorDeps,
  job: ScheduledJob,
  message: string,
): Promise<void> {
  try {
    await deps.onJobProgress?.(job, message)
  } catch (err) {
    log.warn('scheduled job progress delivery failed', {
      jobId: job.id,
      error: err instanceof Error ? err.message : String(err),
    })
  }
}

export function createSchedulerExecutor(deps: SchedulerExecutorDeps): JobExecutor {
  return async (job: ScheduledJob, context) => {
    context?.signal?.throwIfAborted()
    const scriptMonitor = scriptMonitorConfigFromMetadata(job.metadata)
    if (scriptMonitor) {
      if (!deps.runScriptMonitor) throw new Error('script monitor runner is unavailable')
      const result = await deps.runScriptMonitor(job, {
        ...(context?.runId ? { runId: context.runId } : {}),
        ...(context?.signal ? { signal: context.signal } : {}),
        ...(context?.suppressDelivery ? { suppressDelivery: true } : {}),
        ...(context?.forceReport ? { forceReport: true } : {}),
      })
      return result.output
    }
    const skillRefs = job.instruction.startsWith('__internal:')
      ? []
      : scheduledAgentSkillRefsFromMetadata(job.metadata)
    const agentSessionId = context?.runId
      ? schedulerSessionIdForRun(context.runId)
      : undefined
    const linkRunAgentSession = (sessionId: string): void => {
      if (!context?.runId || !deps.jobStore) return
      if (!deps.jobStore.linkRunAgentSession(job.id, context.runId, sessionId)) {
        throw new Error(`SCHEDULER_AGENT_SESSION_LINK_FAILED: run ${context.runId} is unavailable or already linked`)
      }
    }
    const headlessOptions = {
      sessionId: schedulerSessionIdForJob(job.id),
      ...(context?.runId && agentSessionId
        ? {
            run: { jobId: job.id, runId: context.runId },
            agentSessionId,
            onAgentSessionReady: () => linkRunAgentSession(agentSessionId),
          }
        : {}),
      parentSessionId: job.parentSessionId,
      ...(context?.signal ? { signal: context.signal } : {}),
      ...(context?.suppressDelivery ? { suppressDelivery: true } : {}),
      ...(skillRefs.length > 0 ? { skillRefs } : {}),
      ...(job.channelType && job.channelTarget
        ? {
            channelContext: {
              channel: job.channelType,
              chatKey: job.channelTarget,
              triggerMessageId: schedulerSessionIdForJob(job.id),
            },
          }
        : {}),
    }
    const runHeadlessAgent = async (instruction: string) => {
      return deps.runHeadlessAgent(instruction, headlessOptions)
    }
    if (job.unattended) {
      deps.grantUnattendedApproval?.(schedulerSessionIdForJob(job.id))
    }
    if (isGeekNewsInsightsJob(job)) {
      if (!deps.jobStore) throw new Error('GeekNews scheduler job requires a job store')
      const totalUsage: TokenUsage = { inputTokens: 0, outputTokens: 0 }
      let incomplete: { failureReason?: string } | undefined
      const result = await runGeekNewsInsightsJob(job, {
        signal: context?.signal,
        runAgent: async (instruction) => {
          const result = normalizeExecutorResult(await runHeadlessAgent(instruction))
          totalUsage.inputTokens += result.usage.inputTokens
          totalUsage.outputTokens += result.usage.outputTokens
          if (result.outcome === 'incomplete') {
            incomplete = result.failureReason
              ? { failureReason: result.failureReason }
              : {}
          }
          return result.output
        },
        ...(context?.suppressDelivery
          ? {}
          : { onStatus: (message: string) => notifyJobProgress(deps, job, message) }),
      })
      context?.signal?.throwIfAborted()
      if (!result) return resultWithUsage(undefined, totalUsage, incomplete)
      if (incomplete) {
        const output = result.output?.trim()
        if (!output) return resultWithUsage(undefined, totalUsage, incomplete)
        if (job.channelType && job.channelTarget && !context?.suppressDelivery) {
          const channel = deps.channelRegistry.get(job.channelType)
          const channelId = channelIdFromSessionKey(job.channelType, job.channelTarget)
          const safeResponse = channelSafeAgentResponse(output)
          const delivered = await deliverOrQueueChannelMessage(
            deps,
            job,
            channel,
            channelId,
            safeResponse.text,
            context?.runId ?? null,
          )
          return resultWithUsage(delivered, totalUsage, incomplete)
        }
        return resultWithUsage(output, totalUsage, incomplete)
      }
      if (!result.hasNewItems) {
        commitMetadata(deps, job, result.metadata)
        return resultWithUsage(undefined, totalUsage)
      }

      const output = result.output?.trim()
      if (!output) return resultWithUsage(undefined, totalUsage)

      if (job.channelType && job.channelTarget && !context?.suppressDelivery) {
        const channel = deps.channelRegistry.get(job.channelType)
        const channelId = channelIdFromSessionKey(job.channelType, job.channelTarget)
        const delivered = await deliverOrQueueChannelMessage(
          deps,
          job,
          channel,
          channelId,
          output,
          context?.runId ?? null,
          result.metadata,
        )
        return resultWithUsage(delivered, totalUsage, incomplete)
      }

      if (!context?.suppressDelivery) commitMetadata(deps, job, result.metadata)
      return resultWithUsage(output, totalUsage, incomplete)
    }

    if (job.instruction.startsWith('__internal:')) {
      const kind = job.instruction.slice('__internal:'.length)
      await deps.runInternalJob(kind, job, context?.runId ? { runId: context.runId } : undefined)
      context?.signal?.throwIfAborted()
      return
    }

    const instruction = scheduledInstructionWithSources(job)

    if (job.channelType && job.channelTarget) {
      const channel = deps.channelRegistry.get(job.channelType)
      if (!channel) {
        log.warn(`channel ${job.channelType} unavailable for job ${job.id}; running headless and relying on surface notifications`)
        return runHeadlessAgent(instruction)
      }

      const provider = deps.providerRegistry.getDefault()
      if (!provider) throw new Error('no default provider configured')

      const channelId = channelIdFromSessionKey(job.channelType, job.channelTarget)

      const synthesizedNormalized = {
        message: {
          channelType: job.channelType,
          channelId,
          messageId: `scheduler-${job.id}`,
          text: instruction,
          timestamp: new Date().toISOString(),
          sender: { id: 'scheduler', name: 'Scheduler' },
        },
        sessionKey: job.channelTarget,
      } as never

      const { sessionId, previousMessages } = await deps.sessionResolver.resolveFork(
        synthesizedNormalized,
        provider,
        job.parentSessionId ?? undefined,
      )
      linkRunAgentSession(sessionId)

      const deliveryTracker = new ScheduledDeliveryTracker()
      const terminationTracker = createScheduledAgentTerminationTracker()
      context?.signal?.throwIfAborted()
      const responseText = await deps.channelAgentExecutor.run(
        { text: instruction, messageId: `scheduler-${job.id}` },
        provider,
        deps.autonomy,
        sessionId,
        previousMessages,
        undefined,
        undefined,
        undefined,
        context?.signal,
        undefined,
        { channel: job.channelType, chatKey: job.channelTarget, triggerMessageId: schedulerSessionIdForJob(job.id) },
        undefined,
        (event) => {
          terminationTracker.consume(event)
          return deliveryTracker.consume(event)
        },
        skillRefs.length > 0 ? { skillRefs } : undefined,
      )

      context?.signal?.throwIfAborted()
      const termination = terminationTracker.finish()
      const kind = termination.stopReason?.kind
      if (kind === 'error' || kind === 'cancelled') {
        return scheduledAgentExecutionResult({ rawOutput: '', ...termination })
      }

      const safeResponse = channelSafeAgentResponse(responseText)
      const text = safeResponse.text.trim()
      const outcome = scheduledAgentExecutionResult({
        rawOutput: responseText,
        output: text,
        forceIncomplete: safeResponse.internalFallback,
        ...termination,
      })
      if (deliveryTracker.shouldSuppress() || !text) {
        if (!outcome.outcome && !outcome.usage && !outcome.stopReason) return
        const { output: _quietOutput, ...evidence } = outcome
        return evidence
      }
      if (context?.suppressDelivery) return outcome

      const delivered = await deliverOrQueueChannelMessage(
        deps,
        job,
        channel,
        channelId,
        text,
        context?.runId ?? null,
      )
      return { ...outcome, output: delivered }
    }

    log.info(`headless execution for job ${job.id} (no channel binding)`)
    if (!context?.suppressDelivery) {
      await notifyJobProgress(
        deps,
        job,
        `[예약 작업 진행] ${job.name}\n스케줄러가 백그라운드 실행을 시작했습니다.`,
      )
    }
    return runHeadlessAgent(instruction)
  }
}
