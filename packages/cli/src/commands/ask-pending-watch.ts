import chalk from 'chalk'
import type { DaemonSessionDetail } from '@sepilotd/api-client'
import {
  formatApprovalDecisionHint,
  formatQuestionAnswerHint,
  redactTerminalPreview,
} from '../utils/chat-stream-printer.js'

export interface PendingInteractionWatch {
  stop(): void
}

export interface PendingInteractionWatchOptions {
  intervalMs?: number
  write?: (text: string) => void
}

const PREVIEW_LIMIT = 220

function approvalPreview(tool: string, input: Record<string, unknown>): string {
  const args = JSON.stringify(input)
  const preview = `${tool}(${args.length > PREVIEW_LIMIT ? `${args.slice(0, PREVIEW_LIMIT)}…` : args})`
  return redactTerminalPreview(preview)
}

export function describeNewPendingInteractions(
  detail: Pick<DaemonSessionDetail, 'pendingApprovals' | 'pendingQuestions'>,
  sessionId: string,
  announced: Set<string>,
): string {
  const lines: string[] = []
  for (const approval of detail.pendingApprovals ?? []) {
    const key = `approval:${approval.requestId}`
    if (announced.has(key)) continue
    announced.add(key)
    const hint = formatApprovalDecisionHint('cli', sessionId, approval.requestId)
      .split(' or ')
      .map((command) => `\`${command}\``)
      .join(' or ')
    lines.push(chalk.yellow(`\n[approval: ${approvalPreview(approval.tool, approval.input)}]`), chalk.gray(`  decide with: ${hint}`))
  }
  for (const question of detail.pendingQuestions ?? []) {
    const key = `question:${question.id}`
    if (announced.has(key)) continue
    announced.add(key)
    const choices = question.choices?.length ? ` choices: ${question.choices.join(' · ')}` : ''
    lines.push(
      chalk.yellow(`\n[question] ${redactTerminalPreview(question.prompt).slice(0, PREVIEW_LIMIT)}${choices}`),
      chalk.gray(`  answer with: ${formatQuestionAnswerHint('cli', sessionId, question.id)}`),
    )
  }
  return lines.length > 0 ? `${lines.join('\n')}\n` : ''
}

export function watchPendingInteractions(
  client: { session(id: string): Promise<Pick<DaemonSessionDetail, 'pendingApprovals' | 'pendingQuestions'>> },
  sessionId: string,
  options: PendingInteractionWatchOptions = {},
): PendingInteractionWatch {
  const write = options.write ?? ((text: string) => { process.stderr.write(text) })
  const announced = new Set<string>()
  let stopped = false
  let polling = false
  const poll = async () => {
    if (stopped || polling) return
    polling = true
    try {
      const text = describeNewPendingInteractions(await client.session(sessionId), sessionId, announced)
      if (text && !stopped) write(text)
    } catch {
    } finally {
      polling = false
    }
  }
  const timer = setInterval(() => { void poll() }, options.intervalMs ?? 1500)
  timer.unref?.()
  return {
    stop() {
      stopped = true
      clearInterval(timer)
    },
  }
}
