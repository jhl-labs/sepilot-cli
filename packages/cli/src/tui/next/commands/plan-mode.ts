export type PlanCommand =
  | { kind: 'enter'; prompt?: string }
  | { kind: 'exit' }
  | { kind: 'status' }

export function parsePlanCommand(args: string, planModeActive: boolean): PlanCommand {
  const text = args.trim()
  if (/^(off|exit|stop)$/i.test(text)) return { kind: 'exit' }
  if (!text) return planModeActive ? { kind: 'status' } : { kind: 'enter' }
  return { kind: 'enter', prompt: text }
}

export { buildExecutePlanPrompt } from '@sepilotd/api-client'

export const PLAN_MODE_ENTERED_NOTICE = [
  'Plan mode on: the agent reads and investigates but does not change files or run side effects.',
  'Describe the task; when the plan looks right, /build [adjustments] approves it and starts implementation.',
  '/plan off leaves plan mode without executing.',
].join('\n')
