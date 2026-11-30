import type { RunStopCode, RunStopNextAction, RunStopReason } from '@sepilotd/core'

export type { RunStopCode, RunStopNextAction }

export type RunStopLocale = 'en' | 'ko'

export interface RunStopCardAction {
  kind: RunStopNextAction
  label: string
}

export interface RunStopCardCopy {
  title: string
  body: string
  actions: RunStopCardAction[]
}

interface StopCopyEntry {
  title: string
  body: string
  bodyWithBudget?: string
}

type StopCopyTable = Record<Exclude<RunStopCode, 'completed'>, StopCopyEntry>

const EN_COPY: StopCopyTable = {
  iteration_budget: {
    title: 'Iteration budget exhausted',
    body: 'The run reached its iteration limit before finishing.',
    bodyWithBudget: 'The run used {used} of {budget} iterations before finishing.',
  },
  node_budget: {
    title: 'Step budget exhausted',
    body: 'The run reached its graph step limit before finishing.',
    bodyWithBudget: 'The run used {used} of {budget} graph steps before finishing.',
  },
  observation_budget: {
    title: 'Observation budget exhausted',
    body: 'The run reached its tool-observation limit before finishing.',
    bodyWithBudget: 'The run used {used} of {budget} tool observations before finishing.',
  },
  no_progress: {
    title: 'No progress',
    body: 'The run stopped because recent steps produced no new progress.',
  },
  stuck_repeat: {
    title: 'Repeating the same action',
    body: 'The run stopped after repeating the same failed action.',
  },
  completion_gate: {
    title: 'Completion gate blocked',
    body: 'The reply did not satisfy every acceptance criterion with verified evidence.',
  },
  cost_gate: {
    title: 'Cost gate reached',
    body: 'The run stopped at its cost limit before finishing.',
  },
  spend_budget: {
    title: 'Spend budget exhausted',
    body: 'The run stopped because the spend budget is used up.',
  },
  approval_denied: {
    title: 'Approval denied',
    body: 'A required tool approval was denied, so the run stopped.',
  },
  user_action_required: {
    title: 'Action needed from you',
    body: 'The run stopped because a prerequisite only you can satisfy is missing. Complete it, then resume.',
  },
  approval_timeout: {
    title: 'Waiting for your decision',
    body: 'The run paused because a pending approval or question received no answer in time. Answer it to continue.',
  },
  policy_blocked: {
    title: 'Blocked by policy',
    body: 'The current autonomy or tool policy blocked a required action.',
  },
  wall_clock: {
    title: 'Time limit reached',
    body: 'The run stopped at its wall-clock limit.',
  },
  inactivity: {
    title: 'Run stalled',
    body: 'The agent produced no output for too long and was aborted to release the run slot.',
  },
  user_abort: {
    title: 'Run cancelled',
    body: 'The run was cancelled.',
  },
  client_disconnected: {
    title: 'Connection lost',
    body: 'The client stopped responding or disconnected, so the run was stopped. You can resume it.',
  },
  provider_error: {
    title: 'Provider error',
    body: 'The model provider failed, so the run stopped.',
  },
  agent_incomplete: {
    title: 'Task not completed',
    body: 'The agent reported that it could not finish this task with its current workflow.',
  },
}

const KO_COPY: StopCopyTable = {
  iteration_budget: {
    title: '반복 예산 소진',
    body: '완료 전에 반복 횟수 한도에 도달했습니다.',
    bodyWithBudget: '완료 전에 반복 {budget}회 중 {used}회를 사용했습니다.',
  },
  node_budget: {
    title: '단계 예산 소진',
    body: '완료 전에 그래프 단계 한도에 도달했습니다.',
    bodyWithBudget: '완료 전에 그래프 단계 {budget}회 중 {used}회를 사용했습니다.',
  },
  observation_budget: {
    title: '관찰 예산 소진',
    body: '완료 전에 도구 관찰 한도에 도달했습니다.',
    bodyWithBudget: '완료 전에 도구 관찰 {budget}회 중 {used}회를 사용했습니다.',
  },
  no_progress: {
    title: '진행 없음',
    body: '최근 단계에서 새로운 진전이 없어 실행을 멈췄습니다.',
  },
  stuck_repeat: {
    title: '같은 동작 반복',
    body: '실패한 동작을 반복해서 실행을 멈췄습니다.',
  },
  completion_gate: {
    title: '완료 게이트 차단',
    body: '답변이 모든 수용 기준을 검증된 증거로 충족하지 못했습니다.',
  },
  cost_gate: {
    title: '비용 한도 도달',
    body: '완료 전에 비용 한도에 도달해 실행을 멈췄습니다.',
  },
  spend_budget: {
    title: '지출 예산 소진',
    body: '지출 예산을 모두 사용해 실행을 멈췄습니다.',
  },
  approval_denied: {
    title: '승인 거부됨',
    body: '필요한 도구 승인이 거부되어 실행을 멈췄습니다.',
  },
  user_action_required: {
    title: '사용자 조치 필요',
    body: '사용자만 해결할 수 있는 선행 조건이 없어 실행을 멈췄습니다. 조치 후 이어서 실행하세요.',
  },
  approval_timeout: {
    title: '결정을 기다리는 중',
    body: '대기 중인 승인 또는 질문에 제때 응답이 없어 실행을 일시정지했습니다. 응답하면 이어집니다.',
  },
  policy_blocked: {
    title: '정책으로 차단됨',
    body: '현재 자율성 또는 도구 정책이 필요한 동작을 차단했습니다.',
  },
  wall_clock: {
    title: '시간 제한 도달',
    body: '실행 시간 한도에 도달해 멈췄습니다.',
  },
  inactivity: {
    title: '실행 정지',
    body: '에이전트가 오랫동안 출력을 내지 않아 실행 슬롯을 회수했습니다.',
  },
  user_abort: {
    title: '실행 취소됨',
    body: '실행이 취소되었습니다.',
  },
  client_disconnected: {
    title: '연결 끊김',
    body: '클라이언트가 응답하지 않거나 연결이 끊겨 실행이 멈췄습니다. 이어서 진행할 수 있습니다.',
  },
  provider_error: {
    title: '프로바이더 오류',
    body: '모델 프로바이더가 실패해 실행을 멈췄습니다.',
  },
  agent_incomplete: {
    title: '작업 미완료',
    body: '에이전트가 현재 워크플로로는 이 작업을 끝낼 수 없다고 보고했습니다.',
  },
}

const ACTION_LABELS: Record<RunStopLocale, Record<RunStopNextAction, string>> = {
  en: {
    resume: 'Resume run',
    switch_autonomy: 'Change autonomy',
    approve_pending: 'Answer pending approval',
    raise_budget: 'Retry with a larger budget',
    retry: 'Retry',
    escalate: 'Retry with {target}',
  },
  ko: {
    resume: '이어서 실행',
    switch_autonomy: '자율성 변경',
    approve_pending: '대기 중 승인 처리',
    raise_budget: '예산 늘려 재시도',
    retry: '다시 시도',
    escalate: '{target}(으)로 다시 시도',
  },
}

const ESCALATION_HINT: Record<RunStopLocale, string> = {
  en: 'A deeper workflow ({target}) can explore, plan, validate and review this task; it takes longer.',
  ko: '더 깊은 워크플로({target})가 탐색·계획·검증·리뷰 단계를 거쳐 이 작업을 다시 시도할 수 있습니다. 시간은 더 걸립니다.',
}

export function escalationTarget(reason: RunStopReason): string | undefined {
  const detail = reason.detail
  const target = detail?.escalateBot ?? detail?.escalateMode
  return typeof target === 'string' && target.trim() ? target.trim() : undefined
}

const DEFAULT_ACTIONS: Record<Exclude<RunStopCode, 'completed'>, RunStopNextAction[]> = {
  iteration_budget: ['resume', 'raise_budget'],
  node_budget: ['resume', 'raise_budget'],
  observation_budget: ['resume', 'raise_budget'],
  no_progress: ['retry'],
  stuck_repeat: ['retry'],
  completion_gate: ['resume'],
  cost_gate: ['raise_budget'],
  spend_budget: ['raise_budget'],
  approval_denied: ['switch_autonomy', 'retry'],
  user_action_required: ['resume'],
  approval_timeout: ['approve_pending', 'resume'],
  policy_blocked: ['switch_autonomy'],
  wall_clock: ['resume'],
  inactivity: ['retry'],
  user_abort: ['resume'],
  client_disconnected: ['resume', 'retry'],
  provider_error: ['retry'],
  agent_incomplete: ['retry'],
}

const UNKNOWN_COPY: Record<RunStopLocale, StopCopyEntry> = {
  en: { title: 'Run stopped', body: 'The run stopped before finishing.' },
  ko: { title: '실행 중단', body: '완료 전에 실행이 멈췄습니다.' },
}

function interpolate(template: string, values: Record<string, string | number | undefined>): string {
  return template.replace(/\{(\w+)\}/g, (match, name: string) => {
    const value = values[name]
    return value === undefined || value === null ? match : String(value)
  })
}

export function shouldRenderStopCard(
  reason: RunStopReason | null | undefined,
): reason is RunStopReason {
  return Boolean(reason && reason.code !== 'completed')
}

export function describeModelResponseStop(
  reason: RunStopReason,
  locale: RunStopLocale,
): string | undefined {
  if (reason.code !== 'agent_incomplete') return
  const detail = reason.detail
  switch (detail?.layer) {
    case 'model_output_limit': {
      const tokens = detail.budget?.toLocaleString(locale)
      if (locale === 'ko') {
        return tokens
          ? `모델 응답이 출력 한도(${tokens}토큰)에 도달해 도구 호출이나 답변을 완성하지 못했습니다.`
          : '모델 서비스가 길이 제한으로 도구 호출이나 답변이 완성되기 전에 응답을 중단했습니다.'
      }
      return tokens
        ? `The model reached its ${tokens}-token output limit before completing a tool call or answer.`
        : 'The provider stopped at a length limit before completing a tool call or answer.'
    }
    case 'model_response_filtered':
      return locale === 'ko'
        ? '모델 서비스가 콘텐츠 필터로 응답을 중단했습니다.'
        : 'The provider ended the model response because of a content filter.'
    case 'model_tool_call_incomplete':
      return locale === 'ko'
        ? '마지막 모델 응답에서 도구 호출이 완성되지 않았습니다.'
        : 'The last model response contained an incomplete tool call.'
    case 'model_response_unusable':
      return locale === 'ko'
        ? '마지막 모델 응답에 완성된 도구 호출이나 유효한 답변이 없었습니다.'
        : 'The last model response contained no complete tool call or usable answer.'
  }
}

export function describeStopReason(
  reason: RunStopReason,
  locale: RunStopLocale = 'en',
): RunStopCardCopy {
  if (reason.code === 'completed') {
    return { title: '', body: '', actions: [] }
  }
  const table = locale === 'ko' ? KO_COPY : EN_COPY
  const entry = table[reason.code as Exclude<RunStopCode, 'completed'>] ?? UNKNOWN_COPY[locale]
  const detail = reason.detail ?? {}
  const hasBudget =
    typeof detail.budget === 'number' && typeof detail.used === 'number' && entry.bodyWithBudget
  let body = describeModelResponseStop(reason, locale) ?? (hasBudget
    ? interpolate(entry.bodyWithBudget!, { used: detail.used, budget: detail.budget })
    : entry.body)
  if (detail.tool && (reason.code === 'approval_denied' || reason.code === 'policy_blocked')) {
    body = locale === 'ko' ? `${body} (도구: ${detail.tool})` : `${body} (tool: ${detail.tool})`
  }
  if (reason.code === 'completion_gate' && detail.criteria && detail.criteria.length > 0) {
    body =
      locale === 'ko'
        ? `${body} 미충족: ${detail.criteria.join(', ')}`
        : `${body} Unmet: ${detail.criteria.join(', ')}`
  }
  const target = escalationTarget(reason)
  if (target && (reason.nextActions ?? []).includes('escalate')) {
    body = `${body} ${interpolate(ESCALATION_HINT[locale], { target })}`
  }
  const kinds =
    reason.nextActions && reason.nextActions.length > 0
      ? reason.nextActions
      : DEFAULT_ACTIONS[reason.code as Exclude<RunStopCode, 'completed'>] ?? []
  const labels = ACTION_LABELS[locale]
  const seen = new Set<RunStopNextAction>()
  const actions: RunStopCardAction[] = []
  for (const kind of kinds) {
    if (seen.has(kind) || !labels[kind]) continue
    if (kind === 'escalate' && !target) continue
    seen.add(kind)
    actions.push({ kind, label: interpolate(labels[kind], { target }) })
  }
  return { title: entry.title, body, actions }
}

export const RUN_STOP_CODES: RunStopCode[] = [
  'completed',
  ...(Object.keys(EN_COPY) as Array<Exclude<RunStopCode, 'completed'>>),
]

export function stopCodeFromErrorCode(code: string | undefined): RunStopCode | undefined {
  switch (code) {
    case 'APPROVAL_TIMEOUT':
    case 'QUESTION_TIMEOUT':
      return 'approval_timeout'
    case 'AGENT_INACTIVITY':
      return 'inactivity'
    default:
      return undefined
  }
}
