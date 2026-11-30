import type { AgentEvent } from '@sepilotd/core'
import type { SessionWatchBroker } from '../runtime/session-watch.js'

export type QuestionRequestEvent = Extract<AgentEvent, { type: 'question_request' }>

export function relaySessionQuestions(
  broker: Pick<SessionWatchBroker, 'subscribe'> | undefined,
  sessionId: string,
  emit: (event: QuestionRequestEvent) => void,
): () => void {
  if (!broker) return () => {}
  return broker.subscribe(sessionId, (change) => {
    if (change.type !== 'question_requested') return
    emit({
      type: 'question_request',
      questionId: change.question.id,
      prompt: change.question.prompt,
      choices: change.question.choices,
    })
  })
}
