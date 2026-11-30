import type { SessionEvent, SessionMeta } from '@sepilotd/core'
import { builtinToolSecurityDescriptor } from '../tools/security.js'
import { isLlmTurnForSession } from '../observability/llm-request-event.js'

export interface TurnMemoryPolicy { read: boolean; write: boolean; automaticRead?: boolean; automaticWrite?: boolean }

export function parseTurnMemoryPolicy(value: unknown): Partial<TurnMemoryPolicy> {
  if (!value || typeof value !== 'object') return {}
  const raw = value as Record<string, unknown>
  return { ...(typeof raw.read === 'boolean' ? { read: raw.read } : {}),
    ...(typeof raw.write === 'boolean' ? { write: raw.write } : {}) }
}

export function resolveTurnMemoryPolicy(explicit: unknown, semantic: unknown, fallback = false): TurnMemoryPolicy {
  if (explicit !== undefined && (!explicit || typeof explicit !== 'object' || Array.isArray(explicit)
    || Object.entries(explicit).some(([key, value]) => !['read', 'write'].includes(key) || typeof value !== 'boolean'))) {
    throw new Error('memoryPolicy must contain only boolean read/write fields')
  }
  const caller = parseTurnMemoryPolicy(explicit)
  const intent = parseTurnMemoryPolicy(semantic)
  const uncertain = fallback || (semantic !== undefined && (intent.read === undefined || intent.write === undefined))
  return { read: caller.read !== false && intent.read !== false,
    write: caller.write !== false && intent.write !== false,
    ...(uncertain ? { automaticRead: caller.read === true, automaticWrite: caller.write === true } : {}) }

}

export function isTurnMemoryTool(name: string | undefined): boolean {
  return name?.startsWith('memory.') === true || name?.startsWith('knowledge.') === true
}

export function memoryToolAllowed(name: string, policy: TurnMemoryPolicy): boolean {
  if (!isTurnMemoryTool(name)) return true
  if (builtinToolSecurityDescriptor(name)?.effect === 'observe') return policy.read
  return policy.write && (name === 'memory.remember' || policy.read)
}

export function eventsAllowedForMemory(
  events: SessionEvent[],
  session?: Pick<SessionMeta, 'id' | 'tags' | 'branchOrigin'> | null,
): SessionEvent[] {
  const anchor = session?.branchOrigin?.throughEventId
  const throughIndex = anchor ? events.findLastIndex(event => event.id === anchor) : -1
  const history = throughIndex >= 0 ? events.slice(throughIndex + 1) : events
  const legacyBranchId = !session?.branchOrigin && session?.tags?.some(tag => tag.startsWith('branch:')) ? session.id : undefined
  const branched = Boolean(session?.branchOrigin || legacyBranchId)
  const result: SessionEvent[] = []
  let turn: SessionEvent[] = []
  const flush = () => {
    const excluded = turn.some(event =>
      (event.type === 'user_message' && event.origin !== undefined)
      || (event.type === 'router_decision' && (event.decision.memoryPolicy?.write === false || event.decision.memoryPolicy?.automaticWrite === false)))
    const local = !legacyBranchId || turn.some(event =>
      event.type === 'llm_request' && isLlmTurnForSession(event.turnId, legacyBranchId))
    if (!excluded && local && (!branched || turn[0]?.type === 'user_message')) result.push(...turn)
    turn = []
  }
  for (const event of history) {
    if (event.type === 'assistant_message' && event.origin !== undefined) continue
    if (event.type === 'memory_context' && event.origin === 'imported') continue
    if (event.type === 'user_message') flush()
    turn.push(event)
  }
  flush()
  return result
}

export function inheritedMemoryEvidenceIds(
  events: SessionEvent[],
  session: Pick<SessionMeta, 'id' | 'branchOrigin'>,
  ancestorIds: ReadonlySet<string>,
  ancestorEvents: readonly SessionEvent[],
): Set<string> {
  const anchor = session.branchOrigin?.throughEventId
  const throughIndex = anchor ? events.findLastIndex(event => event.id === anchor) : -1
  const known = new Set(ancestorEvents.map(eventIdentity))
  const ancestors = [...ancestorIds]
  const inherited = new Set(events.slice(0, throughIndex + 1).map(event => event.id))
  let turn: SessionEvent[] = []
  const flush = () => {
    const first = turn[0]
    const copiedUser = first?.type === 'user_message' && first.origin === 'imported'
    const requests = turn.filter(event => event.type === 'llm_request')
    const copiedExecution = !session.branchOrigin
      && !requests.some(event => isLlmTurnForSession(event.turnId, session.id))
      && requests.some(event => ancestors.some(id => isLlmTurnForSession(event.turnId, id)))
    for (const event of turn) {
      if (copiedUser || copiedExecution || known.has(eventIdentity(event))
        || (event.type === 'memory_context' && event.origin === 'imported')) inherited.add(event.id)
    }
    turn = []
  }
  for (const event of events.slice(throughIndex + 1)) {
    if (event.type === 'user_message') flush()
    turn.push(event)
  }
  flush()
  return inherited
}

function eventIdentity(event: SessionEvent): string {
  return JSON.stringify([event.id, event.type, event.timestamp])
}
