import { ApiHttpError } from '@sepilotd/api-client'
import { DaemonClient } from '../client/http.js'
import { exitWithError } from '../output/formatter.js'

const FULL_SESSION_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const PAGE_SIZE = 100
const MAX_PAGES = 20

export class SessionRefAmbiguousError extends Error {}

export interface SessionRef {
  id: string
  exists: boolean
}

export async function resolveSessionRef(
  client: Pick<DaemonClient, 'session' | 'sessions'>,
  ref: string,
): Promise<SessionRef> {
  const cleaned = ref.trim().replace(/…$/u, '')
  if (await sessionExists(client, cleaned)) return { id: cleaned, exists: true }
  if (FULL_SESSION_ID.test(cleaned) || cleaned.length < 4) return { id: cleaned, exists: false }

  const matches: string[] = []
  for (let page = 1; page <= MAX_PAGES; page += 1) {
    const items = (await client.sessions(undefined, { page, perPage: PAGE_SIZE })).items ?? []
    for (const session of items) {
      if (session.id.startsWith(cleaned)) matches.push(session.id)
    }
    if (items.length < PAGE_SIZE) break
  }
  if (matches.length === 1) return { id: matches[0]!, exists: true }
  if (matches.length > 1) {
    throw new SessionRefAmbiguousError(`Session id ${cleaned} matches ${matches.length} sessions (${matches.slice(0, 5).join(', ')}${matches.length > 5 ? ', …' : ''}); type more of it.`)
  }
  return { id: cleaned, exists: false }
}

async function sessionExists(client: Pick<DaemonClient, 'session'>, id: string): Promise<boolean> {
  try {
    await client.session(id)
    return true
  } catch (err) {
    if (err instanceof ApiHttpError && (err.status === 404 || err.status === 400)) return false
    throw err
  }
}

export function withSessionRef<Options extends { url?: string } | undefined, Rest extends unknown[]>(
  action: (id: string, options: Options, ...rest: Rest) => unknown,
): (id: string, options: Options, ...rest: Rest) => Promise<void> {
  return async (id, options, ...rest) => {
    let resolved = id
    try {
      resolved = (await resolveSessionRef(new DaemonClient(options?.url), id)).id
    } catch (err) {
      if (err instanceof SessionRefAmbiguousError) exitWithError(err.message)
    }
    const withRef = resolved === id ? options : ({ ...options, typedSessionRef: id } as Options)
    await action(resolved, withRef, ...rest)
  }
}
