import type { DaemonArtifact, DaemonSessionDetail } from '@sepilotd/api-client'
import type { DaemonClient } from '../../../client/http.js'
import { resolveSessionRef } from '../../../commands/session-ref.js'
import { sessionWorkspaceLoadError } from '../../utils/session-workspace.js'

export type SessionOpenResult =
  | { ok: true; session: DaemonSessionDetail; artifacts: DaemonArtifact[] }
  | { ok: false; error: string }

export async function openSessionForWorkspace(
  client: Pick<DaemonClient, 'session' | 'sessions' | 'sessionArtifacts'>,
  ref: string,
  workspaceRoot: string,
): Promise<SessionOpenResult> {
  const resolved = await resolveSessionRef(client, ref)
  if (!resolved.exists) return { ok: false, error: `Session not found: ${resolved.id}` }
  const [session, artifacts] = await Promise.all([
    client.session(resolved.id),
    client.sessionArtifacts(resolved.id).catch(() => [] as DaemonArtifact[]),
  ])
  const workspaceError = sessionWorkspaceLoadError(session, workspaceRoot)
  return workspaceError ? { ok: false, error: workspaceError } : { ok: true, session, artifacts }
}
