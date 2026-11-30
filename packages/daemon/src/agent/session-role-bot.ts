const MAX_SESSIONS = 2000
const bots = new Map<string, string>()

export function recordSessionRoleBot(sessionId: string, botId: string | undefined): void {
  bots.delete(sessionId)
  const id = botId?.trim()
  if (!id) return
  bots.set(sessionId, id)
  while (bots.size > MAX_SESSIONS) {
    const oldest = bots.keys().next().value
    if (oldest === undefined) break
    bots.delete(oldest)
  }
}

export function sessionRoleBot(sessionId: string | undefined): string | undefined {
  return sessionId ? bots.get(sessionId) : undefined
}

export function resetSessionRoleBots(): void {
  bots.clear()
}
