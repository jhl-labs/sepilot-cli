import { closestMatch } from '../../../utils/closest-match.js'

const CLAUDE_CODE_EQUIVALENTS: Record<string, string> = {
  '/permissions': '/approvals lists pending approvals and /privilege sets autonomy; tool rules live in policies.yaml (sepilot policy), and `sepilot permissions import-claude` converts Claude Code rules.',
  '/agents': 'user-defined agents are managed with `sepilot agents list|create|delete` in a shell; /bot picks a role bot and /subagent dispatches one.',
  '/bashes': '/tasks shows background work; /jobs manages durable jobs.',
  '/add-dir': 'a session works in one workspace; start sepilot in a folder that contains both.',
  '/login': '/provider configures model providers and their keys.',
  '/logout': '/provider configures model providers and their keys.',
  '/upgrade': 'run `sepilot upgrade` in a shell.',
  '/release-notes': 'run `sepilot version --check` in a shell.',
  '/security-review': '/review reviews the current changes read-only; ask it to focus on security.',
  '/ide': 'editors connect through `sepilot acp` (Agent Client Protocol).',
  '/terminal-setup': 'no setup needed: Ctrl+J inserts a newline.',
  '/plugin': '/skills and /mcp manage skills and MCP servers.',
  '/sandbox': '/privilege sets what tools may do without asking.',
  '/vim': 'the composer has no vim mode; /editor (Ctrl+X E) opens the message in $VISUAL or $EDITOR, which can be vim.',
  '/bug': 'there is no built-in report; include `sepilot version` and `sepilot doctor` output and the session id (/status), and `sepilot trace <session>` shows what the run did.',
}

export function unknownCommandMessage(alias: string, knownAliases: readonly string[]): string {
  const typed = alias.toLowerCase()
  const equivalent = CLAUDE_CODE_EQUIVALENTS[typed]
  if (equivalent) return `${alias} is a Claude Code command; in sepilot ${equivalent}`
  const suggestion = closestMatch(typed, knownAliases)
  if (suggestion) return `Unknown command: ${alias}. Did you mean ${suggestion}? (/help lists commands)`
  return `Unknown command: ${alias}. Use /help or /commands.`
}
