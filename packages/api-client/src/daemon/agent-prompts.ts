export const PLAN_AGENT_ID = 'plan'
export const BUILD_AGENT_ID = 'build'

export function isPlanAgentId(agentId: string | null | undefined): boolean {
  return agentId === PLAN_AGENT_ID
}

export function buildExecutePlanPrompt(extraInstructions = ''): string {
  const extra = extraInstructions.trim()
  return [
    'The plan you proposed above is approved. Leave planning and implement it now, step by step, verifying each change.',
    ...(extra ? [`Adjustments from the user: ${extra}`] : []),
  ].join('\n')
}

export function buildInitPrompt(extraInstructions = ''): string {
  const extra = extraInstructions.trim()
  return [
    'Analyze this repository and create or update an AGENTS.md file at the workspace root that helps future agent sessions work here.',
    'If AGENTS.md or CLAUDE.md already exists, improve it in place and keep accurate existing guidance instead of rewriting it.',
    'Cover: build, lint, typecheck and test commands (including how to run a single test); the high-level architecture and where key code lives; project-specific conventions and gotchas that are not obvious from reading a few files.',
    'Read the real build files, CI configuration, README and existing agent rule files (.cursor/rules, .github/copilot-instructions.md, .claude/rules) before writing. Do not invent commands you have not verified exist.',
    'Keep it concise and skimmable. Do not list every file, do not add generic advice, and never include secrets, user names, host names or IP addresses.',
    ...(extra ? [`Additional instructions from the user: ${extra}`] : []),
  ].join('\n')
}

export function buildReviewPrompt(extraInstructions = ''): string {
  const extra = extraInstructions.trim()
  return [
    'Review the current uncommitted changes in this repository (staged, unstaged and untracked files). If there are none, review the most recent commit instead and say so.',
    'Report findings first, most severe first: correctness bugs, regressions, security problems and missing or weak tests. Give each one a file:line reference, the concrete failure scenario, and a specific fix.',
    'Then note risky design choices briefly. Verify claims against the code before reporting them; do not pad the review with style nits or generic advice.',
    'This is a review only: do not modify files.',
    ...(extra ? [`Focus from the user: ${extra}`] : []),
  ].join('\n')
}
