import type { DaemonContextUsageSnapshot } from '@sepilotd/api-client'

export interface ContextMapSessionFacts {
  sessionId: string
  messageCount: number
  providerModel: string
  mode: string
  privilege: string
}

const BAR_WIDTH = 24

function formatTokens(value: number): string {
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`
  if (value >= 10_000) return `${Math.round(value / 1_000)}k`
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}k`
  return String(Math.max(0, Math.round(value)))
}

function share(tokens: number, window: number): number {
  return window > 0 ? tokens / window : 0
}

function bar(fraction: number): string {
  const clamped = Math.min(1, Math.max(0, fraction))
  const filled = Math.round(clamped * BAR_WIDTH)
  return `${'█'.repeat(filled)}${'░'.repeat(BAR_WIDTH - filled)}`
}

function percent(fraction: number): string {
  const value = fraction * 100
  return value > 0 && value < 0.1 ? '<0.1%' : `${value.toFixed(1)}%`
}

function sessionLines(facts: ContextMapSessionFacts): string[] {
  return [
    `Session   ${facts.sessionId}`,
    `Messages  ${facts.messageCount}`,
    `Model     ${facts.providerModel}`,
    `Mode      ${facts.mode} · privilege ${facts.privilege}`,
  ]
}

export function formatContextMap(
  facts: ContextMapSessionFacts,
  snapshot: DaemonContextUsageSnapshot,
): string {
  const window = snapshot.contextWindow
  const labelWidth = Math.max(8, ...snapshot.categories.map((category) => category.label.length))
  const rows = snapshot.categories
    .filter((category) => category.estimatedTokens > 0)
    .sort((left, right) => right.estimatedTokens - left.estimatedTokens)
    .map((category) => {
      const fraction = share(category.estimatedTokens, window)
      const detail = category.detail ? `  ${category.detail}` : ''
      return `  ${category.label.padEnd(labelWidth)} ${formatTokens(category.estimatedTokens).padStart(6)}  ${percent(fraction).padStart(6)}${detail}`
    })
  const windowSource = snapshot.model.contextWindowSource === 'fallback' ? ' (fallback size)' : ''
  const lines = [
    'Context Map',
    ...sessionLines(facts),
    '',
    `${bar(share(snapshot.usedTokens, window))}  ${formatTokens(snapshot.usedTokens)} / ${formatTokens(window)} tokens (${percent(share(snapshot.usedTokens, window))})${windowSource}`,
    ...rows,
    `  ${'Reserved output'.padEnd(labelWidth)} ${formatTokens(snapshot.reservedOutputTokens).padStart(6)}`,
    `  ${'Free'.padEnd(labelWidth)} ${formatTokens(snapshot.freeTokens).padStart(6)}  ${percent(share(snapshot.freeTokens, window)).padStart(6)}`,
  ]
  if (snapshot.dynamicContext.length > 0) {
    lines.push('', `Not counted (added per request): ${snapshot.dynamicContext.join(', ')}`)
  }
  lines.push(`Estimate: ${snapshot.estimator.calibrated ? 'calibrated' : 'uncalibrated'} ${snapshot.estimator.charsPerToken.toFixed(2)} chars/token. /compact [focus] frees conversation space.`)
  return lines.join('\n')
}

export function formatContextMapUnavailable(
  facts: ContextMapSessionFacts,
  usedTokens: number,
  reason: string,
): string {
  return [
    'Context Map',
    ...sessionLines(facts),
    `Tokens    ${usedTokens.toLocaleString()} (session total)`,
    `Breakdown unavailable: ${reason}`,
  ].join('\n')
}
