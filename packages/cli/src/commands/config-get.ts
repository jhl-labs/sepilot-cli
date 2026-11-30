import type { DaemonConfig } from '@sepilotd/api-client'
import { DaemonClient } from '../client/http.js'
import { exitWithError, output } from '../output/formatter.js'

export function readConfigPath(config: DaemonConfig, key: string): unknown {
  let value: unknown = config
  for (const part of key.split('.')) {
    if (value === null || typeof value !== 'object' || !Object.hasOwn(value, part)) return undefined
    value = (value as Record<string, unknown>)[part]
  }
  return value
}

function formatValue(value: unknown): string {
  return typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean'
    ? String(value)
    : JSON.stringify(value, null, 2)
}

export async function configGetCommand(key: string, options: { url?: string }): Promise<void> {
  const value = readConfigPath(await new DaemonClient(options.url).config(), key)
  if (value === undefined) exitWithError(`No config value at ${key}. sepilot config shows the config.`)
  output({ key, value }, (result) => formatValue(result.value))
}
