import { homedir } from 'node:os'
import { join, resolve } from 'node:path'

export const SEPILOTD_DATA_DIR_ENV = 'SEPILOTD_DATA_DIR'

const DEFAULT_DATA_DIRNAME = '.sepilotd'

export interface ResolveSepilotdDataDirOptions {
  env?: Readonly<Record<string, string | undefined>>
  homeDir?: string
}

export function defaultSepilotdDataDir(homeDir: string = homedir()): string {
  return join(homeDir, DEFAULT_DATA_DIRNAME)
}

export function resolveSepilotdDataDir(options: ResolveSepilotdDataDirOptions = {}): string {
  const explicit = (options.env ?? process.env)[SEPILOTD_DATA_DIR_ENV]?.trim()
  return explicit ? resolve(explicit) : defaultSepilotdDataDir(options.homeDir)
}
