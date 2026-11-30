import { resolve } from 'node:path'
import { resolveSepilotdDataDir } from '@sepilotd/api-client/node'

interface DaemonStorageConfiguration {
  dataDir: string
  domainHome: string
  generation: number
}

let configuredStorage: DaemonStorageConfiguration | undefined
let storageGeneration = 0

function envPath(name: 'SEPILOTD_HOME'): string | undefined {
  const value = process.env[name]?.trim()
  return value ? resolve(value) : undefined
}

export function daemonDataDir(): string {
  return configuredStorage?.dataDir ?? resolveSepilotdDataDir()
}

export function sepilotdHome(): string {
  return envPath('SEPILOTD_HOME')
    ?? configuredStorage?.domainHome
    ?? daemonDataDir()
}

export function configureDaemonStorage(input: {
  dataDir: string
  domainHome: string
}): () => void {
  const generation = ++storageGeneration
  configuredStorage = {
    dataDir: resolve(input.dataDir),
    domainHome: resolve(input.domainHome),
    generation,
  }

  return () => {
    if (configuredStorage?.generation === generation) {
      configuredStorage = undefined
    }
  }
}
