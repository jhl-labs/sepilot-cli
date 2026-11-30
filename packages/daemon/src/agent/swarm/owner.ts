import { createHash } from 'node:crypto'
import { resolve } from 'node:path'
import { daemonDataDir } from '../../storage/home.js'

export const SWARM_TMUX_OWNER_OPTION = '@sepilotd_owner'

export function swarmTmuxOwner(dataDir: string = daemonDataDir()): string {
  return createHash('sha256').update(resolve(dataDir)).digest('hex').slice(0, 16)
}
