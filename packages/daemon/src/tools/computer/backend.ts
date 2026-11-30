import { createLinuxX11Backend } from './linux.js'
import { createMacosBackend } from './macos.js'
import type { ComputerBackend } from './types.js'

const backends = new Map<NodeJS.Platform, ComputerBackend>()

export function resolveNativeComputerBackend(
  platform: NodeJS.Platform = process.platform,
): ComputerBackend | null {
  if (platform !== 'linux' && platform !== 'darwin') return null
  let backend = backends.get(platform)
  if (!backend) {
    backend = platform === 'linux' ? createLinuxX11Backend() : createMacosBackend()
    backends.set(platform, backend)
  }
  return backend
}

export function isComputerUsePlatform(platform: NodeJS.Platform = process.platform): boolean {
  return platform === 'win32' || platform === 'linux' || platform === 'darwin'
}
