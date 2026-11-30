import { accessSync, constants, lstatSync, readlinkSync, statSync } from 'node:fs'
import { delimiter, extname, isAbsolute, resolve } from 'node:path'

export interface ExecutableResolution {
  path: string
  linkTarget?: string
}

export interface ExecutableResolutionOptions {
  cwd?: string
  env?: NodeJS.ProcessEnv
  platform?: NodeJS.Platform
}

function pathEntries(env: NodeJS.ProcessEnv, platform: NodeJS.Platform): string[] {
  const key = platform === 'win32'
    ? Object.keys(env).find((name) => name.toLowerCase() === 'path')
    : 'PATH'
  const value = key ? env[key] : undefined
  return (value ?? '').split(platform === 'win32' ? ';' : delimiter).filter(Boolean)
}

function candidateNames(executable: string, platform: NodeJS.Platform): string[] {
  if (platform !== 'win32') return [executable]
  return extname(executable)
    ? [executable, `${executable}.com`, `${executable}.exe`]
    : [`${executable}.com`, `${executable}.exe`]
}

function describeFile(file: string, platform: NodeJS.Platform): ExecutableResolution | undefined {
  let link
  try {
    link = lstatSync(file)
  } catch {
    return undefined
  }
  if (link.isSymbolicLink()) {
    try {
      return { path: file, linkTarget: readlinkSync(file) }
    } catch {
      return { path: file }
    }
  }
  if (!link.isFile()) return undefined
  if (platform !== 'win32') {
    try {
      accessSync(file, constants.X_OK)
      if (!statSync(file).isFile()) return undefined
    } catch {
      return undefined
    }
  }
  return { path: file }
}

export function resolveExecutableOnHost(
  executable: string,
  options: ExecutableResolutionOptions = {},
): ExecutableResolution | undefined {
  const platform = options.platform ?? process.platform
  const cwd = options.cwd ?? process.cwd()
  const names = candidateNames(executable, platform)
  const hasDirectory = platform === 'win32' ? /[\\/]/.test(executable) : executable.includes('/')
  const directories = hasDirectory
    ? [cwd]
    : [...(platform === 'win32' ? [cwd] : []), ...pathEntries(options.env ?? process.env, platform)]
  for (const directory of directories) {
    if (!hasDirectory && !isAbsolute(directory)) continue
    for (const name of names) {
      const found = describeFile(resolve(directory, name), platform)
      if (found) return found
    }
  }
  return undefined
}

export function describeExecutableResolution(
  executable: string,
  resolution: ExecutableResolution | undefined,
): string | undefined {
  if (!resolution) return undefined
  const target = resolution.linkTarget ? ` (link to ${resolution.linkTarget})` : ''
  return `[executable ${executable} resolved on this host to ${resolution.path}${target}]`
}
