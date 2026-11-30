import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdir, readdir, readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { resolve } from 'node:path'
import { parseAppNetworkPolicy, SANDBOX_PROXY_FORWARDER, SANDBOX_PROXY_PORT } from './egress-proxy.js'
import { which } from './exec.js'

export interface AppSandboxOptions {
  display: string
  home: string
  env: NodeJS.ProcessEnv
  hide: string[]
  runtimeDir: string
  network?: boolean
  proxySocket?: string
}

export type AppSandboxMode = 'auto' | 'bubblewrap' | 'container' | 'none'

const PASSED_ENV = [
  'DISPLAY',
  'DBUS_SESSION_BUS_ADDRESS',
  'NO_AT_BRIDGE',
  'GDK_BACKEND',
  'QT_QPA_PLATFORM',
  'XDG_SESSION_TYPE',
  'PATH',
  'LANG',
  'LANGUAGE',
  'LC_ALL',
  'LC_CTYPE',
  'TZ',
  'XDG_DATA_DIRS',
  'XDG_CONFIG_DIRS',
]

export function isolatedAppEnv(env: NodeJS.ProcessEnv, names: readonly string[] = PASSED_ENV): Record<string, string> {
  const out: Record<string, string> = {}
  for (const name of names) {
    const value = env[name]
    if (value !== undefined) out[name] = value
  }
  return out
}

export function parseAppSandboxMode(value: string | undefined): AppSandboxMode {
  const normalized = value?.trim().toLowerCase()
  if (normalized === 'none' || normalized === 'off') return 'none'
  if (normalized === 'bubblewrap' || normalized === 'bwrap') return 'bubblewrap'
  if (normalized === 'container' || normalized === 'docker') return 'container'
  return 'auto'
}

export function parseAppNetwork(value: string | undefined): boolean {
  return parseAppNetworkPolicy(value).mode === 'on'
}

export function hiddenPaths(env: NodeJS.ProcessEnv): string[] {
  const paths = new Set<string>([resolve(homedir()), '/root'])
  const uid = typeof process.getuid === 'function' ? process.getuid() : null
  if (uid !== null) paths.add(`/run/user/${uid}`)
  if (env.HOME) paths.add(resolve(env.HOME))
  if (env.SEPILOTD_DATA_DIR) paths.add(resolve(env.SEPILOTD_DATA_DIR))
  if (env.SEPILOTD_HOME) paths.add(resolve(env.SEPILOTD_HOME))
  return [...paths].filter((path) => path !== '/' && existsSync(path))
}

export function buildAppSandboxArgv(command: string, args: readonly string[], options: AppSandboxOptions): string[] {
  const displayNumber = options.display.replace(/^:/, '').split('.')[0]
  const xSocket = `/tmp/.X11-unix/X${displayNumber}`
  const argv = [
    '--die-with-parent',
    '--new-session',
    '--unshare-user-try',
    '--unshare-pid',
    '--unshare-uts',
    ...(options.network === false ? ['--unshare-net'] : []),
    '--clearenv',
    '--ro-bind', '/', '/',
    '--dev', '/dev',
    '--proc', '/proc',
    '--tmpfs', '/tmp',
    '--ro-bind', xSocket, xSocket,
  ]
  for (const path of options.hide) argv.push('--tmpfs', path)
  argv.push('--bind', options.runtimeDir, options.runtimeDir)
  argv.push('--bind', options.home, options.home)
  for (const name of PASSED_ENV) {
    const value = options.env[name]
    if (value !== undefined) argv.push('--setenv', name, value)
  }
  const proxied = options.network === false && options.proxySocket !== undefined
  if (proxied) {
    const proxyUrl = `http://127.0.0.1:${SANDBOX_PROXY_PORT}`
    for (const name of ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']) {
      argv.push('--setenv', name, proxyUrl)
    }
  }
  argv.push(
    '--setenv', 'HOME', options.home,
    '--setenv', 'XDG_RUNTIME_DIR', options.runtimeDir,
    '--setenv', 'SEPILOTD_SANDBOX', 'bubblewrap',
    '--chdir', options.home,
    '--',
    ...(proxied
      ? ['sh', '-c', 'python3 -c "$0" "$1" & sleep 0.3; shift; exec "$@"', SANDBOX_PROXY_FORWARDER, options.proxySocket!, command, ...args]
      : [command, ...args]),
  )
  return argv
}

let probe: Promise<boolean> | null = null

export function bubblewrapWorks(): Promise<boolean> {
  probe ??= (async () => {
    if (!(await which('bwrap'))) return false
    return new Promise<boolean>((done) => {
      const child = spawn(
        'bwrap',
        ['--unshare-user-try', '--unshare-pid', '--ro-bind', '/', '/', '--proc', '/proc', '--dev', '/dev', 'true'],
        { stdio: 'ignore' },
      )
      const timer = setTimeout(() => {
        child.kill('SIGKILL')
        done(false)
      }, 5000)
      child.once('error', () => {
        clearTimeout(timer)
        done(false)
      })
      child.once('exit', (code) => {
        clearTimeout(timer)
        done(code === 0)
      })
    })
  })()
  return probe
}

export async function prepareSandboxHome(home: string): Promise<void> {
  await mkdir(home, { recursive: true, mode: 0o700 })
}

export interface NamespacedProcess {
  hostPid: number
  innerPid: number
  comm: string
  display: string | null
}

let processCache: { at: number; processes: NamespacedProcess[] } | null = null
let scans = 0

const CACHE_MS = 1000
const SCAN_CONCURRENCY = 64

export function namespacedProcessScans(): number {
  return scans
}

export function resetNamespacedProcessCache(): void {
  processCache = null
  scans = 0
}

async function describeNamespacedProcess(entry: string): Promise<NamespacedProcess | null> {
  try {
    const status = await readFile(`/proc/${entry}/status`, 'utf8')
    const pids = /^NSpid:\s+(.+)$/m.exec(status)?.[1]?.trim().split(/\s+/).map(Number)
    if (!pids || pids.length < 2) return null
    const environ = await readFile(`/proc/${entry}/environ`, 'utf8').catch(() => '')
    return {
      hostPid: Number(entry),
      innerPid: pids.at(-1)!,
      comm: /^Name:\s+(.+)$/m.exec(status)?.[1]?.trim() ?? '',
      display: /(?:^|\0)DISPLAY=([^\0]*)/.exec(environ)?.[1] ?? null,
    }
  } catch {
    return null
  }
}

export async function namespacedProcesses(
  neededInnerPid?: number,
  now: () => number = () => Date.now(),
): Promise<NamespacedProcess[]> {
  if (
    processCache &&
    now() - processCache.at < CACHE_MS &&
    (neededInnerPid === undefined || processCache.processes.some((process) => process.innerPid === neededInnerPid))
  ) {
    return processCache.processes
  }
  scans++
  let entries: string[] = []
  try {
    entries = (await readdir('/proc')).filter((entry) => /^\d+$/.test(entry))
  } catch {
    entries = []
  }
  const processes: NamespacedProcess[] = []
  for (let index = 0; index < entries.length; index += SCAN_CONCURRENCY) {
    const batch = await Promise.all(entries.slice(index, index + SCAN_CONCURRENCY).map(describeNamespacedProcess))
    for (const process of batch) if (process) processes.push(process)
  }
  processCache = { at: now(), processes }
  return processes
}

export async function isHostProcessOnDisplay(pid: number, display: string): Promise<boolean> {
  if (!display) return false
  try {
    const environ = await readFile(`/proc/${pid}/environ`, 'utf8')
    return /(?:^|\0)DISPLAY=([^\0]*)/.exec(environ)?.[1] === display
  } catch {
    return false
  }
}

export function resolveSandboxedWindowOwner(
  processes: readonly NamespacedProcess[],
  innerPid: number,
  display: string,
  windowClasses: readonly string[],
): { pid: number | null; processName: string } | null {
  let candidates = processes.filter((process) => process.innerPid === innerPid && process.display === display)
  if (candidates.length === 0) return null
  if (candidates.length > 1 && windowClasses.length > 0) {
    const classes = windowClasses.map((name) => name.toLowerCase())
    const byClass = candidates.filter((process) => {
      const comm = process.comm.toLowerCase()
      return comm.length > 0 && classes.some((name) => name === comm || name.slice(0, 15) === comm)
    })
    if (byClass.length > 0) candidates = byClass
  }
  if (candidates.length === 1) return { pid: candidates[0]!.hostPid, processName: candidates[0]!.comm }
  const names = new Set(candidates.map((process) => process.comm))
  return names.size === 1 ? { pid: null, processName: candidates[0]!.comm } : null
}
