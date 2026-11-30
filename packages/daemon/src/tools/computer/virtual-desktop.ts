import { spawn, type ChildProcess } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { sessionRoleBot } from '../../agent/session-role-bot.js'
import { firstAvailable, sleep, which } from './exec.js'
import { currentComputerScope, pinnedComputerKey } from './scope.js'
import { ComputerBackendError } from './types.js'

export interface VirtualDesktop {
  display: string
  width: number
  height: number
  windowManager: string | null
  accessibility: boolean
  runtimeDir: string
  env: NodeJS.ProcessEnv
}

export type ComputerTargetMode = 'host' | 'virtual' | 'auto'

const DEFAULT_SIZE = { width: 1440, height: 900 }
const XFCONFD_PATHS = [
  '/usr/lib/x86_64-linux-gnu/xfce4/xfconf/xfconfd',
  '/usr/lib/aarch64-linux-gnu/xfce4/xfconf/xfconfd',
  '/usr/lib/xfce4/xfconf/xfconfd',
  '/usr/libexec/xfconfd',
]
const WINDOW_MANAGERS: Array<{ command: string; args: string[] }> = [
  { command: 'xfwm4', args: ['--compositor=off'] },
  { command: 'openbox', args: [] },
  { command: 'metacity', args: [] },
  { command: 'marco', args: [] },
  { command: 'icewm', args: [] },
  { command: 'fluxbox', args: [] },
  { command: 'jwm', args: [] },
  { command: 'twm', args: [] },
]
const ATSPI_LAUNCHERS = [
  '/usr/libexec/at-spi-bus-launcher',
  '/usr/lib/at-spi2-core/at-spi-bus-launcher',
  '/usr/lib/x86_64-linux-gnu/at-spi2-core/at-spi-bus-launcher',
  '/usr/lib/aarch64-linux-gnu/at-spi2-core/at-spi-bus-launcher',
]
const FIRST_DISPLAY = 90
const DISPLAY_ATTEMPTS = 40

export function parseComputerTargetMode(value: string | undefined): ComputerTargetMode {
  const normalized = value?.trim().toLowerCase()
  return normalized === 'host' || normalized === 'virtual' ? normalized : 'auto'
}

export function parseVirtualDesktopSize(value: string | undefined): { width: number; height: number } {
  const match = /^(\d{3,5})x(\d{3,5})$/.exec(value?.trim() ?? '')
  if (!match) return DEFAULT_SIZE
  const width = Number(match[1])
  const height = Number(match[2])
  if (width < 640 || height < 480 || width > 7680 || height > 4320) return DEFAULT_SIZE
  return { width, height }
}

export function hasUsableHostDisplay(env: NodeJS.ProcessEnv): boolean {
  return Boolean(env.DISPLAY) && env.XDG_SESSION_TYPE !== 'wayland' && !env.WAYLAND_DISPLAY
}

export async function resolveComputerTarget(
  env: NodeJS.ProcessEnv,
  xvfbAvailable: () => Promise<boolean> = async () => Boolean(await which('Xvfb')),
): Promise<'host' | 'virtual'> {
  if (env.SEPILOTD_COMPUTER_DISPLAY) return 'host'
  const mode = parseComputerTargetMode(env.SEPILOTD_COMPUTER_TARGET)
  if (mode !== 'auto') return mode
  if (hasUsableHostDisplay(env)) return 'host'
  return (await xvfbAvailable()) ? 'virtual' : 'host'
}

function isDisplayFree(number: number): boolean {
  return !existsSync(`/tmp/.X11-unix/X${number}`) && !existsSync(`/tmp/.X${number}-lock`)
}

function readFirstLine(child: ChildProcess, timeoutMs: number): Promise<string | null> {
  return new Promise((resolve) => {
    let buffer = ''
    const finish = (value: string | null): void => {
      clearTimeout(timer)
      child.stdout?.off('data', onData)
      resolve(value)
    }
    const onData = (chunk: Buffer): void => {
      buffer += chunk.toString('utf8')
      const newline = buffer.indexOf('\n')
      if (newline >= 0) finish(buffer.slice(0, newline).trim() || null)
    }
    const timer = setTimeout(() => finish(null), timeoutMs)
    child.stdout?.on('data', onData)
    child.once('exit', () => finish(null))
    child.once('error', () => finish(null))
  })
}

export class VirtualDesktopManager {
  private desktop: VirtualDesktop | null = null
  private starting: Promise<VirtualDesktop> | null = null
  private children: ChildProcess[] = []
  private listeners = new Set<(desktop: VirtualDesktop | null) => void>()
  private exitHookInstalled = false
  private runtimeDir: string | null = null

  constructor(private readonly baseEnv: () => NodeJS.ProcessEnv = () => process.env) {}

  current(): VirtualDesktop | null {
    return this.desktop
  }

  onChange(listener: (desktop: VirtualDesktop | null) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  async ensure(): Promise<VirtualDesktop> {
    if (this.desktop) return this.desktop
    this.starting ??= this.start().finally(() => {
      this.starting = null
    })
    return this.starting
  }

  stop(): void {
    for (const child of this.children.splice(0).reverse()) {
      try {
        if (child.pid) process.kill(-child.pid, 'SIGTERM')
        else child.kill('SIGTERM')
      } catch {
        try {
          child.kill('SIGTERM')
        } catch {
        }
      }
    }
    if (this.runtimeDir) {
      try {
        rmSync(this.runtimeDir, { recursive: true, force: true })
      } catch {
      }
      this.runtimeDir = null
    }
    if (this.desktop) {
      this.desktop = null
      for (const listener of this.listeners) listener(null)
    }
  }

  private track(child: ChildProcess): ChildProcess {
    this.children.push(child)
    child.once('error', () => {})
    return child
  }

  private async start(): Promise<VirtualDesktop> {
    if (!(await which('Xvfb'))) {
      throw new ComputerBackendError(
        'An agent-owned virtual desktop needs Xvfb. Install it (for example `sudo apt install xvfb`), or run the daemon inside an X11 desktop session.',
        'DEPENDENCY_MISSING_PERMANENT',
      )
    }
    const base = this.baseEnv()
    const size = parseVirtualDesktopSize(base.SEPILOTD_COMPUTER_VIRTUAL_SIZE)
    const display = await this.startServer(size)
    if (!this.exitHookInstalled) {
      this.exitHookInstalled = true
      process.once('exit', () => this.stop())
    }

    const env: NodeJS.ProcessEnv = {
      ...base,
      DISPLAY: display,
      XDG_SESSION_TYPE: 'x11',
      GDK_BACKEND: 'x11',
      QT_QPA_PLATFORM: 'xcb',
      NO_AT_BRIDGE: '0',
    }
    delete env.WAYLAND_DISPLAY
    delete env.XAUTHORITY
    const runtimeDir = mkdtempSync(join(tmpdir(), 'sepilotd-agent-computer-'))
    this.runtimeDir = runtimeDir
    env.XDG_RUNTIME_DIR = runtimeDir

    const accessibility = await this.startSessionBus(env)

    let windowManager: string | null = null
    for (const candidate of WINDOW_MANAGERS) {
      if (!(await which(candidate.command))) continue
      if (candidate.command === 'xfwm4') this.startXfconf(env)
      const child = this.track(spawn(candidate.command, candidate.args, { env, stdio: 'ignore', detached: true }))
      await sleep(600)
      if (child.exitCode === null) {
        windowManager = candidate.command
        break
      }
    }

    this.desktop = { display, width: size.width, height: size.height, windowManager, accessibility, runtimeDir, env }
    for (const listener of this.listeners) listener(this.desktop)
    return this.desktop
  }

  private async startServer(size: { width: number; height: number }): Promise<string> {
    let lastError = 'no free display number'
    for (let offset = 0; offset < DISPLAY_ATTEMPTS; offset++) {
      const number = FIRST_DISPLAY + offset
      if (!isDisplayFree(number)) continue
      const server = spawn(
        'Xvfb',
        [`:${number}`, '-screen', '0', `${size.width}x${size.height}x24`, '-nolisten', 'tcp'],
        { stdio: 'ignore', detached: true },
      )
      let exited = false
      server.once('exit', () => {
        exited = true
        if (this.children.includes(server)) this.stop()
      })
      server.once('error', (error) => {
        exited = true
        lastError = error.message
      })
      for (let wait = 0; wait < 50 && !exited; wait++) {
        if (existsSync(`/tmp/.X11-unix/X${number}`)) {
          this.track(server)
          return `:${number}`
        }
        await sleep(100)
      }
      if (!exited) server.kill('SIGKILL')
      lastError = `Xvfb did not come up on :${number}`
    }
    throw new ComputerBackendError(
      `The virtual desktop could not start: ${lastError}.`,
      'VIRTUAL_DESKTOP_UNAVAILABLE_TRANSIENT',
    )
  }

  private writeBusConfig(runtimeDir: string): string {
    const path = join(runtimeDir, 'session-bus.conf')
    writeFileSync(
      path,
      [
        '<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-BUS Bus Configuration 1.0//EN"',
        ' "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">',
        '<busconfig>',
        '  <type>session</type>',
        '  <keep_umask/>',
        `  <listen>unix:path=${join(runtimeDir, 'bus')}</listen>`,
        '  <auth>EXTERNAL</auth>',
        '  <policy context="default">',
        '    <allow send_destination="*" eavesdrop="true"/>',
        '    <allow eavesdrop="true"/>',
        '    <allow own="*"/>',
        '  </policy>',
        '</busconfig>',
        '',
      ].join('\n'),
      { mode: 0o600 },
    )
    return path
  }

  private startXfconf(env: NodeJS.ProcessEnv): void {
    if (!env.DBUS_SESSION_BUS_ADDRESS) return
    const xfconfd = XFCONFD_PATHS.find((candidate) => existsSync(candidate))
    if (!xfconfd) return
    const config = join(env.XDG_RUNTIME_DIR!, 'config')
    mkdirSync(config, { recursive: true, mode: 0o700 })
    this.track(spawn(xfconfd, [], { env: { ...env, XDG_CONFIG_HOME: config }, stdio: 'ignore', detached: true }))
  }

  private async startSessionBus(env: NodeJS.ProcessEnv): Promise<boolean> {
    if (!(await which('dbus-daemon'))) return false
    const bus = this.track(
      spawn('dbus-daemon', [`--config-file=${this.writeBusConfig(env.XDG_RUNTIME_DIR!)}`, '--nofork', '--print-address=1'], {
        env,
        stdio: ['ignore', 'pipe', 'ignore'],
        detached: true,
      }),
    )
    const address = await readFirstLine(bus, 3000)
    if (!address) return false
    env.DBUS_SESSION_BUS_ADDRESS = address
    const launcher = ATSPI_LAUNCHERS.find((candidate) => existsSync(candidate))
      ?? (await firstAvailable(['at-spi-bus-launcher']))
    if (!launcher) return false
    this.track(spawn(launcher, ['--launch-immediately'], { env, stdio: 'ignore', detached: true }))
    await sleep(500)
    return true
  }
}

export const SHARED_DESKTOP_KEY = 'shared'
const DEFAULT_MAX_DESKTOPS = 4
const DEFAULT_IDLE_MS = 30 * 60_000

export function virtualDesktopKey(
  env: NodeJS.ProcessEnv,
  sessionId: string | undefined,
  botId?: string,
): string {
  const mode = env.SEPILOTD_COMPUTER_VIRTUAL_SCOPE?.trim().toLowerCase()
  if (mode === 'bot' && botId) return `bot:${botId}`
  return (mode === 'session' || mode === 'bot') && sessionId ? `session:${sessionId}` : SHARED_DESKTOP_KEY
}

export function virtualDesktopKeyForSession(env: NodeJS.ProcessEnv, sessionId: string | undefined): string {
  return virtualDesktopKey(env, sessionId, sessionRoleBot(sessionId))
}

export function currentVirtualDesktopKey(env: NodeJS.ProcessEnv): string {
  return pinnedComputerKey() ?? virtualDesktopKeyForSession(env, currentComputerScope())
}

function boundedNumber(raw: string | undefined, fallback: number, min: number, max: number): number {
  const value = Number(raw)
  if (raw === undefined || raw.trim() === '' || !Number.isFinite(value)) return fallback
  return Math.min(max, Math.max(min, Math.trunc(value)))
}

export class VirtualDesktopPool {
  private managers = new Map<string, { manager: VirtualDesktopManager; lastUsed: number }>()
  private listeners = new Set<(key: string, desktop: VirtualDesktop | null) => void>()

  constructor(
    private readonly baseEnv: () => NodeJS.ProcessEnv = () => process.env,
    private readonly now: () => number = () => Date.now(),
  ) {}

  onChange(listener: (key: string, desktop: VirtualDesktop | null) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  keys(): string[] {
    return [...this.managers.keys()].filter((key) => this.managers.get(key)!.manager.current() !== null)
  }

  current(key: string = SHARED_DESKTOP_KEY): VirtualDesktop | null {
    return this.managers.get(key)?.manager.current() ?? null
  }

  async ensure(key: string = SHARED_DESKTOP_KEY): Promise<VirtualDesktop> {
    const env = this.baseEnv()
    const idleMs = boundedNumber(env.SEPILOTD_COMPUTER_VIRTUAL_IDLE_MS, DEFAULT_IDLE_MS, 0, 24 * 60 * 60_000)
    const max = boundedNumber(env.SEPILOTD_COMPUTER_VIRTUAL_MAX, DEFAULT_MAX_DESKTOPS, 1, 16)
    const now = this.now()
    if (idleMs > 0) {
      for (const [other, entry] of this.managers) {
        if (other !== key && now - entry.lastUsed > idleMs) this.stop(other)
      }
    }
    let entry = this.managers.get(key)
    if (!entry) {
      while (this.managers.size >= max) {
        const oldest = [...this.managers.entries()].sort((a, b) => a[1].lastUsed - b[1].lastUsed)[0]
        if (!oldest) break
        this.stop(oldest[0])
      }
      const manager = new VirtualDesktopManager(this.baseEnv)
      manager.onChange((desktop) => {
        for (const listener of this.listeners) listener(key, desktop)
        if (!desktop && this.managers.get(key)?.manager === manager) this.managers.delete(key)
      })
      entry = { manager, lastUsed: now }
      this.managers.set(key, entry)
    }
    entry.lastUsed = now
    try {
      return await entry.manager.ensure()
    } catch (error) {
      if (this.managers.get(key) === entry && entry.manager.current() === null) this.managers.delete(key)
      throw error
    }
  }

  stop(key?: string): void {
    for (const target of key === undefined ? [...this.managers.keys()] : [key]) {
      const entry = this.managers.get(target)
      if (!entry) continue
      this.managers.delete(target)
      entry.manager.stop()
    }
  }
}

let sharedPool: VirtualDesktopPool | null = null

export function virtualDesktops(): VirtualDesktopPool {
  sharedPool ??= new VirtualDesktopPool()
  return sharedPool
}
