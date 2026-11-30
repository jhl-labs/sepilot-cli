import { spawn } from 'node:child_process'
import { readdir, readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, join } from 'node:path'
import { firstAvailable, run, sleep, which, type RunOptions, type RunResult } from './exec.js'
import { toXdotoolKey, x11ModifierName } from './keys.js'
import {
  bubblewrapWorks,
  buildAppSandboxArgv,
  hiddenPaths,
  isolatedAppEnv,
  isHostProcessOnDisplay,
  namespacedProcesses,
  resolveSandboxedWindowOwner,
  parseAppSandboxMode,
  prepareSandboxHome,
} from './app-sandbox.js'
import { parseAppNetworkPolicy, startEgressProxy, type EgressProxy, type EgressRule } from './egress-proxy.js'
import {
  containerLabelFor,
  dockerAvailable,
  parseContainerImage,
  removeComputerContainers,
  startContainerApp,
  type AppContainerOptions,
} from './app-container.js'
import {
  resolveComputerTarget,
  currentVirtualDesktopKey,
  virtualDesktops,
  type VirtualDesktopPool,
} from './virtual-desktop.js'
import {
  ComputerBackendError,
  fitWithin,
  interpolatePath,
  type ComputerBackend,
  type ComputerBackendStatus,
  type ComputerButton,
  type ComputerCallOptions,
  type ComputerCapabilityStatus,
  type ComputerCaptureRequest,
  type ComputerCaptureResult,
  type ComputerClickRequest,
  type ComputerDragRequest,
  type ComputerElementsRequest,
  type ComputerElementsResult,
  type ComputerFocusResult,
  type ComputerKeyChord,
  type ComputerLaunchRequest,
  type ComputerLaunchResult,
  type ComputerMoveRequest,
  type ComputerRect,
  type ComputerScrollRequest,
  type ComputerTypeRequest,
  type ComputerTypeResult,
  type ComputerWindowInfo,
  type ComputerWindowTarget,
} from './types.js'

const SCREENSHOT_TOOLS = ['import', 'maim', 'scrot'] as const
const CLIPBOARD_TOOLS = ['xclip', 'xsel'] as const
const MAX_LISTED_WINDOWS = 200
const WHEEL_NOTCH = 120

const BUTTON_NUMBER: Record<ComputerButton, string> = { left: '1', middle: '2', right: '3' }

const APP_ROLE_CANDIDATES: Record<string, string[]> = {
  notepad: ['gnome-text-editor', 'gedit', 'kate', 'kwrite', 'mousepad', 'xed', 'pluma', 'featherpad', 'leafpad'],
  calculator: ['gnome-calculator', 'kcalc', 'galculator', 'mate-calc', 'qalculate-gtk', 'xcalc'],
  paint: ['kolourpaint', 'pinta', 'drawing', 'mtpaint', 'gimp'],
}
const FILE_MANAGER_ROLES = new Set(['explorer', 'files', 'file-manager', 'finder'])

export const ATSPI_ROLE_MAP: Record<string, string[]> = {
  Button: ['push button', 'toggle button'],
  ListItem: ['list item', 'table cell', 'icon'],
  TreeItem: ['tree item'],
  Edit: ['text', 'entry', 'password text', 'spin button', 'editbar'],
  Text: ['label', 'static', 'heading', 'paragraph'],
  MenuItem: ['menu item', 'menu', 'check menu item', 'radio menu item'],
  TabItem: ['page tab'],
  CheckBox: ['check box'],
  RadioButton: ['radio button'],
  Hyperlink: ['link'],
  ComboBox: ['combo box'],
  Slider: ['slider', 'scroll bar'],
}

const ATSPI_SCRIPT = String.raw`
import json, sys
params = json.loads(sys.argv[1])
try:
    import gi
    gi.require_version('Atspi', '2.0')
    from gi.repository import Atspi
except Exception as exc:
    print(json.dumps({'error': 'ATSPI_UNAVAILABLE', 'message': str(exc)}))
    sys.exit(0)

role_map = params.get('roleMap') or {}
wanted = {}
for canonical in params.get('controlTypes') or []:
    for role in role_map.get(canonical, [canonical.lower()]):
        wanted[role] = canonical
reverse = {}
for canonical, roles in role_map.items():
    for role in roles:
        reverse.setdefault(role, canonical)
limit = int(params.get('max') or 200)
pid = params.get('pid')
title = (params.get('title') or '').lower()

def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default

desktop = Atspi.get_desktop(0)
roots = []
for i in range(safe(desktop.get_child_count, 0) or 0):
    app = safe(lambda: desktop.get_child_at_index(i))
    if app is None:
        continue
    if pid is not None and safe(app.get_process_id) != pid:
        continue
    for j in range(safe(app.get_child_count, 0) or 0):
        win = safe(lambda: app.get_child_at_index(j))
        if win is None:
            continue
        if title and title not in (safe(win.get_name, '') or '').lower():
            continue
        roots.append(win)

if not roots:
    print(json.dumps({'error': 'NO_WINDOW', 'message': 'No accessible window matched the target.'}))
    sys.exit(0)

out = []
visited = 0
truncated = False
queue = list(roots)
STATE_NAMES = [
    (Atspi.StateType.FOCUSED, 'focused'), (Atspi.StateType.CHECKED, 'checked'),
    (Atspi.StateType.SELECTED, 'selected'), (Atspi.StateType.EXPANDED, 'expanded'),
]
while queue:
    node = queue.pop(0)
    visited += 1
    if visited > 20000:
        truncated = True
        break
    states = safe(node.get_state_set)
    showing = states is None or states.contains(Atspi.StateType.SHOWING)
    role = safe(node.get_role_name, '') or ''
    name = safe(node.get_name, '') or ''
    if showing and name and (not wanted or role in wanted):
        if len(out) >= limit:
            truncated = True
            break
        bounds = None
        ext = safe(lambda: node.get_extents(Atspi.CoordType.SCREEN))
        if ext is not None and ext.width > 0 and ext.height > 0:
            bounds = {'x': ext.x, 'y': ext.y, 'w': ext.width, 'h': ext.height}
        entry = {
            'name': name,
            'controlType': wanted.get(role) or reverse.get(role) or role,
            'automationId': safe(node.get_accessible_id, '') or '',
            'bounds': bounds,
        }
        flags = [label for state, label in STATE_NAMES if states is not None and states.contains(state)]
        if states is not None and not states.contains(Atspi.StateType.ENABLED):
            flags.append('disabled')
        if flags:
            entry['states'] = flags
        out.append(entry)
    if not showing and node not in roots:
        continue
    for k in range(safe(node.get_child_count, 0) or 0):
        child = safe(lambda: node.get_child_at_index(k))
        if child is not None:
            queue.append(child)

print(json.dumps({'count': len(out), 'truncated': truncated, 'elements': out}))
`

export function describeUntitledWindow(
  props: string,
  foreground: boolean,
  titles: ReadonlyMap<number, string>,
): string | null {
  const parentMatch = /WM_TRANSIENT_FOR\(WINDOW\): window id # (0x[0-9a-f]+|\d+)/i.exec(props)
  const parent = parentMatch ? Number(parentMatch[1]) : NaN
  const parentTitle = Number.isFinite(parent) ? titles.get(parent) : undefined
  if (parentTitle) return `Dialog of ${JSON.stringify(parentTitle)}`
  if (!foreground) return null
  const classes = [...(/WM_CLASS\([^)]*\) = (.*)$/m.exec(props)?.[1] ?? '').matchAll(/"([^"]*)"/g)].map((match) => match[1]!)
  const appClass = classes.at(-1) || classes[0]
  return appClass ? `Untitled ${appClass} window` : 'Untitled window'
}

export function isPlainAscii(text: string): boolean {
  return /^[\x20-\x7e\n\t]*$/.test(text)
}

function parseShellAssignments(text: string): Record<string, number> {
  const out: Record<string, number> = {}
  for (const line of text.split('\n')) {
    const match = /^([A-Z]+)=(-?\d+)$/.exec(line.trim())
    if (match) out[match[1]!] = Number(match[2])
  }
  return out
}

export function parseDesktopExec(exec: string): string[] {
  const args: string[] = []
  let current = ''
  let inQuotes = false
  let hasToken = false
  for (let i = 0; i < exec.length; i++) {
    const char = exec[i]!
    if (inQuotes) {
      if (char === '\\' && i + 1 < exec.length) {
        current += exec[++i]
      } else if (char === '"') {
        inQuotes = false
      } else {
        current += char
      }
      continue
    }
    if (char === '"') {
      inQuotes = true
      hasToken = true
    } else if (char === ' ' || char === '\t') {
      if (hasToken) args.push(current)
      current = ''
      hasToken = false
    } else {
      current += char
      hasToken = true
    }
  }
  if (hasToken) args.push(current)
  return args
    .map((arg) => (arg === '%%' ? '%' : arg))
    .filter((arg) => !/^%[a-zA-Z]$/.test(arg))
    .map((arg) => arg.replace(/%[a-zA-Z]/g, ''))
}

interface DesktopEntry {
  id: string
  name: string
  exec: string[]
}

function desktopEntryDirs(env: NodeJS.ProcessEnv): string[] {
  const dataHome = env.XDG_DATA_HOME || join(homedir(), '.local', 'share')
  const dataDirs = (env.XDG_DATA_DIRS || '/usr/local/share:/usr/share').split(':').filter(Boolean)
  return [dataHome, ...dataDirs].map((dir) => join(dir, 'applications'))
}

function parseDesktopEntry(id: string, text: string): DesktopEntry | null {
  let inMain = false
  let name = ''
  let exec = ''
  let type = 'Application'
  let hidden = false
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (line.startsWith('[')) {
      inMain = line === '[Desktop Entry]'
      continue
    }
    if (!inMain) continue
    const eq = line.indexOf('=')
    if (eq < 0) continue
    const key = line.slice(0, eq).trim()
    const value = line.slice(eq + 1).trim()
    if (key === 'Name') name = value
    else if (key === 'Exec') exec = value
    else if (key === 'Type') type = value
    else if (key === 'Hidden') hidden = value === 'true'
  }
  if (type !== 'Application' || hidden || !exec) return null
  const argv = parseDesktopExec(exec)
  return argv.length > 0 ? { id, name, exec: argv } : null
}

async function findDesktopEntry(app: string, env: NodeJS.ProcessEnv): Promise<DesktopEntry | null> {
  const wanted = app.trim().toLowerCase()
  let byName: DesktopEntry | null = null
  for (const dir of desktopEntryDirs(env)) {
    let files: string[]
    try {
      files = await readdir(dir)
    } catch {
      continue
    }
    for (const file of files) {
      if (!file.endsWith('.desktop')) continue
      const id = file.slice(0, -'.desktop'.length)
      const idMatches = id.toLowerCase() === wanted || id.toLowerCase().split('.').at(-1) === wanted
      if (!idMatches && byName) continue
      let entry: DesktopEntry | null
      try {
        entry = parseDesktopEntry(id, await readFile(join(dir, file), 'utf8'))
      } catch {
        continue
      }
      if (!entry) continue
      if (idMatches) return entry
      if (entry.name.toLowerCase() === wanted) byName = entry
    }
  }
  return byName
}

function spawnDetached(command: string, args: string[], env: NodeJS.ProcessEnv): Promise<number | null> {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, { detached: true, stdio: 'ignore', env })
    child.once('error', reject)
    child.once('spawn', () => {
      child.unref()
      resolve(child.pid ?? null)
    })
  })
}

export interface LinuxBackendOptions {
  env?: NodeJS.ProcessEnv
  virtualDesktops?: VirtualDesktopPool
}

export function createLinuxX11Backend(options: LinuxBackendOptions = {}): ComputerBackend {
  const baseEnv = (): NodeJS.ProcessEnv => options.env ?? process.env
  const hostEnv = (): NodeJS.ProcessEnv => {
    const base = baseEnv()
    const display = base.SEPILOTD_COMPUTER_DISPLAY || base.DISPLAY
    return display ? { ...base, DISPLAY: display } : base
  }
  const desktops = (): VirtualDesktopPool => options.virtualDesktops ?? virtualDesktops()
  const desktopKey = (): string => currentVirtualDesktopKey(baseEnv())
  let target: 'host' | 'virtual' = 'host'

  async function prepareTarget(): Promise<void> {
    target = await resolveComputerTarget(baseEnv())
    if (target === 'virtual') await desktops().ensure(desktopKey())
  }
  const env = (): NodeJS.ProcessEnv => {
    if (target !== 'virtual') return hostEnv()
    const desktop = desktops().current(desktopKey())
    if (desktop) return desktop.env
    const closed = { ...baseEnv() }
    delete closed.DISPLAY
    delete closed.WAYLAND_DISPLAY
    return closed
  }
  let sandboxedApps = false

  const sandboxHome = (): string => {
    const base = baseEnv()
    const dataDir = base.SEPILOTD_DATA_DIR || join(homedir(), '.sepilotd')
    return join(dataDir, 'computer', 'home', desktopKey().replace(/[^A-Za-z0-9._-]/g, '_'))
  }

  async function containerMode(): Promise<boolean> {
    if (parseAppSandboxMode(baseEnv().SEPILOTD_COMPUTER_SANDBOX) !== 'container') return false
    await prepareTarget()
    return target === 'virtual'
  }

  const containerComputers = new Set<string>()
  async function containerOptions(candidates: string[], args: string[]): Promise<AppContainerOptions> {
    const settings = baseEnv()
    const image = parseContainerImage(settings)
    if (!image) {
      throw new ComputerBackendError(
        'SEPILOTD_COMPUTER_SANDBOX=container needs SEPILOTD_COMPUTER_CONTAINER_IMAGE: an image that has the applications the agent may use. The application was not started.',
        'SANDBOX_UNAVAILABLE_PERMANENT',
      )
    }
    if (!(await dockerAvailable())) {
      throw new ComputerBackendError(
        'SEPILOTD_COMPUTER_SANDBOX=container needs a docker daemon this user can reach. The application was not started.',
        'SANDBOX_UNAVAILABLE_PERMANENT',
      )
    }
    const key = desktopKey()
    const desktop = desktops().current(key)
    if (!desktop) throw new ComputerBackendError('The agent computer is not running.', 'DISPLAY_UNAVAILABLE_TRANSIENT')
    const policy = parseAppNetworkPolicy(settings.SEPILOTD_COMPUTER_NETWORK)
    const home = sandboxHome()
    await prepareSandboxHome(home)
    sandboxedApps = true
    const label = containerLabelFor(desktop.runtimeDir)
    if (!containerComputers.has(key)) {
      containerComputers.add(key)
      desktops().onChange((changed, current) => {
        if (changed !== key || (current && current.runtimeDir === desktop.runtimeDir)) return
        containerComputers.delete(key)
        void removeComputerContainers(label)
      })
    }
    return {
      image,
      computerLabel: label,
      display: desktop.display,
      home,
      runtimeDir: desktop.runtimeDir,
      env: isolatedAppEnv(desktop.env, ['DISPLAY', 'DBUS_SESSION_BUS_ADDRESS', 'NO_AT_BRIDGE', 'GDK_BACKEND', 'QT_QPA_PLATFORM', 'XDG_SESSION_TYPE', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_CTYPE', 'TZ']),
      network: policy.mode === 'on' ? 'on' : 'off',
      ...(policy.mode === 'allow'
        ? { proxySocket: (await egressProxyFor(key, desktop.runtimeDir, policy.rules)).socketPath }
        : {}),
      uid: typeof process.getuid === 'function' ? process.getuid() : 0,
      gid: typeof process.getgid === 'function' ? process.getgid() : 0,
      candidates,
      args,
    }
  }

  const egressProxies = new Map<string, { runtimeDir: string; signature: string; proxy: Promise<EgressProxy> }>()
  let watchingDesktops = false
  function egressProxyFor(key: string, runtimeDir: string, rules: readonly EgressRule[]): Promise<EgressProxy> {
    if (!watchingDesktops) {
      watchingDesktops = true
      desktops().onChange((changed, desktop) => {
        const entry = egressProxies.get(changed)
        if (!entry || (desktop && desktop.runtimeDir === entry.runtimeDir)) return
        egressProxies.delete(changed)
        void entry.proxy.then((proxy) => proxy.close(), () => undefined)
      })
    }
    const signature = JSON.stringify(rules)
    const existing = egressProxies.get(key)
    if (existing && existing.runtimeDir === runtimeDir && existing.signature === signature) return existing.proxy
    if (existing) void existing.proxy.then((proxy) => proxy.close(), () => undefined)
    const proxy = startEgressProxy(join(runtimeDir, 'egress.sock'), rules)
    egressProxies.set(key, { runtimeDir, signature, proxy })
    proxy.catch(() => {
      if (egressProxies.get(key)?.proxy === proxy) egressProxies.delete(key)
    })
    return proxy
  }

  async function startApp(command: string, args: string[]): Promise<number | null> {
    const current = env()
    const mode = parseAppSandboxMode(baseEnv().SEPILOTD_COMPUTER_SANDBOX)
    const desktop = target === 'virtual' ? desktops().current(desktopKey()) : null
    const policy = parseAppNetworkPolicy(baseEnv().SEPILOTD_COMPUTER_NETWORK)
    const network = policy.mode === 'on'
    if (!desktop) return spawnDetached(command, args, current)
    const sandboxable = mode !== 'none' && (await bubblewrapWorks())
    if (!network && !sandboxable) {
      throw new ComputerBackendError(
        `SEPILOTD_COMPUTER_NETWORK=${policy.mode === 'allow' ? 'allow:...' : 'off'} requires the bubblewrap application sandbox, which is disabled or cannot run on this host. The application was not started.`,
        'SANDBOX_UNAVAILABLE_PERMANENT',
      )
    }
    if (policy.mode === 'allow' && !(await which('python3'))) {
      throw new ComputerBackendError(
        'The network allow list needs python3 inside the sandbox to reach its proxy, and python3 is not installed. The application was not started.',
        'SANDBOX_UNAVAILABLE_PERMANENT',
      )
    }
    if (mode === 'none') return spawnDetached(command, args, current)
    if (!sandboxable) {
      if (mode === 'bubblewrap') {
        throw new ComputerBackendError(
          'SEPILOTD_COMPUTER_SANDBOX=bubblewrap is set but bubblewrap cannot create a sandbox on this host (is `bwrap` installed and are unprivileged user namespaces enabled?).',
          'SANDBOX_UNAVAILABLE_PERMANENT',
        )
      }
      return spawnDetached(command, args, current)
    }
    const home = sandboxHome()
    await prepareSandboxHome(home)
    sandboxedApps = true
    return spawnDetached(
      'bwrap',
      buildAppSandboxArgv(command, args, {
        display: desktop.display,
        home,
        env: desktop.env,
        hide: hiddenPaths(baseEnv()),
        runtimeDir: desktop.runtimeDir,
        network,
        ...(policy.mode === 'allow'
          ? { proxySocket: (await egressProxyFor(desktopKey(), desktop.runtimeDir, policy.rules)).socketPath }
          : {}),
      }),
      current,
    )
  }

  const exec = (command: string, args: readonly string[], runOptions: RunOptions = {}): Promise<RunResult> =>
    run(command, args, { ...runOptions, env: env() })
  const xdo = (args: readonly string[], runOptions: RunOptions = {}): Promise<RunResult> =>
    exec('xdotool', args, runOptions)

  async function sessionProblem(): Promise<ComputerCapabilityStatus | null> {
    await prepareTarget()
    if (target === 'virtual') return null
    const current = env()
    if (!current.DISPLAY) {
      const wayland = Boolean(current.WAYLAND_DISPLAY) || current.XDG_SESSION_TYPE === 'wayland'
      return {
        available: false,
        reason: wayland
          ? 'This is a Wayland session without an X11 display.'
          : 'No X11 display is available (DISPLAY is not set).',
        hint: wayland
          ? 'Install Xvfb so the agent gets its own virtual desktop, sign in to an "Xorg"/X11 session, or set SEPILOTD_COMPUTER_DISPLAY to an X server.'
          : 'Install Xvfb so the agent gets its own virtual desktop, start the daemon inside the desktop session, or set SEPILOTD_COMPUTER_DISPLAY (for example :0).',
      }
    }
    if (!current.SEPILOTD_COMPUTER_DISPLAY && current.XDG_SESSION_TYPE === 'wayland') {
      return {
        available: false,
        reason:
          'This is a Wayland session; X11 input injection would reach only XWayland windows and screenshots would be blank for native Wayland apps.',
        hint: 'Install Xvfb so the agent gets its own virtual desktop, sign in to an "Xorg"/X11 session, or set SEPILOTD_COMPUTER_DISPLAY to an X server the daemon should control.',
      }
    }
    return null
  }

  async function requireInput(): Promise<void> {
    const problem = await sessionProblem()
    if (problem) throw new ComputerBackendError(`${problem.reason} ${problem.hint}`, 'DISPLAY_UNAVAILABLE_PERMANENT')
    if (!(await which('xdotool'))) {
      throw new ComputerBackendError(
        'xdotool is required for Linux desktop control. Install it (for example `sudo apt install xdotool`).',
        'DEPENDENCY_MISSING_PERMANENT',
      )
    }
  }

  async function activeWindow(callOptions?: ComputerCallOptions): Promise<number> {
    const active = await xdo(['getactivewindow'], { signal: callOptions?.signal, allowFailure: true })
    const id = Number(active.stdout.trim())
    if (active.code === 0 && Number.isFinite(id) && id > 0) return id
    return 0
  }

  async function clientListIds(callOptions?: ComputerCallOptions): Promise<number[]> {
    if (!(await which('xprop'))) return []
    const result = await exec('xprop', ['-root', '_NET_CLIENT_LIST'], {
      signal: callOptions?.signal,
      allowFailure: true,
    })
    if (result.code !== 0) return []
    return [...result.stdout.matchAll(/0x[0-9a-f]+/gi)].map((match) => Number.parseInt(match[0], 16))
  }

  async function visibleNamedIds(callOptions?: ComputerCallOptions): Promise<number[]> {
    const result = await xdo(['search', '--onlyvisible', '--name', '.'], {
      signal: callOptions?.signal,
      allowFailure: true,
    })
    return result.stdout
      .split('\n')
      .map((line) => Number(line.trim()))
      .filter((id) => Number.isFinite(id) && id > 0)
  }

  async function describeWindow(id: number, foregroundId: number, callOptions?: ComputerCallOptions): Promise<ComputerWindowInfo | null> {
    const info = await xdo(['getwindowname', String(id), 'getwindowgeometry', '--shell', String(id)], {
      signal: callOptions?.signal,
      allowFailure: true,
    })
    if (info.code !== 0) return null
    const lines = info.stdout.split('\n')
    const geometryStart = lines.findIndex((line) => /^WINDOW=\d+$/.test(line.trim()))
    const title = (geometryStart >= 0 ? lines.slice(0, geometryStart) : lines.slice(0, 1)).join(' ').trim()
    const geometry = parseShellAssignments(lines.slice(Math.max(geometryStart, 0)).join('\n'))
    const pidResult = await xdo(['getwindowpid', String(id)], { signal: callOptions?.signal, allowFailure: true })
    const pidValue = Number(pidResult.stdout.trim())
    let pid = pidResult.code === 0 && Number.isFinite(pidValue) && pidValue > 0 ? pidValue : null
    let processName: string | null = null
    let ownerResolved = false
    if (pid !== null && sandboxedApps && target === 'virtual' && !(await isHostProcessOnDisplay(pid, env().DISPLAY ?? ''))) {
      const classes = await exec('xprop', ['-id', String(id), 'WM_CLASS'], {
        signal: callOptions?.signal,
        allowFailure: true,
      }).then(
        (result) => [...result.stdout.matchAll(/"([^"]*)"/g)].map((match) => match[1]!),
        () => [] as string[],
      )
      const owner = resolveSandboxedWindowOwner(await namespacedProcesses(pid), pid, env().DISPLAY ?? '', classes)
      if (owner) {
        pid = owner.pid
        processName = owner.processName || null
        ownerResolved = true
      }
    }
    if (pid !== null && !ownerResolved) {
      try {
        processName = (await readFile(`/proc/${pid}/comm`, 'utf8')).trim() || null
      } catch {
        processName = null
      }
    }
    const hasBounds = geometry.WIDTH !== undefined && geometry.HEIGHT !== undefined
    return {
      hwnd: id,
      pid,
      processName,
      title,
      bounds: hasBounds
        ? { x: geometry.X ?? 0, y: geometry.Y ?? 0, width: geometry.WIDTH!, height: geometry.HEIGHT! }
        : null,
      foreground: id === foregroundId,
    }
  }

  async function describeWindows(
    ids: readonly number[],
    foregroundId: number,
    callOptions?: ComputerCallOptions,
  ): Promise<ComputerWindowInfo[]> {
    const described: ComputerWindowInfo[] = []
    for (const id of ids.slice(0, MAX_LISTED_WINDOWS)) {
      const info = await describeWindow(id, foregroundId, callOptions)
      if (!info) continue
      if (info.bounds && (info.bounds.width <= 1 || info.bounds.height <= 1)) continue
      described.push(info)
    }
    const titles = new Map(described.filter((window) => window.title).map((window) => [window.hwnd, window.title]))
    const windows: ComputerWindowInfo[] = []
    for (const info of described) {
      if (info.title) {
        windows.push(info)
        continue
      }
      const title = await untitledWindowTitle(info.hwnd, info.foreground, titles, callOptions)
      if (title) windows.push({ ...info, title })
    }
    return windows
  }

  async function untitledWindowTitle(
    id: number,
    foreground: boolean,
    titles: ReadonlyMap<number, string>,
    callOptions?: ComputerCallOptions,
  ): Promise<string | null> {
    const props = await exec('xprop', ['-id', String(id), 'WM_TRANSIENT_FOR', 'WM_CLASS'], {
      signal: callOptions?.signal,
      allowFailure: true,
    }).then((result) => result.stdout, () => '')
    return describeUntitledWindow(props, foreground, titles)
  }

  async function listWindows(callOptions?: ComputerCallOptions): Promise<ComputerWindowInfo[]> {
    await requireInput()
    const [client, foregroundId] = await Promise.all([clientListIds(callOptions), activeWindow(callOptions)])
    if (client.length > 0) {
      const windows = await describeWindows(client, foregroundId, callOptions)
      if (windows.length > 0) return windows
    }
    return describeWindows(await visibleNamedIds(callOptions), foregroundId, callOptions)
  }

  async function resolveTarget(target: ComputerWindowTarget, callOptions?: ComputerCallOptions): Promise<ComputerWindowInfo> {
    const windows = await listWindows(callOptions)
    let match: ComputerWindowInfo | undefined
    if (target.hwnd) match = windows.find((window) => window.hwnd === target.hwnd)
    else if (target.pid) match = windows.find((window) => window.pid === target.pid)
    else if (target.title) {
      const needle = target.title.toLowerCase()
      match = windows.find((window) => window.title.toLowerCase().includes(needle))
    }
    if (!match && target.hwnd) {
      const direct = await describeWindow(target.hwnd, await activeWindow(callOptions), callOptions)
      if (direct) match = direct
    }
    if (!match) throw new ComputerBackendError('No matching window found', 'WINDOW_NOT_FOUND')
    return match
  }

  async function focusWindow(target: ComputerWindowTarget, callOptions?: ComputerCallOptions): Promise<ComputerFocusResult> {
    const window = await resolveTarget(target, callOptions)
    const id = String(window.hwnd)
    const activate = await xdo(['windowactivate', id], { signal: callOptions?.signal, allowFailure: true })
    let foreground = 0
    if (activate.code === 0) {
      for (let attempt = 0; attempt < 10; attempt++) {
        foreground = await activeWindow(callOptions)
        if (foreground === window.hwnd) break
        await sleep(100, callOptions?.signal)
      }
    }
    let focused = foreground === window.hwnd
    if (!focused) {
      const direct = await xdo(['windowraise', id, 'windowfocus', id], {
        signal: callOptions?.signal,
        allowFailure: true,
      })
      focused = direct.code === 0
      foreground = (await activeWindow(callOptions)) || (focused ? window.hwnd : 0)
    }
    return {
      hwnd: window.hwnd,
      pid: window.pid,
      processName: window.processName,
      title: window.title,
      focused,
      focusVerified: foreground === window.hwnd,
      foregroundHwnd: foreground,
    }
  }

  async function screenBounds(callOptions?: ComputerCallOptions): Promise<ComputerRect> {
    await requireInput()
    const result = await xdo(['getdisplaygeometry'], { signal: callOptions?.signal })
    const [width, height] = result.stdout.trim().split(/\s+/).map(Number)
    if (!width || !height) throw new Error(`Unexpected xdotool getdisplaygeometry output: ${result.stdout}`)
    return { x: 0, y: 0, width, height }
  }

  async function capture(request: ComputerCaptureRequest, callOptions?: ComputerCallOptions): Promise<ComputerCaptureResult> {
    const problem = await sessionProblem()
    if (problem) throw new ComputerBackendError(`${problem.reason} ${problem.hint}`, 'DISPLAY_UNAVAILABLE_PERMANENT')
    const tool = await firstAvailable(SCREENSHOT_TOOLS)
    if (!tool) {
      throw new ComputerBackendError(
        'No screenshot tool found. Install ImageMagick (`import`), maim, or scrot.',
        'DEPENDENCY_MISSING_PERMANENT',
      )
    }
    const region = request.region ?? (await screenBounds(callOptions))
    const target = fitWithin(region.width, region.height, request.maxEdge)
    const resized = target.width !== region.width || target.height !== region.height
    const geometry = `${region.width}x${region.height}+${region.x}+${region.y}`
    const runOptions = { signal: callOptions?.signal, timeoutMs: 20_000 }

    if (tool === 'import') {
      await exec(
        'import',
        [
          '-silent',
          '-window',
          'root',
          '-crop',
          geometry,
          '+repage',
          ...(resized ? ['-resize', `${target.width}x${target.height}!`] : []),
          ...(request.format === 'jpeg' ? ['-quality', '70', `JPEG:${request.path}`] : [`PNG24:${request.path}`]),
        ],
        runOptions,
      )
      return { width: target.width, height: target.height, region }
    }

    if (tool === 'maim') await exec('maim', ['-g', geometry, request.path], runOptions)
    else await exec('scrot', ['-o', '-a', `${region.x},${region.y},${region.width},${region.height}`, request.path], runOptions)

    const resizer = resized ? await firstAvailable(['magick', 'convert']) : null
    if (!resizer) return { width: region.width, height: region.height, region }
    await exec(resizer, [request.path, '-resize', `${target.width}x${target.height}!`, `PNG24:${request.path}`], runOptions)
    return { width: target.width, height: target.height, region }
  }

  async function releaseModifiers(modifiers: readonly string[]): Promise<void> {
    if (modifiers.length === 0) return
    await xdo(modifiers.flatMap((modifier) => ['keyup', modifier]), { allowFailure: true }).catch(() => undefined)
  }

  async function click(request: ComputerClickRequest, callOptions?: ComputerCallOptions): Promise<void> {
    await requireInput()
    const modifiers = request.modifiers.map(x11ModifierName)
    const button = BUTTON_NUMBER[request.button]
    try {
      await xdo(
        [
          'mousemove',
          String(request.x),
          String(request.y),
          'sleep',
          '0.08',
          ...modifiers.flatMap((modifier) => ['keydown', modifier]),
          'click',
          '--repeat',
          String(request.clickCount),
          '--delay',
          '80',
          button,
          ...modifiers.flatMap((modifier) => ['keyup', modifier]),
        ],
        { signal: callOptions?.signal },
      )
    } catch (error) {
      await releaseModifiers(modifiers)
      throw error
    }
  }

  async function cursorPosition(callOptions?: ComputerCallOptions): Promise<{ x: number; y: number } | null> {
    await prepareTarget().catch(() => undefined)
    const result = await xdo(['getmouselocation', '--shell'], { signal: callOptions?.signal, allowFailure: true })
    if (result.code !== 0) return null
    const values = parseShellAssignments(result.stdout)
    return values.X !== undefined && values.Y !== undefined ? { x: values.X, y: values.Y } : null
  }

  function movementArgs(points: ReadonlyArray<{ x: number; y: number }>, durationMs: number): string[] {
    const pause = points.length > 0 ? durationMs / points.length / 1000 : 0
    return points.flatMap((point) => [
      'mousemove',
      String(point.x),
      String(point.y),
      ...(pause > 0 ? ['sleep', pause.toFixed(3)] : []),
    ])
  }

  async function moveMouse(request: ComputerMoveRequest, callOptions?: ComputerCallOptions): Promise<void> {
    await requireInput()
    const start = (await cursorPosition(callOptions)) ?? { x: request.x, y: request.y }
    const points = interpolatePath([start, { x: request.x, y: request.y }], request.steps)
    await xdo(movementArgs(points, request.durationMs), {
      signal: callOptions?.signal,
      timeoutMs: request.durationMs + 15_000,
    })
  }

  async function drag(request: ComputerDragRequest, callOptions?: ComputerCallOptions): Promise<void> {
    await requireInput()
    const first = request.path[0]!
    const button = BUTTON_NUMBER[request.button]
    const points = interpolatePath(request.path, request.steps)
    try {
      await xdo(
        [
          'mousemove',
          String(first.x),
          String(first.y),
          'sleep',
          '0.08',
          'mousedown',
          button,
          'sleep',
          '0.05',
          ...movementArgs(points, request.durationMs),
          'sleep',
          '0.05',
          'mouseup',
          button,
        ],
        { signal: callOptions?.signal, timeoutMs: request.durationMs + 15_000 },
      )
    } catch (error) {
      await xdo(['mouseup', button], { allowFailure: true }).catch(() => undefined)
      throw error
    }
  }

  async function scroll(request: ComputerScrollRequest, callOptions?: ComputerCallOptions): Promise<void> {
    await requireInput()
    const args: string[] = []
    if (request.x !== undefined && request.y !== undefined) {
      args.push('mousemove', String(request.x), String(request.y), 'sleep', '0.05')
    }
    const wheel = (delta: number, positive: string, negative: string): void => {
      if (delta === 0) return
      const notches = Math.max(1, Math.round(Math.abs(delta) / WHEEL_NOTCH))
      args.push('click', '--repeat', String(notches), '--delay', '15', delta > 0 ? positive : negative)
    }
    wheel(request.deltaY, '4', '5')
    wheel(request.deltaX, '7', '6')
    if (args.length === 0) return
    await xdo(args, { signal: callOptions?.signal })
  }

  type Selection = 'clipboard' | 'primary'

  async function readClipboard(tool: string, selection: Selection): Promise<string | null> {
    const args = tool === 'xclip' ? ['-selection', selection, '-o'] : [`--${selection}`, '--output']
    const result = await exec(tool, args, { allowFailure: true, timeoutMs: 3000 }).catch(() => null)
    return result && result.code === 0 ? result.stdout : null
  }

  async function writeClipboard(tool: string, selection: Selection, text: string): Promise<void> {
    const args = tool === 'xclip' ? ['-selection', selection, '-i'] : [`--${selection}`, '--input']
    await new Promise<void>((resolve, reject) => {
      const child = spawn(tool, args, { stdio: ['pipe', 'ignore', 'ignore'], env: env() })
      child.once('error', reject)
      child.once('close', (code) => (code === 0 ? resolve() : reject(new Error(`${tool} exited with code ${code}`))))
      child.stdin.on('error', () => {})
      child.stdin.end(text)
    })
  }

  async function typeText(request: ComputerTypeRequest, callOptions?: ComputerCallOptions): Promise<ComputerTypeResult> {
    await requireInput()
    const tool = await firstAvailable(CLIPBOARD_TOOLS)
    const paste = request.paste ?? (tool !== null && !isPlainAscii(request.text))
    if (!paste) {
      await xdo(['type', '--clearmodifiers', '--delay', '12', '--', request.text], {
        signal: callOptions?.signal,
        timeoutMs: 15_000 + request.text.length * 40,
      })
      return { chars: request.text.length, paste: false, restoreClipboard: false, clipboardRestored: false }
    }
    if (!tool) {
      throw new ComputerBackendError(
        'Clipboard paste needs xclip or xsel. Install one, or call with paste:false.',
        'DEPENDENCY_MISSING_PERMANENT',
      )
    }
    const selections: Selection[] = ['clipboard', 'primary']
    const previous = new Map<Selection, string | null>()
    if (request.restoreClipboard) {
      for (const selection of selections) previous.set(selection, await readClipboard(tool, selection))
    }
    for (const selection of selections) await writeClipboard(tool, selection, request.text)
    await sleep(80, callOptions?.signal)
    await xdo(['key', '--clearmodifiers', 'shift+Insert'], { signal: callOptions?.signal })
    await sleep(200, callOptions?.signal)
    let clipboardRestored = false
    if (request.restoreClipboard) {
      try {
        for (const selection of selections) await writeClipboard(tool, selection, previous.get(selection) ?? '')
        clipboardRestored = true
      } catch {
        clipboardRestored = false
      }
    }
    return {
      chars: request.text.length,
      paste: true,
      restoreClipboard: request.restoreClipboard,
      clipboardRestored,
    }
  }

  async function pressKeys(chord: ComputerKeyChord, callOptions?: ComputerCallOptions): Promise<void> {
    await requireInput()
    const key = toXdotoolKey(chord)
    if (!key) throw new ComputerBackendError(`Key '${chord.key}' is not supported on X11.`, 'INVALID_INPUT_PERMANENT')
    await xdo(['key', '--clearmodifiers', key], { signal: callOptions?.signal })
  }

  async function launchApp(request: ComputerLaunchRequest): Promise<ComputerLaunchResult> {
    const problem = await sessionProblem()
    if (problem) throw new ComputerBackendError(`${problem.reason} ${problem.hint}`, 'DISPLAY_UNAVAILABLE_PERMANENT')
    const role = request.app.trim().toLowerCase()
    const current = env()
    if (await containerMode()) {
      const candidates = APP_ROLE_CANDIDATES[role] ?? [request.app.trim()]
      const pid = await startContainerApp(await containerOptions(candidates, []))
      return { app: request.app, executable: candidates.length === 1 ? candidates[0]! : candidates.join(' | '), path: null, pid, started: true }
    }

    if (FILE_MANAGER_ROLES.has(role)) {
      const path = request.path?.trim() || homedir()
      if (!(await which('xdg-open'))) {
        throw new ComputerBackendError('xdg-open is required to open a folder.', 'DEPENDENCY_MISSING_PERMANENT')
      }
      const pid = await startApp('xdg-open', [path])
      return { app: request.app, executable: 'xdg-open', path, pid: null, started: pid !== null }
    }

    const roleCandidates = APP_ROLE_CANDIDATES[role]
    if (roleCandidates) {
      const executable = await firstAvailable(roleCandidates)
      if (!executable) {
        throw new ComputerBackendError(
          `No installed application fills the '${request.app}' role (tried ${roleCandidates.join(', ')}).`,
          'APP_NOT_FOUND_PERMANENT',
        )
      }
      const pid = await startApp(executable, [])
      return { app: request.app, executable, path: null, pid, started: true }
    }

    const entry = await findDesktopEntry(request.app, current)
    if (entry) {
      const [command, ...args] = entry.exec
      const pid = await startApp(command!, args)
      return { app: request.app, executable: basename(command!), path: null, pid, started: true }
    }
    const executable = (await which(request.app.trim())) ? request.app.trim() : (await which(role)) ? role : null
    if (!executable) {
      throw new ComputerBackendError(
        `No installed application named '${request.app}' was found.`,
        'APP_NOT_FOUND_PERMANENT',
      )
    }
    const pid = await startApp(executable, [])
    return { app: request.app, executable, path: null, pid, started: true }
  }

  async function listElements(request: ComputerElementsRequest, callOptions?: ComputerCallOptions): Promise<ComputerElementsResult> {
    await prepareTarget()
    if (!(await which('python3'))) {
      throw new ComputerBackendError(
        'Accessibility tree needs python3 with AT-SPI bindings (python3-gi, gir1.2-atspi-2.0).',
        'DEPENDENCY_MISSING_PERMANENT',
      )
    }
    let pid = request.target.pid ?? null
    let hwnd = request.target.hwnd ?? null
    let title = request.target.title ?? ''
    if (hwnd && !pid) {
      const window = await resolveTarget({ hwnd }, callOptions)
      pid = window.pid
      if (!pid) title = window.title
    }
    if (!pid && !title) {
      const foreground = await activeWindow(callOptions)
      if (!foreground) throw new ComputerBackendError('No matching window found', 'WINDOW_NOT_FOUND')
      const window = await resolveTarget({ hwnd: foreground }, callOptions)
      hwnd = window.hwnd
      pid = window.pid
      if (!pid) title = window.title
    }
    const params = { pid, title, controlTypes: request.controlTypes, max: request.max, roleMap: ATSPI_ROLE_MAP }
    const result = await exec('python3', ['-c', ATSPI_SCRIPT, JSON.stringify(params)], {
      signal: callOptions?.signal,
      timeoutMs: 20_000,
    })
    const parsed = JSON.parse(result.stdout.trim()) as {
      error?: string
      message?: string
      count?: number
      truncated?: boolean
      elements?: ComputerElementsResult['elements']
    }
    if (parsed.error === 'ATSPI_UNAVAILABLE') {
      throw new ComputerBackendError(
        `AT-SPI bindings are unavailable (${parsed.message}). Install python3-gi and gir1.2-atspi-2.0.`,
        'DEPENDENCY_MISSING_PERMANENT',
      )
    }
    if (parsed.error) {
      throw new ComputerBackendError(
        `${parsed.message ?? parsed.error} The application may not expose an accessibility tree; use computer.observe instead.`,
        'WINDOW_NOT_FOUND',
      )
    }
    return {
      hwnd,
      pid,
      controlTypes: request.controlTypes,
      count: parsed.count ?? 0,
      truncated: parsed.truncated === true,
      elements: parsed.elements ?? [],
    }
  }

  async function status(callOptions?: ComputerCallOptions): Promise<ComputerBackendStatus> {
    let problem: ComputerCapabilityStatus | null
    try {
      problem = await sessionProblem()
    } catch (error) {
      problem = {
        available: false,
        reason: error instanceof Error ? error.message : String(error),
        hint: 'Check that Xvfb can start for the daemon user, or point SEPILOTD_COMPUTER_DISPLAY at an existing X server.',
      }
    }
    const hasXdotool = Boolean(await which('xdotool'))
    const screenshotTool = await firstAvailable(SCREENSHOT_TOOLS)
    const clipboardTool = await firstAvailable(CLIPBOARD_TOOLS)
    const hasPython = Boolean(await which('python3'))
    const unavailable = (reason: string, hint: string): ComputerCapabilityStatus => ({ available: false, reason, hint })
    const input: ComputerCapabilityStatus =
      problem ?? (hasXdotool ? { available: true } : unavailable('xdotool is not installed.', 'Install xdotool (apt/dnf/pacman package `xdotool`).'))
    const screenshot: ComputerCapabilityStatus =
      problem ??
      (screenshotTool
        ? { available: true }
        : unavailable('No screenshot tool is installed.', 'Install ImageMagick (`import`), maim, or scrot.'))
    let screen: ComputerRect | undefined
    if (input.available) {
      try {
        screen = await screenBounds(callOptions)
      } catch (error) {
        input.available = false
        input.reason = `The X server could not be reached: ${error instanceof Error ? error.message : String(error)}`
        input.hint = 'Check DISPLAY/XAUTHORITY for the daemon process.'
        if (screenshot.available) Object.assign(screenshot, { available: false, reason: input.reason, hint: input.hint })
      }
    }
    return {
      platform: 'linux',
      backend: 'linux-x11',
      available: input.available && screenshot.available,
      capabilities: {
        screenshot,
        input,
        windows: input.available ? { available: true } : { ...input },
        elements: hasPython
          ? { available: true, reason: 'Requires the target app to expose AT-SPI accessibility.' }
          : unavailable('python3 is not installed.', 'Install python3, python3-gi and gir1.2-atspi-2.0.'),
        clipboard: clipboardTool
          ? { available: true }
          : unavailable('xclip/xsel not installed; text is typed with key synthesis instead.', 'Install xclip for paste-based typing.'),
      },
      ...(screen ? { screen } : {}),
      nativeScale: 1,
      details: {
        target,
        ...(target === 'virtual'
          ? {
              desktop: desktopKey(),
              appSandbox: await (async () => {
                const sandboxMode = parseAppSandboxMode(baseEnv().SEPILOTD_COMPUTER_SANDBOX)
                if (sandboxMode === 'container') {
                  const image = parseContainerImage(baseEnv())
                  return image && (await dockerAvailable()) ? `container (${image})` : 'container (unavailable: needs docker and SEPILOTD_COMPUTER_CONTAINER_IMAGE)'
                }
                return sandboxMode !== 'none' && (await bubblewrapWorks()) ? 'bubblewrap' : 'none'
              })(),
              appNetwork: ((policy) => (policy.mode === 'allow'
                ? `allow: ${policy.rules.map((rule) => (rule.port ? `${rule.host}:${rule.port}` : rule.host)).join(', ')}`
                : policy.mode))(parseAppNetworkPolicy(baseEnv().SEPILOTD_COMPUTER_NETWORK)),
              windowManager: desktops().current(desktopKey())?.windowManager ?? null,
              accessibilityBus: desktops().current(desktopKey())?.accessibility ?? false,
            }
          : {}),
        display: env().DISPLAY ?? null,
        sessionType: env().XDG_SESSION_TYPE ?? null,
        screenshotTool,
        clipboardTool,
      },
    }
  }

  return {
    id: 'linux-x11',
    status,
    screenBounds,
    cursorPosition,
    listWindows,
    focusWindow,
    launchApp,
    capture,
    click,
    moveMouse,
    drag,
    scroll,
    typeText,
    pressKeys,
    listElements,
  }
}
