import { execFile } from 'node:child_process'
import { mkdir, readFile, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { randomUUID } from 'node:crypto'
import type { ToolDefinitionRuntime, ToolResult, ToolResultImage } from './registry.js'
import { isComputerUsePlatform, resolveNativeComputerBackend } from './computer/backend.js'
import { sleep } from './computer/exec.js'
import { runInComputerScope } from './computer/scope.js'
import {
  computerMaxImageEdge,
  describePointTarget,
  findFrameTarget,
  getComputerFrame,
  parseCoordinateSpace,
  resolveComputerPoint,
  resolveComputerRegion,
  screenToFrame,
  setComputerFrame,
  type ComputerCoordinateSpace,
  type ComputerFrameTarget,
} from './computer/frame.js'
import { parseKeyChord, parseModifiers } from './computer/keys.js'
import {
  ComputerBackendError,
  intersectRect,
  interpolatePath,
  type ComputerBackend,
  type ComputerKeyChord,
  type ComputerModifier,
  type ComputerRect,
  type ComputerWindowInfo,
  type ComputerWindowTarget,
} from './computer/types.js'

const execFileAsync = promisify(execFile)
const DEFAULT_TIMEOUT_MS = 15_000
const MAX_OBSERVE_IMAGE_BYTES = 5 * 1024 * 1024

type ComputerButton = 'left' | 'right' | 'middle'
type ComputerLaunchApp = 'notepad' | 'calculator' | 'paint' | 'explorer'
const MAX_APP_NAME_LENGTH = 80
type ComputerPointParseMode = 'required' | 'optional'

export type ComputerOpenUrlParseResult =
  | { ok: true; url: string }
  | { ok: false; message: string }

type ComputerPointParseResult =
  | { ok: true; hasPoint: true; x: number; y: number }
  | { ok: true; hasPoint: false; x: 0; y: 0 }
  | { ok: false; message: string }
type ComputerDragParseResult =
  | { ok: true; fromX: number; fromY: number; toX: number; toY: number }
  | { ok: false; message: string }

const LAUNCH_APPS: Record<ComputerLaunchApp, string> = {
  notepad: 'notepad.exe',
  calculator: 'calc.exe',
  paint: 'mspaint.exe',
  explorer: 'explorer.exe',
}

function isWindows(): boolean {
  return process.platform === 'win32'
}

function unsupportedPlatform(start: number): ToolResult {
  return {
    output: `computer.* desktop control is not available on ${process.platform}. Supported: Windows, macOS, Linux (X11).`,
    status: 'error',
    code: 'UNSUPPORTED_PLATFORM_PERMANENT',
    durationMs: Date.now() - start,
  }
}

function nativeBackend(): ComputerBackend | null {
  return resolveNativeComputerBackend(process.platform)
}

function invalidInput(message: string, start: number): ToolResult {
  return {
    output: message,
    status: 'error',
    code: 'INVALID_INPUT_PERMANENT',
    durationMs: Date.now() - start,
  }
}

function frameSessionId(context: { sessionId?: string } | undefined): string {
  return context?.sessionId ?? 'default'
}

function parseWindowTarget(input: Record<string, unknown>): ComputerWindowTarget {
  const hwnd = parseFiniteInteger(input.hwnd)
  const pid = parseFiniteInteger(input.pid)
  const title = parseString(input.title).trim()
  return {
    ...(hwnd && hwnd > 0 ? { hwnd } : {}),
    ...(pid && pid > 0 ? { pid } : {}),
    ...(title ? { title } : {}),
  }
}

function hasWindowTarget(target: ComputerWindowTarget): boolean {
  return target.hwnd !== undefined || target.pid !== undefined || target.title !== undefined
}

const SPACE_SCHEMA = {
  type: 'string',
  enum: ['screenshot', 'screen'],
  description:
    'Coordinate space. "screenshot" (default) means pixels of the most recent computer.observe image. "screen" means absolute screen coordinates, as reported in bounds by computer.list_windows / computer.list_elements.',
} as const

const OPEN_URL_COMMANDS = new Map<NodeJS.Platform, string>([
  ['darwin', 'open'],
  ['linux', 'xdg-open'],
])

export function isComputerOpenUrlSupported(
  platform: NodeJS.Platform = process.platform,
): boolean {
  return platform === 'win32' || OPEN_URL_COMMANDS.has(platform)
}

function openUrlUnsupported(start: number): ToolResult {
  return {
    output: `computer.open_url is not available on ${process.platform}.`,
    status: 'error',
    code: 'UNSUPPORTED_PLATFORM_PERMANENT',
    durationMs: Date.now() - start,
  }
}

function waitWithSignal(ms: number, signal: AbortSignal | undefined): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const timer = setTimeout(resolve, ms)
    signal?.addEventListener(
      'abort',
      () => {
        clearTimeout(timer)
        reject(new Error('computer.open_url aborted'))
      },
      { once: true },
    )
  })
}

function parseNumber(
  value: unknown,
  fallback: number,
  options: { min?: number; max?: number } = {},
): number {
  const next = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(next)) return fallback
  const min = options.min ?? Number.NEGATIVE_INFINITY
  const max = options.max ?? Number.POSITIVE_INFINITY
  return Math.max(min, Math.min(max, Math.trunc(next)))
}

function parseFiniteInteger(value: unknown): number | null {
  const next = typeof value === 'number' ? value : Number(value)
  return Number.isFinite(next) ? Math.trunc(next) : null
}

export function parseComputerPointInput(
  input: Record<string, unknown>,
  mode: ComputerPointParseMode,
): ComputerPointParseResult {
  const hasX = input.x !== undefined
  const hasY = input.y !== undefined

  if (mode === 'optional' && !hasX && !hasY) {
    return { ok: true, hasPoint: false, x: 0, y: 0 }
  }
  if (!hasX || !hasY) {
    return { ok: false, message: 'x and y coordinates must be provided together.' }
  }

  const x = parseFiniteInteger(input.x)
  const y = parseFiniteInteger(input.y)
  if (x === null || y === null) {
    return { ok: false, message: 'x and y coordinates must be finite numbers.' }
  }

  return { ok: true, hasPoint: true, x, y }
}

function parseComputerDragInput(input: Record<string, unknown>): ComputerDragParseResult {
  const fromX = parseFiniteInteger(input.fromX)
  const fromY = parseFiniteInteger(input.fromY)
  const toX = parseFiniteInteger(input.toX)
  const toY = parseFiniteInteger(input.toY)
  if (fromX === null || fromY === null || toX === null || toY === null) {
    return {
      ok: false,
      message: 'fromX, fromY, toX, and toY coordinates must be finite numbers.',
    }
  }
  return { ok: true, fromX, fromY, toX, toY }
}

function parseString(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback
}

function parseButton(value: unknown): ComputerButton {
  return value === 'right' || value === 'middle' ? value : 'left'
}

function parseLaunchApp(value: unknown): ComputerLaunchApp | null {
  return typeof value === 'string' && Object.hasOwn(LAUNCH_APPS, value)
    ? (value as ComputerLaunchApp)
    : null
}

export function parseComputerOpenUrl(value: unknown): ComputerOpenUrlParseResult {
  if (typeof value !== 'string' || !value.trim()) {
    return { ok: false, message: 'url must be a non-empty HTTP(S) URL.' }
  }
  const candidate = value.trim()
  if (candidate.length > 4096) {
    return { ok: false, message: 'url must be 4096 characters or fewer.' }
  }

  try {
    const parsed = new URL(candidate)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return { ok: false, message: 'Only http and https URLs can be opened.' }
    }
    if (parsed.username || parsed.password) {
      return { ok: false, message: 'URLs containing credentials cannot be opened.' }
    }
    return { ok: true, url: parsed.toString() }
  } catch {
    return { ok: false, message: 'url must be a valid absolute HTTP(S) URL.' }
  }
}

function psJson(value: unknown): string {
  return JSON.stringify(value).replace(/'/g, "''")
}

function encodePowerShell(script: string): string {
  return Buffer.from(script, 'utf16le').toString('base64')
}

function outputText(value: unknown): string {
  if (Buffer.isBuffer(value)) return value.toString('utf8')
  return typeof value === 'string' ? value : value == null ? '' : String(value)
}

function tail(value: string, max = 2000): string {
  const normalized = value.replace(/\r\n/g, '\n').trim()
  if (normalized.length <= max) return normalized
  return `...${normalized.slice(normalized.length - max)}`
}

function powerShellRawOutputDetails(stdout: unknown, stderr: unknown): string {
  const stdoutText = tail(outputText(stdout))
  const stderrText = tail(outputText(stderr))
  const parts: string[] = []
  if (stdoutText) parts.push(`stdout tail:\n${stdoutText}`)
  if (stderrText) parts.push(`stderr tail:\n${stderrText}`)
  return parts.length > 0 ? `\nPowerShell raw output:\n${parts.join('\n')}` : ''
}

function errorRawOutput(error: unknown, key: 'stdout' | 'stderr'): unknown {
  return typeof error === 'object' && error !== null && key in error
    ? (error as Record<typeof key, unknown>)[key]
    : undefined
}

async function runPowerShellJson<T>(
  script: string,
  options?: { signal?: AbortSignal; timeoutMs?: number },
): Promise<T> {
  const encoded = encodePowerShell(script)
  let stdout: unknown
  let stderr: unknown
  try {
    const result = await execFileAsync(
      'powershell.exe',
      [
        '-NoProfile',
        '-NonInteractive',
        '-ExecutionPolicy',
        'Bypass',
        '-Sta',
        '-EncodedCommand',
        encoded,
      ],
      {
        windowsHide: true,
        timeout: options?.timeoutMs ?? DEFAULT_TIMEOUT_MS,
        maxBuffer: 10 * 1024 * 1024,
        signal: options?.signal,
      },
    )
    stdout = result.stdout
    stderr = result.stderr
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    throw new Error(
      `${message}${powerShellRawOutputDetails(
        errorRawOutput(error, 'stdout'),
        errorRawOutput(error, 'stderr'),
      )}`,
    )
  }

  try {
    return JSON.parse(outputText(stdout).trim()) as T
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    throw new Error(
      `PowerShell returned non-JSON output: ${message}${powerShellRawOutputDetails(stdout, stderr)}`,
    )
  }
}

function successOutput(value: unknown, start: number): ToolResult {
  return {
    output: JSON.stringify(value, null, 2),
    status: 'success',
    durationMs: Date.now() - start,
  }
}

async function observationImage(value: unknown): Promise<ToolResultImage[] | undefined> {
  if (typeof value !== 'object' || value === null) return undefined
  const record = value as { path?: unknown; mimeType?: unknown; mediaType?: unknown }
  if (typeof record.path !== 'string' || !record.path) return undefined
  const mediaType =
    typeof record.mimeType === 'string'
      ? record.mimeType
      : typeof record.mediaType === 'string'
        ? record.mediaType
        : 'image/png'
  if (!mediaType.startsWith('image/')) return undefined
  try {
    const info = await stat(record.path)
    if (info.size <= 0 || info.size > MAX_OBSERVE_IMAGE_BYTES) return undefined
    const data = await readFile(record.path)
    return [{ mediaType, data: data.toString('base64') }]
  } catch {
    return undefined
  }
}

function errorOutput(error: unknown, start: number): ToolResult {
  return {
    output: error instanceof Error ? error.message : String(error),
    status: 'error',
    ...(error instanceof ComputerBackendError ? { code: error.code } : {}),
    durationMs: Date.now() - start,
  }
}

function normalizeKeys(input: unknown): string[] {
  if (Array.isArray(input)) {
    return input.map((key) => String(key).trim()).filter(Boolean)
  }
  if (typeof input === 'string') {
    return input
      .split(/[+\s]+/)
      .map((key) => key.trim())
      .filter(Boolean)
  }
  return []
}

function sendKeysToken(key: string): string {
  const normalized = key.trim().toUpperCase()
  const special: Record<string, string> = {
    ENTER: '{ENTER}',
    RETURN: '{ENTER}',
    ESC: '{ESC}',
    ESCAPE: '{ESC}',
    TAB: '{TAB}',
    SPACE: ' ',
    BACKSPACE: '{BACKSPACE}',
    BKSP: '{BACKSPACE}',
    DELETE: '{DELETE}',
    DEL: '{DELETE}',
    INSERT: '{INSERT}',
    HOME: '{HOME}',
    END: '{END}',
    PAGEUP: '{PGUP}',
    PAGEDOWN: '{PGDN}',
    UP: '{UP}',
    DOWN: '{DOWN}',
    LEFT: '{LEFT}',
    RIGHT: '{RIGHT}',
  }
  if (/^F(?:[1-9]|1[0-9]|2[0-4])$/.test(normalized)) {
    return `{${normalized}}`
  }
  if (special[normalized]) {
    return special[normalized]
  }
  if (key.length === 1) {
    return key.replace(/[+^%~()[\]{}]/g, '{$&}')
  }
  return `{${normalized}}`
}

function toSendKeys(keys: string[]): string {
  const modifiers = new Set(['CTRL', 'CONTROL', 'ALT', 'SHIFT'])
  const prefix = keys
    .slice(0, -1)
    .map((key) => key.trim().toUpperCase())
    .filter((key) => modifiers.has(key))
    .map((key) => {
      if (key === 'ALT') return '%'
      if (key === 'SHIFT') return '+'
      return '^'
    })
    .join('')
  const target = keys.findLast((key) => !modifiers.has(key.trim().toUpperCase()))
  return target ? `${prefix}${sendKeysToken(target)}` : ''
}

export function buildComputerListWindowsPowerShell(): string {
  return [
    'Add-Type @"',
    'using System;',
    'using System.Runtime.InteropServices;',
    'public static class Win32WindowList {',
    '  public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }',
    '  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();',
    '  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);',
    '}',
    '"@',
    '$foregroundHwnd = [Win32WindowList]::GetForegroundWindow()',
    '$windows = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle } | ForEach-Object {',
    '  $bounds = $null',
    "  $rect = New-Object 'Win32WindowList+RECT'",
    '  $hwnd = [IntPtr]$_.MainWindowHandle',
    '  if ([Win32WindowList]::GetWindowRect($hwnd, [ref]$rect)) {',
    '    $bounds = [PSCustomObject]@{',
    '      x = [int]$rect.Left',
    '      y = [int]$rect.Top',
    '      width = [int]($rect.Right - $rect.Left)',
    '      height = [int]($rect.Bottom - $rect.Top)',
    '    }',
    '  }',
    '  [PSCustomObject]@{',
    '    pid = [int]$_.Id',
    '    processName = $_.ProcessName',
    '    title = $_.MainWindowTitle',
    '    hwnd = [Int64]$_.MainWindowHandle',
    '    bounds = $bounds',
    '    foreground = [bool]([Int64]$_.MainWindowHandle -eq $foregroundHwnd.ToInt64())',
    '  }',
    '}',
    '@($windows) | ConvertTo-Json -Compress -Depth 4',
  ].join('\n')
}

function buildComputerFocusPowerShellType(): string[] {
  return [
    'Add-Type @"',
    'using System;',
    'using System.Runtime.InteropServices;',
    'public static class Win32Focus {',
    '  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);',
    '  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);',
    '  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();',
    '  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr hWnd);',
    '  [DllImport("user32.dll")] public static extern IntPtr SetActiveWindow(IntPtr hWnd);',
    '  [DllImport("user32.dll")] public static extern IntPtr SetFocus(IntPtr hWnd);',
    '  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint processId);',
    '  [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();',
    '  [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool fAttach);',
    '}',
    '"@',
  ]
}

function buildComputerFocusPowerShellFunction(): string[] {
  return [
    'function Invoke-SepilotForeground {',
    '  param([IntPtr]$TargetHwnd)',
    '  if ($TargetHwnd -eq [IntPtr]::Zero) {',
    '    return [PSCustomObject]@{ focused = $false; setForegroundReturned = $false; foregroundHwnd = 0 }',
    '  }',
    '  [Win32Focus]::ShowWindow($TargetHwnd, 9) | Out-Null',
    '  Start-Sleep -Milliseconds 100',
    '  $beforeForeground = [Win32Focus]::GetForegroundWindow()',
    '  [uint32]$targetPid = 0',
    '  $targetThread = [Win32Focus]::GetWindowThreadProcessId($TargetHwnd, [ref]$targetPid)',
    '  [uint32]$foregroundPid = 0',
    '  $foregroundThread = 0',
    '  if ($beforeForeground -ne [IntPtr]::Zero) {',
    '    $foregroundThread = [Win32Focus]::GetWindowThreadProcessId($beforeForeground, [ref]$foregroundPid)',
    '  }',
    '  $currentThread = [Win32Focus]::GetCurrentThreadId()',
    '  $attachedCurrent = $false',
    '  $attachedForeground = $false',
    '  $setForegroundReturned = $false',
    '  try {',
    '    if ($targetThread -ne 0 -and $targetThread -ne $currentThread) {',
    '      $attachedCurrent = [Win32Focus]::AttachThreadInput($currentThread, $targetThread, $true)',
    '    }',
    '    if ($targetThread -ne 0 -and $foregroundThread -ne 0 -and $foregroundThread -ne $targetThread) {',
    '      $attachedForeground = [Win32Focus]::AttachThreadInput($foregroundThread, $targetThread, $true)',
    '    }',
    '    [Win32Focus]::BringWindowToTop($TargetHwnd) | Out-Null',
    '    [Win32Focus]::SetActiveWindow($TargetHwnd) | Out-Null',
    '    [Win32Focus]::SetFocus($TargetHwnd) | Out-Null',
    '    $setForegroundReturned = [Win32Focus]::SetForegroundWindow($TargetHwnd)',
    '  } finally {',
    '    if ($attachedForeground) { [Win32Focus]::AttachThreadInput($foregroundThread, $targetThread, $false) | Out-Null }',
    '    if ($attachedCurrent) { [Win32Focus]::AttachThreadInput($currentThread, $targetThread, $false) | Out-Null }',
    '  }',
    '  Start-Sleep -Milliseconds 150',
    '  $afterForeground = [Win32Focus]::GetForegroundWindow()',
    '  [PSCustomObject]@{',
    '    focused = [bool]($afterForeground -eq $TargetHwnd)',
    '    setForegroundReturned = [bool]$setForegroundReturned',
    '    foregroundHwnd = $afterForeground.ToInt64()',
    '  }',
    '}',
  ]
}

export function createComputerListWindowsTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.list_windows',
    repeatSemantics: 'event',
    description:
      'List visible top-level application windows on the desktop (Windows, macOS, Linux). Use before GUI actions to choose a target process/window. Bounds are absolute screen coordinates.',
    resumeSafety: 'replay-safe',
    inputSchema: {
      type: 'object',
      properties: {},
    },
    async execute(_input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      try {
        if (backend) return successOutput(await backend.listWindows({ signal: context?.signal }), start)
        const result = await runPowerShellJson<unknown>(buildComputerListWindowsPowerShell(), {
          signal: context?.signal,
        })
        return successOutput(result, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerFocusWindowTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.focus_window',
    repeatSemantics: 'event',
    description:
      'Bring an application window to the foreground by hwnd, pid, or title substring. Call this before click/type actions so input goes to the intended app.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        hwnd: { type: 'number', description: 'Window handle from computer.list_windows.' },
        pid: { type: 'number', description: 'Process id from computer.list_windows.' },
        title: { type: 'string', description: 'Case-insensitive title substring.' },
      },
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const params = {
        hwnd: input.hwnd,
        pid: input.pid,
        title: parseString(input.title).trim(),
      }
      try {
        if (backend) {
          const target = parseWindowTarget(input)
          if (!hasWindowTarget(target)) return invalidInput('Provide hwnd, pid, or title.', start)
          const focus = await backend.focusWindow(target, { signal: context?.signal })
          return successOutput({ ...focus, setForegroundReturned: focus.focused }, start)
        }
        const result = await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            ...buildComputerFocusPowerShellType(),
            ...buildComputerFocusPowerShellFunction(),
            '$hwnd = [IntPtr]::Zero',
            '$targetProcess = $null',
            'if ($params.hwnd) {',
            '  $hwnd = [IntPtr]([Int64]$params.hwnd)',
            '  $targetProcess = Get-Process | Where-Object { [Int64]$_.MainWindowHandle -eq [Int64]$params.hwnd } | Select-Object -First 1',
            '}',
            'elseif ($params.pid) {',
            '  $targetProcess = Get-Process -Id ([int]$params.pid) -ErrorAction Stop',
            '  $hwnd = [IntPtr]$targetProcess.MainWindowHandle',
            '} elseif ($params.title) {',
            '  $targetProcess = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle -like ("*" + $params.title + "*") } | Select-Object -First 1',
            '  if ($targetProcess) { $hwnd = [IntPtr]$targetProcess.MainWindowHandle }',
            '}',
            'if ($hwnd -eq [IntPtr]::Zero) { throw "No matching window found" }',
            'if (-not $targetProcess) {',
            '  $targetProcess = Get-Process | Where-Object { [Int64]$_.MainWindowHandle -eq $hwnd.ToInt64() } | Select-Object -First 1',
            '}',
            '$focusResult = Invoke-SepilotForeground -TargetHwnd $hwnd',
            '$pidValue = $null',
            '$processName = $null',
            '$title = $null',
            'if ($targetProcess) {',
            '  $pidValue = [int]$targetProcess.Id',
            '  $processName = $targetProcess.ProcessName',
            '  $title = $targetProcess.MainWindowTitle',
            '}',
            '[PSCustomObject]@{ hwnd = $hwnd.ToInt64(); pid = $pidValue; processName = $processName; title = $title; focused = [bool]$focusResult.focused; focusVerified = [bool]$focusResult.focused; foregroundHwnd = [Int64]$focusResult.foregroundHwnd; setForegroundReturned = [bool]$focusResult.setForegroundReturned } | ConvertTo-Json -Compress',
          ].join('\n'),
          { signal: context?.signal },
        )
        return successOutput(result, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

interface LaunchWindowOps {
  list(): Promise<ComputerWindowInfo[]>
  focus(hwnd: number): Promise<{ focused: boolean; focusVerified: boolean; foregroundHwnd: number }>
}

export function parseComputerAppName(value: unknown): { ok: true; app: string } | { ok: false; message: string } {
  if (typeof value !== 'string' || !value.trim()) {
    return { ok: false, message: 'app must be a non-empty application name.' }
  }
  const app = value.trim()
  if (app.length > MAX_APP_NAME_LENGTH) {
    return { ok: false, message: `app must be ${MAX_APP_NAME_LENGTH} characters or fewer.` }
  }
  if (/[\\/\u0000-\u001f]/.test(app) || app.startsWith('-') || app.startsWith('.')) {
    return {
      ok: false,
      message: 'app must be an application name, not a path, option, or command line.',
    }
  }
  return { ok: true, app }
}

function matchesAppHint(window: ComputerWindowInfo, hints: readonly string[]): boolean {
  const haystack = `${window.processName ?? ''}\n${window.title}`.toLowerCase()
  return hints.some((hint) => hint.length >= 3 && haystack.includes(hint))
}

async function waitForLaunchedWindow(
  ops: LaunchWindowOps,
  before: ReadonlySet<number>,
  hint: { pid: number | null; names: string[] },
  waitMs: number,
  signal: AbortSignal | undefined,
): Promise<ComputerWindowInfo | null> {
  const names = hint.names.map((name) => name.toLowerCase().replace(/\.(exe|app|desktop)$/, '')).filter(Boolean)
  const deadline = Date.now() + waitMs
  let latest: ComputerWindowInfo[] = []
  let candidate: number | null = null
  let candidateSeen = 0
  for (;;) {
    latest = await ops.list().catch(() => [])
    const fresh = latest.filter((window) => !before.has(window.hwnd))
    const only = fresh.length === 1 ? fresh[0]! : null
    candidateSeen = only && only.hwnd === candidate ? candidateSeen + 1 : only ? 1 : 0
    candidate = only?.hwnd ?? null
    const match =
      fresh.find((window) => hint.pid !== null && window.pid === hint.pid) ??
      fresh.find((window) => matchesAppHint(window, names)) ??
      (only && candidateSeen >= 3 ? only : undefined) ??
      (Date.now() >= deadline ? fresh[0] : undefined)
    if (match) return match
    if (Date.now() >= deadline) break
    await sleep(Math.min(200, Math.max(1, deadline - Date.now())), signal)
  }
  return (
    latest.find((window) => hint.pid !== null && window.pid === hint.pid) ??
    latest.find((window) => matchesAppHint(window, names)) ??
    null
  )
}

async function describeLaunch(
  ops: LaunchWindowOps,
  launch: { app: string; executable: string; path: string | null; pid: number | null },
  before: ReadonlySet<number>,
  options: { waitMs: number; focus: boolean; signal: AbortSignal | undefined },
): Promise<Record<string, unknown>> {
  const window = await waitForLaunchedWindow(
    ops,
    before,
    { pid: launch.pid, names: [launch.executable, launch.app] },
    options.waitMs,
    options.signal,
  )
  let focus = { focused: false, focusVerified: false, foregroundHwnd: 0 }
  if (window && options.focus) {
    focus = await ops.focus(window.hwnd).catch(() => focus)
  }
  return {
    app: launch.app,
    executable: launch.executable,
    path: launch.path,
    pid: window?.pid ?? launch.pid,
    processName: window?.processName ?? null,
    hwnd: window?.hwnd ?? 0,
    title: window?.title ?? null,
    bounds: window?.bounds ?? null,
    focused: focus.focused,
    focusVerified: focus.focusVerified,
    foregroundHwnd: focus.foregroundHwnd,
    setForegroundReturned: focus.focused,
    waitMs: options.waitMs,
    windowFound: window !== null,
    started: true,
  }
}

function windowsLaunchWindowOps(signal: AbortSignal | undefined): LaunchWindowOps {
  return {
    list: async () => {
      const result = await runPowerShellJson<unknown>(buildComputerListWindowsPowerShell(), { signal })
      return Array.isArray(result) ? (result as ComputerWindowInfo[]) : []
    },
    focus: async (hwnd) => {
      const result = await runPowerShellJson<{ focused?: boolean; foregroundHwnd?: number }>(
        [
          `$params = ConvertFrom-Json -InputObject '${psJson({ hwnd })}'`,
          ...buildComputerFocusPowerShellType(),
          ...buildComputerFocusPowerShellFunction(),
          '$focusResult = Invoke-SepilotForeground -TargetHwnd ([IntPtr]([Int64]$params.hwnd))',
          '[PSCustomObject]@{ focused = [bool]$focusResult.focused; foregroundHwnd = [Int64]$focusResult.foregroundHwnd } | ConvertTo-Json -Compress',
        ].join('\n'),
        { signal },
      )
      const focused = result.focused === true
      return { focused, focusVerified: focused, foregroundHwnd: Number(result.foregroundHwnd ?? 0) }
    },
  }
}

export function buildComputerStartAppPowerShell(app: string): string {
  return [
    `$params = ConvertFrom-Json -InputObject '${psJson({ app })}'`,
    '$apps = @(Get-StartApps)',
    '$match = $apps | Where-Object { $_.Name -eq [string]$params.app } | Select-Object -First 1',
    'if (-not $match) {',
    '  $pattern = "*" + [System.Management.Automation.WildcardPattern]::Escape([string]$params.app) + "*"',
    '  $match = $apps | Where-Object { $_.Name -like $pattern } | Sort-Object { $_.Name.Length } | Select-Object -First 1',
    '}',
    'if (-not $match) { throw "No installed application named \'$($params.app)\' was found in the Start menu" }',
    'Start-Process -FilePath ("shell:AppsFolder\\" + [string]$match.AppID)',
    '[PSCustomObject]@{ name = [string]$match.Name; appId = [string]$match.AppID } | ConvertTo-Json -Compress',
  ].join('\n')
}

export function createComputerLaunchAppTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.launch_app',
    description:
      'Launch and focus a desktop GUI application, then return its window. `app` is either a generic role that resolves to the platform default (notepad = text editor, calculator, paint, explorer = file manager) or the name of any installed application (for example "Firefox" or "Visual Studio Code"). Only application names are accepted, never paths or command lines.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        app: {
          type: 'string',
          description: `Generic role (${Object.keys(LAUNCH_APPS).join(', ')}) or the name of an installed application.`,
        },
        waitMs: {
          type: 'number',
          description:
            'Milliseconds to wait for the app window before returning. Defaults to 1500 for built-in Windows apps and 4000 otherwise; caps at 15000.',
        },
        focus: {
          type: 'boolean',
          description: 'Bring the launched app window to the foreground. Defaults to true.',
        },
        path: {
          type: 'string',
          description: 'Optional folder path for explorer (the file manager). Ignored by other apps.',
        },
      },
      required: ['app'],
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)

      const parsedApp = parseComputerAppName(input.app)
      if (!parsedApp.ok) return invalidInput(parsedApp.message, start)
      const signal = context?.signal
      const shouldFocus = input.focus !== false
      const genericWaitMs = parseNumber(input.waitMs, 4000, { min: 0, max: 15_000 })

      if (backend) {
        try {
          const ops: LaunchWindowOps = {
            list: () => backend.listWindows({ signal }),
            focus: (hwnd) => backend.focusWindow({ hwnd }, { signal }),
          }
          const before = new Set((await ops.list().catch(() => [])).map((window) => window.hwnd))
          const launch = await backend.launchApp(
            { app: parsedApp.app, path: parseString(input.path).trim() || undefined, waitMs: genericWaitMs },
            { signal },
          )
          return successOutput(
            await describeLaunch(ops, launch, before, { waitMs: genericWaitMs, focus: shouldFocus, signal }),
            start,
          )
        } catch (error) {
          return errorOutput(error, start)
        }
      }

      const app = parseLaunchApp(parsedApp.app.toLowerCase())
      if (!app) {
        try {
          const ops = windowsLaunchWindowOps(signal)
          const before = new Set((await ops.list().catch(() => [])).map((window) => window.hwnd))
          const started = await runPowerShellJson<{ name?: string; appId?: string }>(
            buildComputerStartAppPowerShell(parsedApp.app),
            { signal, timeoutMs: 15_000 },
          )
          return successOutput(
            await describeLaunch(
              ops,
              { app: parsedApp.app, executable: started.name ?? parsedApp.app, path: null, pid: null },
              before,
              { waitMs: genericWaitMs, focus: shouldFocus, signal },
            ),
            start,
          )
        } catch (error) {
          return errorOutput(error, start)
        }
      }

      const params = {
        app,
        executable: LAUNCH_APPS[app],
        waitMs: parseNumber(input.waitMs, 1500, { min: 0, max: 10_000 }),
        focus: shouldFocus,
        path: app === 'explorer' ? parseString(input.path).trim() : '',
      }
      try {
        const result = await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            ...buildComputerFocusPowerShellType(),
            ...buildComputerFocusPowerShellFunction(),
            '$resolvedPath = $null',
            'if ($params.app -eq "explorer" -and $params.path) {',
            '  $resolvedPath = [System.IO.Path]::GetFullPath([string]$params.path)',
            '  if (-not (Test-Path -LiteralPath $resolvedPath -PathType Container)) { throw "Explorer path is not a folder: $resolvedPath" }',
            '}',
            '$process = $null',
            'if ($params.app -eq "explorer" -and $resolvedPath) {',
            '  $process = Start-Process -FilePath ([string]$params.executable) -ArgumentList @($resolvedPath) -PassThru',
            '} else {',
            '  $process = Start-Process -FilePath ([string]$params.executable) -PassThru',
            '}',
            '$deadline = (Get-Date).AddMilliseconds([int]$params.waitMs)',
            'try { $process.WaitForInputIdle([int]$params.waitMs) | Out-Null } catch { }',
            'try { $process.Refresh() } catch { }',
            '$hwnd = [IntPtr]$process.MainWindowHandle',
            '$targetProcess = $process',
            'if ($params.app -eq "explorer" -and $resolvedPath) {',
            '  $shellApp = New-Object -ComObject Shell.Application',
            '  while ($hwnd -eq [IntPtr]::Zero -and (Get-Date) -lt $deadline) {',
            '    Start-Sleep -Milliseconds 200',
            '    foreach ($candidate in @($shellApp.Windows())) {',
            '      try {',
            '        $fullName = [string]$candidate.FullName',
            '        $folderPath = [string]$candidate.Document.Folder.Self.Path',
            '        if ($fullName -like "*explorer.exe" -and $folderPath -eq $resolvedPath) {',
            '          $hwnd = [IntPtr]([Int64]$candidate.HWND)',
            '          break',
            '        }',
            '      } catch { }',
            '    }',
            '  }',
            '  if ($hwnd -ne [IntPtr]::Zero) {',
            '    $targetProcess = Get-Process | Where-Object { [Int64]$_.MainWindowHandle -eq $hwnd.ToInt64() } | Select-Object -First 1',
            '  }',
            '} else {',
            '  while ($hwnd -eq [IntPtr]::Zero -and (Get-Date) -lt $deadline) {',
            '    Start-Sleep -Milliseconds 100',
            '    try { $process.Refresh(); $hwnd = [IntPtr]$process.MainWindowHandle } catch { break }',
            '  }',
            '}',
            '$focusResult = [PSCustomObject]@{ focused = $false; setForegroundReturned = $false; foregroundHwnd = 0 }',
            'if ($params.focus -and $hwnd -ne [IntPtr]::Zero) {',
            '  $focusResult = Invoke-SepilotForeground -TargetHwnd $hwnd',
            '}',
            '$pidValue = $null',
            '$processName = $null',
            '$title = $null',
            'if ($targetProcess) {',
            '  $pidValue = [int]$targetProcess.Id',
            '  $processName = $targetProcess.ProcessName',
            '  $title = $targetProcess.MainWindowTitle',
            '}',
            '[PSCustomObject]@{',
            '  app = $params.app',
            '  executable = $params.executable',
            '  path = $resolvedPath',
            '  pid = $pidValue',
            '  processName = $processName',
            '  hwnd = $hwnd.ToInt64()',
            '  title = $title',
            '  focused = [bool]$focusResult.focused',
            '  focusVerified = [bool]$focusResult.focused',
            '  foregroundHwnd = [Int64]$focusResult.foregroundHwnd',
            '  setForegroundReturned = [bool]$focusResult.setForegroundReturned',
            '  waitMs = [int]$params.waitMs',
            '  started = $true',
            '} | ConvertTo-Json -Compress',
          ].join('\n'),
          { signal: context?.signal, timeoutMs: 15_000 },
        )
        return successOutput(result, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerOpenUrlTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.open_url',
    description:
      'Open one known http/https URL visibly in the user\'s default system browser. This is a user-facing desktop action, unlike browser.navigate which uses headless Chromium for inspection. Use it only when the user explicitly asks to open, show, or display a site/page/map in their browser. For research or search-only requests, use web.search/browser.navigate instead; when the destination is not yet known, find the URL first and then ask to open the selected result. A successful result confirms that the operating system accepted the open request, not that the page content or downstream service was verified.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        url: {
          type: 'string',
          description: 'Absolute http/https URL to open in the default browser.',
        },
        waitMs: {
          type: 'number',
          description:
            'Milliseconds to wait after handing the URL to the operating system. Defaults to 1500 and caps at 10000.',
        },
      },
      required: ['url'],
    },
    validateInput: (input) => {
      const parsed = parseComputerOpenUrl(input.url)
      if (parsed.ok) return null
      return {
        output: parsed.message,
        status: 'error',
        code: 'INVALID_INPUT_PERMANENT',
        durationMs: 0,
      }
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()

      const parsed = parseComputerOpenUrl(input.url)
      if (!parsed.ok) {
        return {
          output: parsed.message,
          status: 'error',
          code: 'INVALID_INPUT_PERMANENT',
          durationMs: Date.now() - start,
        }
      }

      const waitMs = parseNumber(input.waitMs, 1500, { min: 0, max: 10_000 })
      const params = { url: parsed.url, waitMs }
      try {
        if (isWindows()) {
          const result = await runPowerShellJson<unknown>(
            [
              `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
              'Start-Process -FilePath ([string]$params.url)',
              'if ([int]$params.waitMs -gt 0) { Start-Sleep -Milliseconds ([int]$params.waitMs) }',
              '[PSCustomObject]@{',
              '  app = "default-browser"',
              '  url = [string]$params.url',
              '  opened = $true',
              '  waitMs = [int]$params.waitMs',
              '} | ConvertTo-Json -Compress',
            ].join('\n'),
            { signal: context?.signal, timeoutMs: 15_000 },
          )
          return successOutput(result, start)
        }

        const command = OPEN_URL_COMMANDS.get(process.platform)
        if (!command) return openUrlUnsupported(start)
        await execFileAsync(command, [parsed.url], {
          signal: context?.signal,
          timeout: DEFAULT_TIMEOUT_MS,
        })
        if (waitMs > 0) await waitWithSignal(waitMs, context?.signal)
        return successOutput(
          { app: 'default-browser', url: parsed.url, opened: true, waitMs },
          start,
        )
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

interface ObservationRegionInput {
  x: number
  y: number
  width: number
  height: number
}

function parseObservationRegion(value: unknown): ObservationRegionInput | null | { error: string } {
  if (value === undefined || value === null) return null
  if (typeof value !== 'object') return { error: 'region must be an object with x, y, width, height.' }
  const record = value as Record<string, unknown>
  const x = parseFiniteInteger(record.x)
  const y = parseFiniteInteger(record.y)
  const width = parseFiniteInteger(record.width)
  const height = parseFiniteInteger(record.height)
  if (x === null || y === null || width === null || height === null || width < 1 || height < 1) {
    return { error: 'region needs finite x, y and positive width, height.' }
  }
  return { x, y, width, height }
}

function finishObservation(
  sessionId: string,
  raw: {
    observationId: string
    path: string
    imageWidth: number
    imageHeight: number
    region: ComputerRect
    scope: string
    note: string
    foregroundWindow: unknown
    cursor: { x: number; y: number } | null
    capturedAt: string
    targets?: Array<ComputerFrameTarget & { line: string }> | null
  },
): Record<string, unknown> {
  const frame = {
    observationId: raw.observationId,
    region: raw.region,
    imageWidth: raw.imageWidth,
    imageHeight: raw.imageHeight,
    ...(raw.targets?.length ? { targets: raw.targets.map(({ label, rect }) => ({ label, rect })) } : {}),
  }
  setComputerFrame(sessionId, frame)
  const cursor = raw.cursor ? screenToFrame(frame, raw.cursor.x, raw.cursor.y) : null
  return {
    observationId: raw.observationId,
    path: raw.path,
    mimeType: 'image/png',
    width: raw.imageWidth,
    height: raw.imageHeight,
    originX: raw.region.x,
    originY: raw.region.y,
    screen: raw.region,
    scale: Number((raw.imageWidth / raw.region.width).toFixed(4)),
    capturedAt: raw.capturedAt,
    note: raw.note,
    scope: raw.scope,
    coordinateSystem: 'screenshot-pixels',
    foregroundWindow: raw.foregroundWindow ?? null,
    cursor,
    ...(raw.targets && raw.targets.length > 0
      ? {
          elementsNote: 'Named controls in this screenshot as `Type "name" @x,y`; x,y is the click point in pixels of this image.',
          elements: raw.targets.map((target) => target.line),
        }
      : {}),
  }
}

const OBSERVED_ELEMENT_TYPES = [
  'Button',
  'Edit',
  'MenuItem',
  'TabItem',
  'CheckBox',
  'RadioButton',
  'ComboBox',
  'Hyperlink',
  'ListItem',
  'TreeItem',
]
const MAX_OBSERVED_ELEMENTS = 40
const OBSERVED_ELEMENTS_TIMEOUT_MS = 2500

export function observedElementTargets(
  raw: unknown,
  frame: { region: ComputerRect; imageWidth: number; imageHeight: number },
): Array<ComputerFrameTarget & { line: string }> {
  const record = typeof raw === 'object' && raw !== null ? (raw as Record<string, unknown>) : {}
  const entries = Array.isArray(record.elements)
    ? record.elements
    : record.elements && typeof record.elements === 'object'
      ? [record.elements]
      : []
  const out: Array<ComputerFrameTarget & { line: string }> = []
  const seen = new Set<string>()
  for (const entry of entries) {
    if (out.length >= MAX_OBSERVED_ELEMENTS) break
    if (typeof entry !== 'object' || entry === null) continue
    const element = entry as Record<string, unknown>
    const name = typeof element.name === 'string' ? element.name.replace(/\s+/g, ' ').trim() : ''
    const rect = element.bounds as Record<string, unknown> | null | undefined
    if (!name || !rect) continue
    const [x, y, w, h] = [rect.x, rect.y, rect.w, rect.h].map((value) => Number(value))
    if (![x, y, w, h].every((value) => Number.isFinite(value)) || w! <= 0 || h! <= 0) continue
    const centre = screenToFrame(
      { observationId: '', ...frame },
      Math.round(x! + w! / 2),
      Math.round(y! + h! / 2),
    )
    if (!centre) continue
    const type = typeof element.controlType === 'string' && element.controlType ? element.controlType : 'element'
    const label = `${type} ${JSON.stringify(name.slice(0, 60))}`
    const line = `${label} @${centre.x},${centre.y}`
    if (seen.has(line)) continue
    seen.add(line)
    out.push({ label, line, rect: { x: x!, y: y!, width: w!, height: h! } })
  }
  return out
}

export function describeObservedElements(
  raw: unknown,
  frame: { region: ComputerRect; imageWidth: number; imageHeight: number },
): string[] {
  return observedElementTargets(raw, frame).map((target) => target.line)
}

async function lookupObservedElements(
  signal: AbortSignal | undefined,
  lookup: (signal: AbortSignal) => Promise<unknown>,
): Promise<unknown> {
  const controller = new AbortController()
  const abort = (): void => controller.abort()
  signal?.addEventListener('abort', abort, { once: true })
  const timer = setTimeout(abort, OBSERVED_ELEMENTS_TIMEOUT_MS)
  try {
    return await lookup(controller.signal)
  } catch {
    return null
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', abort)
  }
}

const SETTLE_INITIAL_DELAY_MS = 300
const SETTLE_POLL_MS = 250
const SETTLE_MAX_CAPTURES = 6

async function captureSettled(
  backend: ComputerBackend,
  request: { path: string; region: ComputerRect; maxEdge: number },
  signal: AbortSignal | undefined,
): Promise<{ width: number; height: number; region: ComputerRect }> {
  await sleep(SETTLE_INITIAL_DELAY_MS, signal)
  let captured = await backend.capture(request, { signal })
  let previous = await readFile(request.path).catch(() => null)
  for (let attempt = 1; attempt < SETTLE_MAX_CAPTURES; attempt++) {
    await sleep(SETTLE_POLL_MS, signal)
    captured = await backend.capture(request, { signal })
    const current = await readFile(request.path).catch(() => null)
    if (previous && current && previous.equals(current)) break
    previous = current
  }
  return captured
}

export function createComputerObserveTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.observe',
    repeatSemantics: 'event',
    description:
      'Capture a PNG screenshot of the desktop, the foreground window, or a region, and attach it for visual inspection. Coordinates for computer.click / move_mouse / drag / scroll are pixels of the most recent screenshot (top-left is 0,0); the daemon maps them to the screen, including any crop or downscale. Pass `region` (in pixels of the previous screenshot) to zoom into small text or dense controls at higher resolution.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        note: { type: 'string', description: 'Optional short reason for this observation.' },
        scope: {
          type: 'string',
          enum: ['desktop', 'foreground'],
          description:
            'Capture the full virtual desktop or only the foreground window. Defaults to desktop.',
        },
        elements: {
          type: 'boolean',
          description:
            'Also list the named controls of the foreground window (buttons, fields, menu items, ...) with each centre as x,y in pixels of this screenshot, from the accessibility tree. Use those centres directly with computer.click for precise targeting.',
        },
        padding: {
          type: 'number',
          description:
            'With scope "foreground": extra screen pixels to include around the window so nearby menus, tooltips and dialogs stay in view. Defaults to 0.',
        },
        settle: {
          type: 'boolean',
          description:
            'Wait for the screen to stop changing (up to about 2 seconds) before capturing. Use right after an action that opens a window, loads content, or animates, so the screenshot shows the result instead of a transition.',
        },
        region: {
          type: 'object',
          description:
            'Optional zoom rectangle {x, y, width, height} in pixels of the previous screenshot. Overrides scope.',
          properties: {
            x: { type: 'number' },
            y: { type: 'number' },
            width: { type: 'number' },
            height: { type: 'number' },
          },
        },
      },
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const regionInput = parseObservationRegion(input.region)
      if (regionInput && 'error' in regionInput) return invalidInput(regionInput.error, start)
      const sessionId = frameSessionId(context)
      const requestedRegion = regionInput
        ? resolveComputerRegion(sessionId, regionInput, 'screenshot')
        : null
      const observationId = randomUUID()
      const dir = join(tmpdir(), 'sepilotd-computer-use', context?.sessionId ?? 'default')
      await mkdir(dir, { recursive: true })
      const path = join(dir, `${observationId}.png`)
      const maxEdge = computerMaxImageEdge()
      const params = {
        path,
        observationId,
        note: parseString(input.note).slice(0, 240),
        scope: requestedRegion ? 'region' : input.scope === 'foreground' ? 'foreground' : 'desktop',
        region: requestedRegion,
        padding: parseNumber(input.padding, 0, { min: 0, max: 2000 }),
        maxEdge,
      }
      try {
        if (!backend && input.settle === true) await sleep(SETTLE_INITIAL_DELAY_MS, context?.signal)
        if (backend) {
          const signal = context?.signal
          const [screen, windows, cursor] = await Promise.all([
            backend.screenBounds({ signal }),
            backend.listWindows({ signal }).catch(() => [] as ComputerWindowInfo[]),
            backend.cursorPosition({ signal }).catch(() => null),
          ])
          const foreground = windows.find((window) => window.foreground) ?? null
          let region: ComputerRect | null = screen
          let scope = params.scope
          if (scope === 'foreground' && !foreground?.bounds) scope = 'desktop'
          if (params.scope === 'region') {
            region = intersectRect(requestedRegion!, screen)
            if (!region) throw new Error('Requested region is outside the screen')
          } else if (scope === 'foreground' && foreground?.bounds) {
            region = intersectRect(
              {
                x: foreground.bounds.x - params.padding,
                y: foreground.bounds.y - params.padding,
                width: foreground.bounds.width + params.padding * 2,
                height: foreground.bounds.height + params.padding * 2,
              },
              screen,
            )
            if (!region) throw new Error('Foreground window bounds are outside the virtual screen')
          }
          const elementLookup =
            input.elements === true && foreground
              ? lookupObservedElements(signal, (lookupSignal) =>
                  backend.listElements(
                    { target: { hwnd: foreground.hwnd }, controlTypes: OBSERVED_ELEMENT_TYPES, max: 300 },
                    { signal: lookupSignal },
                  ),
                )
              : Promise.resolve(null)
          const captured = input.settle === true
            ? await captureSettled(backend, { path, region, maxEdge }, signal)
            : await backend.capture({ path, region, maxEdge }, { signal })
          const observedElements = observedElementTargets(await elementLookup, {
            region: captured.region,
            imageWidth: captured.width,
            imageHeight: captured.height,
          })
          const result = finishObservation(sessionId, {
            observationId,
            path,
            imageWidth: captured.width,
            imageHeight: captured.height,
            region: captured.region,
            scope,
            note: scope === params.scope
              ? params.note
              : [params.note, 'No window is in front, so the whole desktop was captured.'].filter(Boolean).join(' '),
            foregroundWindow: foreground
              ? {
                  hwnd: foreground.hwnd,
                  pid: foreground.pid,
                  processName: foreground.processName,
                  title: foreground.title,
                  bounds: foreground.bounds,
                }
              : null,
            cursor,
            capturedAt: new Date().toISOString(),
            targets: observedElements,
          })
          const images = await observationImage(result)
          return { ...successOutput(result, start), ...(images ? { images } : {}) }
        }
        const windowsElementLookup =
          input.elements === true
            ? lookupObservedElements(context?.signal, (lookupSignal) =>
                runPowerShellJson<unknown>(
                  buildComputerListElementsPowerShell({
                    foreground: true,
                    controlTypes: OBSERVED_ELEMENT_TYPES,
                    max: 300,
                  }),
                  { signal: lookupSignal, timeoutMs: OBSERVED_ELEMENTS_TIMEOUT_MS },
                ),
              )
            : Promise.resolve(null)
        const raw = await runPowerShellJson<{
          width: number
          height: number
          screenX: number
          screenY: number
          screenWidth: number
          screenHeight: number
          capturedAt: string
          scope: string
          foregroundWindow: unknown
          cursor: { x: number; y: number } | null
        }>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            'Add-Type -AssemblyName System.Windows.Forms',
            'Add-Type -AssemblyName System.Drawing',
            'Add-Type @"',
            'using System;',
            'using System.Runtime.InteropServices;',
            'using System.Text;',
            'public static class Win32Observation {',
            '  public struct POINT { public int X; public int Y; }',
            '  public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }',
            '  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();',
            '  [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder text, int count);',
            '  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint processId);',
            '  [DllImport("user32.dll")] public static extern bool GetCursorPos(out POINT point);',
            '  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);',
            '}',
            '"@',
            '$bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen',
            '$foregroundWindow = $null',
            '$foregroundBounds = $null',
            '$foregroundHwnd = [Win32Observation]::GetForegroundWindow()',
            'if ($foregroundHwnd -ne [IntPtr]::Zero) {',
            '  $foregroundTitleBuilder = New-Object System.Text.StringBuilder 1024',
            '  [Win32Observation]::GetWindowText($foregroundHwnd, $foregroundTitleBuilder, $foregroundTitleBuilder.Capacity) | Out-Null',
            '  [uint32]$foregroundPid = 0',
            '  [Win32Observation]::GetWindowThreadProcessId($foregroundHwnd, [ref]$foregroundPid) | Out-Null',
            '  $foregroundProcessName = $null',
            '  try {',
            '    if ($foregroundPid -gt 0) { $foregroundProcessName = (Get-Process -Id ([int]$foregroundPid) -ErrorAction Stop).ProcessName }',
            '  } catch {',
            '    $foregroundProcessName = $null',
            '  }',
            "  $foregroundRect = New-Object 'Win32Observation+RECT'",
            '  if ([Win32Observation]::GetWindowRect($foregroundHwnd, [ref]$foregroundRect)) {',
            '    $foregroundBounds = [PSCustomObject]@{',
            '      x = [int]$foregroundRect.Left',
            '      y = [int]$foregroundRect.Top',
            '      width = [int]($foregroundRect.Right - $foregroundRect.Left)',
            '      height = [int]($foregroundRect.Bottom - $foregroundRect.Top)',
            '    }',
            '  }',
            '  $foregroundWindow = [PSCustomObject]@{',
            '    hwnd = $foregroundHwnd.ToInt64()',
            '    pid = [int]$foregroundPid',
            '    processName = $foregroundProcessName',
            '    title = $foregroundTitleBuilder.ToString()',
            '    bounds = $foregroundBounds',
            '  }',
            '}',
            '$cursor = $null',
            "$cursorPoint = New-Object 'Win32Observation+POINT'",
            'if ([Win32Observation]::GetCursorPos([ref]$cursorPoint)) {',
            '  $cursor = [PSCustomObject]@{ x = [int]$cursorPoint.X; y = [int]$cursorPoint.Y }',
            '}',
            '$captureBounds = [PSCustomObject]@{ X = [int]$bounds.X; Y = [int]$bounds.Y; Width = [int]$bounds.Width; Height = [int]$bounds.Height }',
            '$captureScope = "desktop"',
            'if ($params.scope -eq "region") {',
            '  $left = [Math]::Max([int]$params.region.x, [int]$bounds.X)',
            '  $top = [Math]::Max([int]$params.region.y, [int]$bounds.Y)',
            '  $right = [Math]::Min([int]($params.region.x + $params.region.width), [int]($bounds.X + $bounds.Width))',
            '  $bottom = [Math]::Min([int]($params.region.y + $params.region.height), [int]($bounds.Y + $bounds.Height))',
            '  if ($right -le $left -or $bottom -le $top) { throw "Requested region is outside the screen" }',
            '  $captureBounds = [PSCustomObject]@{ X = $left; Y = $top; Width = [int]($right - $left); Height = [int]($bottom - $top) }',
            '  $captureScope = "region"',
            '} elseif ($params.scope -eq "foreground" -and $null -ne $foregroundBounds) {',
            '  $pad = [int]$params.padding',
            '  $left = [Math]::Max([int]$foregroundBounds.x - $pad, [int]$bounds.X)',
            '  $top = [Math]::Max([int]$foregroundBounds.y - $pad, [int]$bounds.Y)',
            '  $right = [Math]::Min([int]($foregroundBounds.x + $foregroundBounds.width + $pad), [int]($bounds.X + $bounds.Width))',
            '  $bottom = [Math]::Min([int]($foregroundBounds.y + $foregroundBounds.height + $pad), [int]($bounds.Y + $bounds.Height))',
            '  if ($right -le $left -or $bottom -le $top) { throw "Foreground window bounds are outside the virtual screen" }',
            '  $captureBounds = [PSCustomObject]@{ X = $left; Y = $top; Width = [int]($right - $left); Height = [int]($bottom - $top) }',
            '  $captureScope = "foreground"',
            '}',
            '$captureSize = New-Object System.Drawing.Size -ArgumentList ([int]$captureBounds.Width), ([int]$captureBounds.Height)',
            '$bitmap = New-Object System.Drawing.Bitmap -ArgumentList ([int]$captureBounds.Width), ([int]$captureBounds.Height)',
            '$graphics = [System.Drawing.Graphics]::FromImage($bitmap)',
            '$imageWidth = [int]$captureBounds.Width',
            '$imageHeight = [int]$captureBounds.Height',
            '$maxEdge = [int]$params.maxEdge',
            '$longestEdge = [Math]::Max($imageWidth, $imageHeight)',
            'if ($maxEdge -gt 0 -and $longestEdge -gt $maxEdge) {',
            '  $ratio = [double]$maxEdge / [double]$longestEdge',
            '  $imageWidth = [Math]::Max(1, [int][Math]::Round($captureBounds.Width * $ratio))',
            '  $imageHeight = [Math]::Max(1, [int][Math]::Round($captureBounds.Height * $ratio))',
            '}',
            'try {',
            '  $graphics.CopyFromScreen([int]$captureBounds.X, [int]$captureBounds.Y, 0, 0, $captureSize)',
            '  if ($imageWidth -ne [int]$captureBounds.Width -or $imageHeight -ne [int]$captureBounds.Height) {',
            '    $scaled = New-Object System.Drawing.Bitmap -ArgumentList $imageWidth, $imageHeight',
            '    $scaledGraphics = [System.Drawing.Graphics]::FromImage($scaled)',
            '    try {',
            '      $scaledGraphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic',
            '      $scaledGraphics.DrawImage($bitmap, 0, 0, $imageWidth, $imageHeight)',
            '      $scaled.Save($params.path, [System.Drawing.Imaging.ImageFormat]::Png)',
            '    } finally {',
            '      $scaledGraphics.Dispose()',
            '      $scaled.Dispose()',
            '    }',
            '  } else {',
            '    $bitmap.Save($params.path, [System.Drawing.Imaging.ImageFormat]::Png)',
            '  }',
            '} finally {',
            '  $graphics.Dispose()',
            '  $bitmap.Dispose()',
            '}',
            '[PSCustomObject]@{',
            '  width = $imageWidth',
            '  height = $imageHeight',
            '  screenX = [int]$captureBounds.X',
            '  screenY = [int]$captureBounds.Y',
            '  screenWidth = [int]$captureBounds.Width',
            '  screenHeight = [int]$captureBounds.Height',
            '  capturedAt = (Get-Date).ToString("o")',
            '  scope = $captureScope',
            '  foregroundWindow = $foregroundWindow',
            '  cursor = $cursor',
            '} | ConvertTo-Json -Compress -Depth 5',
          ].join('\n'),
          { signal: context?.signal, timeoutMs: 20_000 },
        )
        const imageWidth = Number(raw.width)
        const imageHeight = Number(raw.height)
        const region: ComputerRect = {
          x: Number(raw.screenX ?? 0),
          y: Number(raw.screenY ?? 0),
          width: Number(raw.screenWidth ?? raw.width),
          height: Number(raw.screenHeight ?? raw.height),
        }
        if (![imageWidth, imageHeight, region.width, region.height].every((value) => Number.isFinite(value) && value > 0)) {
          throw new Error('PowerShell returned an observation without valid image dimensions')
        }
        const result = finishObservation(sessionId, {
          observationId,
          path,
          imageWidth,
          imageHeight,
          region,
          scope: typeof raw.scope === 'string' ? raw.scope : params.scope,
          note: params.note,
          foregroundWindow: raw.foregroundWindow,
          cursor: raw.cursor ?? null,
          capturedAt: typeof raw.capturedAt === 'string' ? raw.capturedAt : new Date().toISOString(),
          targets: observedElementTargets(await windowsElementLookup, {
            region,
            imageWidth,
            imageHeight,
          }),
        })
        const images = await observationImage(result)
        return {
          ...successOutput(result, start),
          ...(images ? { images } : {}),
        }
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerClickTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.click',
    repeatSemantics: 'event',
    description:
      'Move the mouse pointer to a point and click. Either name a control listed in the latest observation\'s elements with element (clicks its exact centre; preferred for listed controls), or give x/y in pixels of the most recent computer.observe screenshot (screen units when space is "screen"). Supports double/triple clicks and held modifier keys. Use only after observing the intended target.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        element: {
          type: 'string',
          description: 'A control listed in the latest observation\'s elements, by name ("Close") or as listed (Button "Close"). Clicks its exact centre instead of x/y.',
        },
        x: { type: 'number', description: 'X coordinate (screenshot pixels by default). Not needed with element.' },
        y: { type: 'number', description: 'Y coordinate (screenshot pixels by default). Not needed with element.' },
        button: {
          type: 'string',
          enum: ['left', 'right', 'middle'],
          description: 'Mouse button. Defaults to left.',
        },
        doubleClick: { type: 'boolean', description: 'Whether to double-click.' },
        clickCount: {
          type: 'number',
          description: 'Number of clicks, 1-3 (3 selects a line/paragraph). Overrides doubleClick.',
        },
        modifiers: {
          type: 'array',
          items: { type: 'string', enum: ['ctrl', 'alt', 'shift', 'meta'] },
          description: 'Modifier keys held during the click (meta = Cmd on macOS, Win/Super elsewhere).',
        },
        space: SPACE_SCHEMA,
      },
      required: [],
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const elementName = typeof input.element === 'string' ? input.element.trim() : ''
      let point: { x: number; y: number }
      let resolved: { x: number; y: number; space: ComputerCoordinateSpace }
      let element: string | undefined
      if (elementName) {
        const frame = getComputerFrame(frameSessionId(context))
        const found = findFrameTarget(frame, elementName)
        if (!found.ok) return invalidInput(found.message, start)
        element = found.target.label
        resolved = { ...found.point, space: 'screenshot' }
        point = (frame && screenToFrame(frame, found.point.x, found.point.y)) ?? found.point
      } else {
        const parsed = parseComputerPointInput(input, 'required')
        if (!parsed.ok) return invalidInput(`${parsed.message} Or name a listed control with element.`, start)
        const fromPoint = resolveComputerPoint(
          frameSessionId(context),
          parsed.x,
          parsed.y,
          parseCoordinateSpace(input.space),
        )
        if (!fromPoint.ok) return invalidInput(fromPoint.message, start)
        point = parsed
        resolved = fromPoint
      }
      const clickCount =
        input.clickCount !== undefined
          ? parseNumber(input.clickCount, 1, { min: 1, max: 3 })
          : input.doubleClick === true
            ? 2
            : 1
      const modifiers = parseModifiers(input.modifiers)
      const params = {
        x: resolved.x,
        y: resolved.y,
        button: parseButton(input.button),
        doubleClick: clickCount === 2,
        clickCount,
        modifiers,
      }
      const report = {
        x: point.x,
        y: point.y,
        screenX: resolved.x,
        screenY: resolved.y,
        space: resolved.space,
        button: params.button,
        doubleClick: params.doubleClick,
        clickCount,
        modifiers,
      }
      const described = element
        ? { target: element }
        : describePointTarget(getComputerFrame(frameSessionId(context)), resolved.x, resolved.y)
      const pointTarget = described && 'nearbyTargets' in described
        ? { ...described, hint: 'To click a listed control exactly, pass its name as element instead of x and y.' }
        : described ?? {}
      try {
        if (backend) {
          await backend.click(
            { x: resolved.x, y: resolved.y, button: params.button, clickCount, modifiers },
            { signal: context?.signal },
          )
          return successOutput({ ...report, ...pointTarget }, start)
        }
        await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            'Add-Type -AssemblyName System.Windows.Forms',
            'Add-Type @"',
            'using System;',
            'using System.Runtime.InteropServices;',
            'public static class Win32Mouse {',
            '  [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);',
            '  [DllImport("user32.dll")] public static extern void mouse_event(uint dwFlags, uint dx, uint dy, uint dwData, UIntPtr dwExtraInfo);',
            '  [DllImport("user32.dll")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);',
            '}',
            '"@',
            '$bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen',
            '$maxX = $bounds.X + $bounds.Width - 1',
            '$maxY = $bounds.Y + $bounds.Height - 1',
            'if ([int]$params.x -lt $bounds.X -or [int]$params.x -gt $maxX -or [int]$params.y -lt $bounds.Y -or [int]$params.y -gt $maxY) {',
            '  throw "Coordinates ($($params.x), $($params.y)) are outside virtual screen bounds X=$($bounds.X)..$maxX Y=$($bounds.Y)..$maxY"',
            '}',
            '$down = 0x0002; $up = 0x0004',
            'if ($params.button -eq "right") { $down = 0x0008; $up = 0x0010 }',
            'elseif ($params.button -eq "middle") { $down = 0x0020; $up = 0x0040 }',
            '[Win32Mouse]::SetCursorPos([int]$params.x, [int]$params.y) | Out-Null',
            'Start-Sleep -Milliseconds 80',
            '$clickCount = [Math]::Max(1, [int]$params.clickCount)',
            '$modifierKeys = @{ ctrl = 0x11; alt = 0x12; shift = 0x10; meta = 0x5B }',
            '$heldKeys = @()',
            'foreach ($modifier in @($params.modifiers)) { if ($modifierKeys.ContainsKey([string]$modifier)) { $heldKeys += [byte]$modifierKeys[[string]$modifier] } }',
            'try {',
            '  foreach ($vk in $heldKeys) { [Win32Mouse]::keybd_event($vk, 0, 0, [UIntPtr]::Zero) }',
            '  if ($heldKeys.Count -gt 0) { Start-Sleep -Milliseconds 30 }',
            '  for ($i = 0; $i -lt $clickCount; $i++) {',
            '    [Win32Mouse]::mouse_event([uint32]$down, 0, 0, 0, [UIntPtr]::Zero)',
            '    Start-Sleep -Milliseconds 40',
            '    [Win32Mouse]::mouse_event([uint32]$up, 0, 0, 0, [UIntPtr]::Zero)',
            '    Start-Sleep -Milliseconds 80',
            '  }',
            '} finally {',
            '  foreach ($vk in $heldKeys) { [Win32Mouse]::keybd_event($vk, 0, 0x0002, [UIntPtr]::Zero) }',
            '}',
            '[PSCustomObject]@{ clicked = $true } | ConvertTo-Json -Compress',
          ].join('\n'),
          { signal: context?.signal },
        )
        return successOutput({ ...report, ...pointTarget }, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerMoveMouseTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.move_mouse',
    repeatSemantics: 'event',
    description:
      'Move the mouse pointer to a point without clicking. x/y are pixels of the most recent computer.observe screenshot unless space is "screen". Use for hover states, menus, and tooltips after observing the target.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        x: { type: 'number', description: 'X coordinate (screenshot pixels by default).' },
        y: { type: 'number', description: 'Y coordinate (screenshot pixels by default).' },
        space: SPACE_SCHEMA,
        durationMs: {
          type: 'number',
          description: 'Mouse move duration in milliseconds. Defaults to 0 and caps at 5000.',
        },
        steps: {
          type: 'number',
          description:
            'Number of intermediate mouse positions for smooth movement. Defaults to 1 and caps at 100.',
        },
      },
      required: ['x', 'y'],
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const point = parseComputerPointInput(input, 'required')
      if (!point.ok) return invalidInput(point.message, start)
      const resolved = resolveComputerPoint(
        frameSessionId(context),
        point.x,
        point.y,
        parseCoordinateSpace(input.space),
      )
      if (!resolved.ok) return invalidInput(resolved.message, start)
      const params = {
        x: resolved.x,
        y: resolved.y,
        durationMs: parseNumber(input.durationMs, 0, { min: 0, max: 5000 }),
        steps: parseNumber(input.steps, 1, { min: 1, max: 100 }),
      }
      const report = {
        x: point.x,
        y: point.y,
        screenX: resolved.x,
        screenY: resolved.y,
        space: resolved.space,
        durationMs: params.durationMs,
        steps: params.steps,
      }
      try {
        if (backend) {
          await backend.moveMouse(params, { signal: context?.signal })
          return successOutput(report, start)
        }
        await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            'Add-Type -AssemblyName System.Windows.Forms',
            'Add-Type @"',
            'using System;',
            'using System.Runtime.InteropServices;',
            'public static class Win32MoveMouse {',
            '  public struct POINT { public int X; public int Y; }',
            '  [DllImport("user32.dll")] public static extern bool GetCursorPos(out POINT point);',
            '  [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);',
            '}',
            '"@',
            '$bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen',
            '$maxX = $bounds.X + $bounds.Width - 1',
            '$maxY = $bounds.Y + $bounds.Height - 1',
            'if ([int]$params.x -lt $bounds.X -or [int]$params.x -gt $maxX -or [int]$params.y -lt $bounds.Y -or [int]$params.y -gt $maxY) {',
            '  throw "Move coordinates ($($params.x), $($params.y)) are outside virtual screen bounds X=$($bounds.X)..$maxX Y=$($bounds.Y)..$maxY"',
            '}',
            "$startPoint = New-Object 'Win32MoveMouse+POINT'",
            '$hasStart = [Win32MoveMouse]::GetCursorPos([ref]$startPoint)',
            '$startX = if ($hasStart) { [int]$startPoint.X } else { [int]$params.x }',
            '$startY = if ($hasStart) { [int]$startPoint.Y } else { [int]$params.y }',
            '$steps = [int]$params.steps',
            '$sleepMs = if ($steps -gt 0) { [int][Math]::Floor([int]$params.durationMs / $steps) } else { 0 }',
            'for ($i = 1; $i -le $steps; $i++) {',
            '  $progress = [double]$i / [double]$steps',
            '  $x = [int][Math]::Round($startX + (([int]$params.x - $startX) * $progress))',
            '  $y = [int][Math]::Round($startY + (([int]$params.y - $startY) * $progress))',
            '  [Win32MoveMouse]::SetCursorPos($x, $y) | Out-Null',
            '  if ($sleepMs -gt 0) { Start-Sleep -Milliseconds $sleepMs }',
            '}',
            '[PSCustomObject]@{ moved = $true } | ConvertTo-Json -Compress',
          ].join('\n'),
          { signal: context?.signal },
        )
        return successOutput(report, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

function parseDragPath(input: Record<string, unknown>): Array<{ x: number; y: number }> | { error: string } {
  if (input.path !== undefined) {
    if (!Array.isArray(input.path) || input.path.length < 2 || input.path.length > 50) {
      return { error: 'path must be an array of 2 to 50 {x, y} points.' }
    }
    const points: Array<{ x: number; y: number }> = []
    for (const entry of input.path) {
      const record = typeof entry === 'object' && entry !== null ? (entry as Record<string, unknown>) : {}
      const x = parseFiniteInteger(record.x)
      const y = parseFiniteInteger(record.y)
      if (x === null || y === null) return { error: 'Every path point needs finite x and y.' }
      points.push({ x, y })
    }
    return points
  }
  const drag = parseComputerDragInput(input)
  if (!drag.ok) return { error: drag.message }
  return [
    { x: drag.fromX, y: drag.fromY },
    { x: drag.toX, y: drag.toY },
  ]
}

export function createComputerDragTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.drag',
    repeatSemantics: 'event',
    description:
      'Press a mouse button, drag along a path, and release. Give fromX/fromY/toX/toY for a straight drag or `path` for a multi-point gesture. Coordinates are pixels of the most recent computer.observe screenshot unless space is "screen". Use for sliders, selection, window moves, and canvas-style GUI actions after observing the target.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        fromX: { type: 'number', description: 'X coordinate where the drag starts.' },
        fromY: { type: 'number', description: 'Y coordinate where the drag starts.' },
        toX: { type: 'number', description: 'X coordinate where the drag ends.' },
        toY: { type: 'number', description: 'Y coordinate where the drag ends.' },
        path: {
          type: 'array',
          description: 'Alternative to from/to: 2-50 {x, y} points the pointer passes through in order.',
          items: {
            type: 'object',
            properties: { x: { type: 'number' }, y: { type: 'number' } },
            required: ['x', 'y'],
          },
        },
        space: SPACE_SCHEMA,
        button: {
          type: 'string',
          enum: ['left', 'right', 'middle'],
          description: 'Mouse button to hold while dragging. Defaults to left.',
        },
        durationMs: {
          type: 'number',
          description: 'Drag duration in milliseconds. Defaults to 400 and caps at 5000.',
        },
        steps: {
          type: 'number',
          description: 'Number of intermediate mouse positions. Defaults to 12 and caps at 100.',
        },
      },
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const requested = parseDragPath(input)
      if ('error' in requested) return invalidInput(requested.error, start)
      const space = parseCoordinateSpace(input.space)
      const sessionId = frameSessionId(context)
      const screenPath: Array<{ x: number; y: number }> = []
      let resolvedSpace: ComputerCoordinateSpace = space
      for (const [index, point] of requested.entries()) {
        const label = index === 0 ? 'Drag from coordinates' : index === requested.length - 1 ? 'Drag to coordinates' : 'Drag path coordinates'
        const resolved = resolveComputerPoint(sessionId, point.x, point.y, space, label)
        if (!resolved.ok) return invalidInput(resolved.message, start)
        resolvedSpace = resolved.space
        screenPath.push({ x: resolved.x, y: resolved.y })
      }
      const button = parseButton(input.button)
      const durationMs = parseNumber(input.durationMs, 400, { min: 0, max: 5000 })
      const steps = parseNumber(input.steps, 12, { min: 1, max: 100 })
      const first = requested[0]!
      const last = requested.at(-1)!
      const report = {
        fromX: first.x,
        fromY: first.y,
        toX: last.x,
        toY: last.y,
        points: requested.length,
        screenPath,
        space: resolvedSpace,
        button,
        durationMs,
        steps,
      }
      try {
        if (backend) {
          await backend.drag({ path: screenPath, button, durationMs, steps }, { signal: context?.signal })
          return successOutput(report, start)
        }
        const points = interpolatePath(screenPath, steps)
        const params = {
          start: screenPath[0],
          points,
          button,
          sleepMs: points.length > 0 ? Math.floor(durationMs / points.length) : 0,
        }
        await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            'Add-Type -AssemblyName System.Windows.Forms',
            'Add-Type @"',
            'using System;',
            'using System.Runtime.InteropServices;',
            'public static class Win32Drag {',
            '  [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);',
            '  [DllImport("user32.dll")] public static extern void mouse_event(uint dwFlags, uint dx, uint dy, uint dwData, UIntPtr dwExtraInfo);',
            '}',
            '"@',
            '$bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen',
            '$maxX = $bounds.X + $bounds.Width - 1',
            '$maxY = $bounds.Y + $bounds.Height - 1',
            '$points = @($params.points)',
            'foreach ($point in @($params.start) + $points) {',
            '  if ([int]$point.x -lt $bounds.X -or [int]$point.x -gt $maxX -or [int]$point.y -lt $bounds.Y -or [int]$point.y -gt $maxY) {',
            '    throw "Drag coordinates ($($point.x), $($point.y)) are outside virtual screen bounds X=$($bounds.X)..$maxX Y=$($bounds.Y)..$maxY"',
            '  }',
            '}',
            '$down = 0x0002; $up = 0x0004',
            'if ($params.button -eq "right") { $down = 0x0008; $up = 0x0010 }',
            'elseif ($params.button -eq "middle") { $down = 0x0020; $up = 0x0040 }',
            '$sleepMs = [int]$params.sleepMs',
            '[Win32Drag]::SetCursorPos([int]$params.start.x, [int]$params.start.y) | Out-Null',
            'Start-Sleep -Milliseconds 80',
            '[Win32Drag]::mouse_event([uint32]$down, 0, 0, 0, [UIntPtr]::Zero)',
            'try {',
            '  foreach ($point in $points) {',
            '    [Win32Drag]::SetCursorPos([int]$point.x, [int]$point.y) | Out-Null',
            '    if ($sleepMs -gt 0) { Start-Sleep -Milliseconds $sleepMs }',
            '  }',
            '} finally {',
            '  [Win32Drag]::mouse_event([uint32]$up, 0, 0, 0, [UIntPtr]::Zero)',
            '}',
            '[PSCustomObject]@{ dragged = $true } | ConvertTo-Json -Compress',
          ].join('\n'),
          { signal: context?.signal },
        )
        return successOutput(report, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerTypeTextTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.type_text',
    repeatSemantics: 'event',
    description:
      'Type text into the focused application. When hwnd, pid, or title is provided, the tool refocuses that window before input. Unicode is supported; the input method (clipboard paste or key synthesis) defaults to the most reliable one for the platform.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        text: { type: 'string', description: 'Text to type or paste.' },
        paste: {
          type: 'boolean',
          description:
            'Force clipboard paste (true) or key-by-key typing (false). By default the platform picks the reliable path: paste on Windows/macOS; on Linux, key synthesis for plain ASCII and paste for other characters.',
        },
        restoreClipboard: {
          type: 'boolean',
          description: 'Restore the previous clipboard contents after paste. Defaults to true.',
        },
        pressEnter: {
          type: 'boolean',
          description:
            'Press Enter after the text, to submit a search box, address bar, file-name field, or dialog. Defaults to false.',
        },
        hwnd: {
          type: 'number',
          description: 'Optional target window handle to refocus before typing.',
        },
        pid: {
          type: 'number',
          description: 'Optional target process id to refocus before typing.',
        },
        title: {
          type: 'string',
          description:
            'Optional case-insensitive target window title substring to refocus before typing.',
        },
      },
      required: ['text'],
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const params = {
        text: parseString(input.text),
        sendKeysText: parseString(input.text).replace(/[+^%~(){}[\]]/g, '{$&}'),
        paste: input.paste !== false,
        restoreClipboard: input.restoreClipboard !== false,
        pressEnter: input.pressEnter === true,
        hwnd: input.hwnd,
        pid: input.pid,
        title: parseString(input.title).trim(),
      }
      try {
        if (backend) {
          const signal = context?.signal
          const target = parseWindowTarget(input)
          let focus = { focused: false, focusVerified: false, foregroundHwnd: 0 }
          if (hasWindowTarget(target)) {
            focus = await backend.focusWindow(target, { signal })
            if (!focus.focused) throw new Error('Target window could not be focused before typing')
            await sleep(120, signal)
          }
          const typed = await backend.typeText(
            {
              text: params.text,
              paste: typeof input.paste === 'boolean' ? input.paste : undefined,
              restoreClipboard: params.restoreClipboard,
            },
            { signal },
          )
          if (params.pressEnter) {
            await sleep(80, signal)
            await backend.pressKeys({ modifiers: [], key: 'ENTER' }, { signal })
          }
          return successOutput(
            {
              ...typed,
              pressedEnter: params.pressEnter,
              focused: focus.focused,
              focusVerified: focus.focusVerified,
              foregroundHwnd: focus.foregroundHwnd,
              setForegroundReturned: focus.focused,
            },
            start,
          )
        }
        const result = await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            'Add-Type -AssemblyName System.Windows.Forms',
            ...buildComputerFocusPowerShellType(),
            ...buildComputerFocusPowerShellFunction(),
            '$focusResult = [PSCustomObject]@{ focused = $false; setForegroundReturned = $false; foregroundHwnd = 0 }',
            '$targetHwnd = [IntPtr]::Zero',
            'if ($params.hwnd) {',
            '  $targetHwnd = [IntPtr]([Int64]$params.hwnd)',
            '} elseif ($params.pid) {',
            '  $targetProcess = Get-Process -Id ([int]$params.pid) -ErrorAction Stop',
            '  $targetHwnd = [IntPtr]$targetProcess.MainWindowHandle',
            '} elseif ($params.title) {',
            '  $targetProcess = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle -like ("*" + $params.title + "*") } | Select-Object -First 1',
            '  if ($targetProcess) { $targetHwnd = [IntPtr]$targetProcess.MainWindowHandle }',
            '}',
            'if ($targetHwnd -ne [IntPtr]::Zero) {',
            '  $focusResult = Invoke-SepilotForeground -TargetHwnd $targetHwnd',
            '  if (-not $focusResult.focused) { throw "Target window could not be focused before typing" }',
            '}',
            '$clipboardRestored = $false',
            'if ($params.paste) {',
            '  $previousClipboardData = $null',
            '  $hadClipboardData = $false',
            '  if ($params.restoreClipboard) {',
            '    try {',
            '      $previousClipboardData = [System.Windows.Forms.Clipboard]::GetDataObject()',
            '      $hadClipboardData = $null -ne $previousClipboardData',
            '    } catch {',
            '      $previousClipboardData = $null',
            '      $hadClipboardData = $false',
            '    }',
            '  }',
            '  [System.Windows.Forms.Clipboard]::SetText([string]$params.text)',
            '  Start-Sleep -Milliseconds 80',
            '  [System.Windows.Forms.SendKeys]::SendWait("^v")',
            '  Start-Sleep -Milliseconds 120',
            '  if ($params.restoreClipboard) {',
            '    try {',
            '      if ($hadClipboardData) {',
            '        [System.Windows.Forms.Clipboard]::SetDataObject($previousClipboardData, $true)',
            '      } else {',
            '        [System.Windows.Forms.Clipboard]::Clear()',
            '      }',
            '      $clipboardRestored = $true',
            '    } catch {',
            '      $clipboardRestored = $false',
            '    }',
            '  }',
            '} else {',
            '  [System.Windows.Forms.SendKeys]::SendWait([string]$params.sendKeysText)',
            '}',
            'if ($params.pressEnter) {',
            '  Start-Sleep -Milliseconds 80',
            '  [System.Windows.Forms.SendKeys]::SendWait("{ENTER}")',
            '}',
            '[PSCustomObject]@{ chars = ([string]$params.text).Length; paste = [bool]$params.paste; restoreClipboard = [bool]$params.restoreClipboard; clipboardRestored = [bool]$clipboardRestored; pressedEnter = [bool]$params.pressEnter; focused = [bool]$focusResult.focused; focusVerified = [bool]$focusResult.focused; foregroundHwnd = [Int64]$focusResult.foregroundHwnd; setForegroundReturned = [bool]$focusResult.setForegroundReturned } | ConvertTo-Json -Compress',
          ].join('\n'),
          { signal: context?.signal },
        )
        return successOutput(result, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

const WINDOWS_NAMED_VIRTUAL_KEYS: Record<string, number> = {
  ENTER: 0x0d, ESC: 0x1b, TAB: 0x09, SPACE: 0x20, BACKSPACE: 0x08, DELETE: 0x2e, INSERT: 0x2d,
  HOME: 0x24, END: 0x23, PAGEUP: 0x21, PAGEDOWN: 0x22, UP: 0x26, DOWN: 0x28, LEFT: 0x25, RIGHT: 0x27,
}
const WINDOWS_MODIFIER_VIRTUAL_KEYS: Record<ComputerModifier, number> = {
  ctrl: 0x11,
  alt: 0x12,
  shift: 0x10,
  meta: 0x5b,
}

function windowsVirtualKey(key: string): number | null {
  if (key.length === 1) {
    if (/^[a-z0-9]$/i.test(key)) return key.toUpperCase().charCodeAt(0)
    return key === ' ' ? 0x20 : null
  }
  const fn = /^F(\d+)$/.exec(key)
  if (fn) return 0x70 + Number(fn[1]) - 1
  return WINDOWS_NAMED_VIRTUAL_KEYS[key] ?? null
}

export function buildComputerWinKeyChordPowerShell(keys: string[], chord: ComputerKeyChord): string {
  const virtualKey = windowsVirtualKey(chord.key)
  if (virtualKey === null) {
    throw new ComputerBackendError(
      `Key '${chord.key}' cannot be combined with the Windows key.`,
      'INVALID_INPUT_PERMANENT',
    )
  }
  const params = {
    keys,
    modifiers: chord.modifiers.map((modifier) => WINDOWS_MODIFIER_VIRTUAL_KEYS[modifier]),
    key: virtualKey,
  }
  return [
    `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
    'Add-Type @"',
    'using System;',
    'using System.Runtime.InteropServices;',
    'public static class Win32Keys {',
    '  [DllImport("user32.dll")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);',
    '}',
    '"@',
    '$held = @($params.modifiers | ForEach-Object { [byte]$_ })',
    'try {',
    '  foreach ($vk in $held) { [Win32Keys]::keybd_event($vk, 0, 0, [UIntPtr]::Zero) }',
    '  Start-Sleep -Milliseconds 30',
    '  [Win32Keys]::keybd_event([byte]$params.key, 0, 0, [UIntPtr]::Zero)',
    '  Start-Sleep -Milliseconds 30',
    '  [Win32Keys]::keybd_event([byte]$params.key, 0, 0x0002, [UIntPtr]::Zero)',
    '} finally {',
    '  foreach ($vk in $held) { [Win32Keys]::keybd_event($vk, 0, 0x0002, [UIntPtr]::Zero) }',
    '}',
    '[PSCustomObject]@{ keys = $params.keys; sequence = "virtual-keys" } | ConvertTo-Json -Compress -Depth 4',
  ].join('\n')
}

export function createComputerHotkeyTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.hotkey',
    repeatSemantics: 'event',
    description:
      'Send a key press or keyboard shortcut to the currently focused application. Examples: ["CTRL","L"], ["ALT","F4"], ["ENTER"], ["CMD","SPACE"]. Use CMD/META for the Command key on macOS and the Windows/Super key elsewhere.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        keys: {
          oneOf: [{ type: 'array', items: { type: 'string' } }, { type: 'string' }],
          description: 'Shortcut keys as an array or CTRL+L style string.',
        },
      },
      required: ['keys'],
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const keys = normalizeKeys(input.keys)
      const chord = parseKeyChord(keys)
      if ('error' in chord) return invalidInput(chord.error, start)
      if (backend) {
        try {
          await backend.pressKeys(chord, { signal: context?.signal })
          return successOutput({ keys, modifiers: chord.modifiers, key: chord.key }, start)
        } catch (error) {
          return errorOutput(error, start)
        }
      }
      if (chord.modifiers.includes('meta')) {
        try {
          const result = await runPowerShellJson<unknown>(buildComputerWinKeyChordPowerShell(keys, chord), {
            signal: context?.signal,
          })
          return successOutput(result, start)
        } catch (error) {
          return errorOutput(error, start)
        }
      }
      const sequence = toSendKeys(keys)
      if (!sequence) return invalidInput('keys must contain at least one non-modifier key', start)
      const params = { keys, sequence }
      try {
        const result = await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            'Add-Type -AssemblyName System.Windows.Forms',
            '[System.Windows.Forms.SendKeys]::SendWait([string]$params.sequence)',
            '[PSCustomObject]@{ keys = $params.keys; sequence = $params.sequence } | ConvertTo-Json -Compress -Depth 4',
          ].join('\n'),
          { signal: context?.signal },
        )
        return successOutput(result, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerScrollTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.scroll',
    repeatSemantics: 'event',
    description:
      'Scroll the mouse wheel, optionally after moving the pointer to a point (pixels of the most recent screenshot unless space is "screen"). Negative deltaY scrolls down, positive scrolls up; negative deltaX scrolls left, positive scrolls right. 120 is one wheel notch.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        x: { type: 'number', description: 'Optional X coordinate to scroll at.' },
        y: { type: 'number', description: 'Optional Y coordinate to scroll at.' },
        space: SPACE_SCHEMA,
        deltaY: {
          type: 'number',
          description:
            'Vertical wheel delta. Negative scrolls down, positive scrolls up. Defaults to -600 when deltaX is not given.',
        },
        deltaX: {
          type: 'number',
          description: 'Horizontal wheel delta. Negative scrolls left, positive scrolls right. Defaults to 0.',
        },
      },
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const point = parseComputerPointInput(input, 'optional')
      if (!point.ok) return invalidInput(point.message, start)
      let screenPoint: { x: number; y: number } | null = null
      let space: ComputerCoordinateSpace | null = null
      if (point.hasPoint) {
        const resolved = resolveComputerPoint(
          frameSessionId(context),
          point.x,
          point.y,
          parseCoordinateSpace(input.space),
          'Scroll coordinates',
        )
        if (!resolved.ok) return invalidInput(resolved.message, start)
        screenPoint = { x: resolved.x, y: resolved.y }
        space = resolved.space
      }
      const deltaX = parseNumber(input.deltaX, 0, { min: -5000, max: 5000 })
      const params = {
        hasPoint: point.hasPoint,
        x: screenPoint?.x ?? 0,
        y: screenPoint?.y ?? 0,
        deltaY: parseNumber(input.deltaY, deltaX === 0 ? -600 : 0, { min: -5000, max: 5000 }),
        deltaX,
      }
      const report = {
        deltaY: params.deltaY,
        deltaX: params.deltaX,
        x: point.hasPoint ? point.x : null,
        y: point.hasPoint ? point.y : null,
        ...(screenPoint ? { screenX: screenPoint.x, screenY: screenPoint.y, space } : {}),
      }
      try {
        if (backend) {
          await backend.scroll(
            {
              ...(screenPoint ? { x: screenPoint.x, y: screenPoint.y } : {}),
              deltaY: params.deltaY,
              deltaX: params.deltaX,
            },
            { signal: context?.signal },
          )
          return successOutput(report, start)
        }
        await runPowerShellJson<unknown>(
          [
            `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
            'Add-Type -AssemblyName System.Windows.Forms',
            'Add-Type @"',
            'using System;',
            'using System.Runtime.InteropServices;',
            'public static class Win32Wheel {',
            '  [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);',
            '  [DllImport("user32.dll")] public static extern void mouse_event(uint dwFlags, uint dx, uint dy, int dwData, UIntPtr dwExtraInfo);',
            '}',
            '"@',
            'if ($params.hasPoint) {',
            '  $bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen',
            '  $maxX = $bounds.X + $bounds.Width - 1',
            '  $maxY = $bounds.Y + $bounds.Height - 1',
            '  if ([int]$params.x -lt $bounds.X -or [int]$params.x -gt $maxX -or [int]$params.y -lt $bounds.Y -or [int]$params.y -gt $maxY) {',
            '    throw "Scroll coordinates ($($params.x), $($params.y)) are outside virtual screen bounds X=$($bounds.X)..$maxX Y=$($bounds.Y)..$maxY"',
            '  }',
            '}',
            'if ($params.hasPoint) { [Win32Wheel]::SetCursorPos([int]$params.x, [int]$params.y) | Out-Null; Start-Sleep -Milliseconds 50 }',
            'if ([int]$params.deltaY -ne 0) { [Win32Wheel]::mouse_event(0x0800, 0, 0, [int]$params.deltaY, [UIntPtr]::Zero) }',
            'if ([int]$params.deltaX -ne 0) { [Win32Wheel]::mouse_event(0x1000, 0, 0, [int]$params.deltaX, [UIntPtr]::Zero) }',
            '[PSCustomObject]@{ scrolled = $true } | ConvertTo-Json -Compress',
          ].join('\n'),
          { signal: context?.signal },
        )
        return successOutput(report, start)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerWaitTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.wait',
    repeatSemantics: 'event',
    description: 'Wait for a short period before observing again after a GUI action.',
    resumeSafety: 'replay-safe',
    inputSchema: {
      type: 'object',
      properties: {
        ms: {
          type: 'number',
          description: 'Milliseconds to wait. Defaults to 1000 and caps at 30000.',
        },
      },
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const ms = parseNumber(input.ms, 1000, { min: 0, max: 30_000 })
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, ms)
        context?.signal?.addEventListener(
          'abort',
          () => {
            clearTimeout(timer)
            reject(new Error('computer.wait aborted'))
          },
          { once: true },
        )
      })
      return successOutput({ waitedMs: ms }, start)
    },
  }
}

interface FormattedElement {
  name: string
  controlType: string
  center: [number, number] | null
  bounds: [number, number, number, number] | null
  automationId?: string
  value?: string
  states?: string[]
}

export function formatElementsOutput(raw: unknown, options: { nameFilter: string; max: number }): string {
  const record = typeof raw === 'object' && raw !== null ? (raw as Record<string, unknown>) : {}
  const rawElements = Array.isArray(record.elements)
    ? record.elements
    : record.elements && typeof record.elements === 'object'
      ? [record.elements]
      : []
  const all: FormattedElement[] = []
  for (const entry of rawElements) {
    if (typeof entry !== 'object' || entry === null) continue
    const element = entry as Record<string, unknown>
    const name = typeof element.name === 'string' ? element.name : ''
    if (!name || (options.nameFilter && !name.toLowerCase().includes(options.nameFilter))) continue
    const rect = element.bounds as Record<string, unknown> | null | undefined
    const numbers = rect ? [rect.x, rect.y, rect.w, rect.h].map((value) => Number(value)) : []
    const bounds =
      numbers.length === 4 && numbers.every((value) => Number.isFinite(value))
        ? (numbers as [number, number, number, number])
        : null
    all.push({
      name,
      controlType: typeof element.controlType === 'string' ? element.controlType : '',
      center: bounds ? [Math.round(bounds[0] + bounds[2] / 2), Math.round(bounds[1] + bounds[3] / 2)] : null,
      bounds,
      ...(typeof element.automationId === 'string' && element.automationId
        ? { automationId: element.automationId }
        : {}),
      ...(typeof element.value === 'string' && element.value ? { value: element.value } : {}),
      ...(Array.isArray(element.states) && element.states.length > 0
        ? { states: element.states.map((state) => String(state)) }
        : {}),
    })
  }
  const kept = all.slice(0, options.max)
  const truncated = record.truncated === true || all.length > kept.length
  const header = {
    hwnd: record.hwnd ?? null,
    ...(record.pid !== undefined ? { pid: record.pid } : {}),
    controlTypes: record.controlTypes ?? [],
    count: kept.length,
    truncated,
    coordinateSpace: 'screen',
    usage: 'center/bounds are absolute screen coordinates ([x, y] and [x, y, width, height]); click a center with space:"screen".',
    ...(truncated ? { hint: 'More elements exist. Narrow with `name` or `controlTypes`, or raise `max`.' } : {}),
  }
  const lines = kept.map((element) => `    ${JSON.stringify(element)}`)
  return `${JSON.stringify(header, null, 2).slice(0, -2)},\n  "elements": [\n${lines.join(',\n')}\n  ]\n}`
}

export interface ComputerListElementsPowerShellParams {
  hwnd?: unknown
  pid?: unknown
  title?: string
  foreground?: boolean
  controlTypes: string[]
  max: number
}

export function buildComputerListElementsPowerShell(params: ComputerListElementsPowerShellParams): string {
  return [
    `$params = ConvertFrom-Json -InputObject '${psJson(params)}'`,
    'Add-Type -AssemblyName UIAutomationClient',
    'Add-Type -AssemblyName UIAutomationTypes',
    '$hwnd = [IntPtr]::Zero',
    'if ($params.hwnd) { $hwnd = [IntPtr]([Int64]$params.hwnd) }',
    'elseif ($params.pid) {',
    '  $proc = Get-Process -Id ([int]$params.pid) -ErrorAction SilentlyContinue',
    '  if ($proc) { $hwnd = [IntPtr]$proc.MainWindowHandle }',
    '} elseif ($params.title) {',
    '  $proc = Get-Process | Where-Object { $_.MainWindowHandle -ne 0 -and $_.MainWindowTitle -like ("*" + $params.title + "*") } | Select-Object -First 1',
    '  if ($proc) { $hwnd = [IntPtr]$proc.MainWindowHandle }',
    '}',
    'if ($hwnd -eq [IntPtr]::Zero -and $params.foreground) {',
    '  Add-Type @"',
    'using System;',
    'using System.Runtime.InteropServices;',
    'public static class Win32ElementsForeground {',
    '  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();',
    '}',
    '"@',
    '  $hwnd = [Win32ElementsForeground]::GetForegroundWindow()',
    '}',
    'if ($hwnd -eq [IntPtr]::Zero) { throw "No matching window found" }',
    '$ctMap = @{',
    '  "ListItem" = [System.Windows.Automation.ControlType]::ListItem',
    '  "Button" = [System.Windows.Automation.ControlType]::Button',
    '  "TreeItem" = [System.Windows.Automation.ControlType]::TreeItem',
    '  "Edit" = [System.Windows.Automation.ControlType]::Edit',
    '  "Text" = [System.Windows.Automation.ControlType]::Text',
    '  "MenuItem" = [System.Windows.Automation.ControlType]::MenuItem',
    '  "TabItem" = [System.Windows.Automation.ControlType]::TabItem',
    '  "CheckBox" = [System.Windows.Automation.ControlType]::CheckBox',
    '  "RadioButton" = [System.Windows.Automation.ControlType]::RadioButton',
    '  "Hyperlink" = [System.Windows.Automation.ControlType]::Hyperlink',
    '  "ComboBox" = [System.Windows.Automation.ControlType]::ComboBox',
    '  "Slider" = [System.Windows.Automation.ControlType]::Slider',
    '}',
    '$wanted = @()',
    'foreach ($n in $params.controlTypes) { if ($ctMap.ContainsKey([string]$n)) { $wanted += $ctMap[[string]$n] } }',
    'if ($wanted.Count -eq 0) { throw "No supported controlTypes" }',
    '$root = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)',
    'if (-not $root) { throw "FromHandle returned null for hwnd=$hwnd" }',
    '$controlTypeProp = [System.Windows.Automation.AutomationElement]::ControlTypeProperty',
    '$conditions = @()',
    'foreach ($ct in $wanted) {',
    '  $conditions += New-Object System.Windows.Automation.PropertyCondition($controlTypeProp, $ct)',
    '}',
    '$cond = if ($conditions.Count -eq 1) { $conditions[0] } else { New-Object System.Windows.Automation.OrCondition($conditions) }',
    '$elements = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)',
    '$out = New-Object System.Collections.ArrayList',
    '$count = 0',
    'foreach ($el in $elements) {',
    '  if ($count -ge [int]$params.max) { break }',
    '  $name = ""',
    '  try { $name = [string]$el.Current.Name } catch { }',
    '  if ([string]::IsNullOrEmpty($name)) { continue }',
    '  $ctName = ""',
    '  try { $ctName = $el.Current.ControlType.LocalizedControlType } catch { }',
    '  $aid = ""',
    '  try { $aid = [string]$el.Current.AutomationId } catch { }',
    '  $rect = $null',
    '  try {',
    '    $r = $el.Current.BoundingRectangle',
    '    if ($r -and -not $r.IsEmpty) {',
    '      $rect = [PSCustomObject]@{ x=[int]$r.X; y=[int]$r.Y; w=[int]$r.Width; h=[int]$r.Height }',
    '    }',
    '  } catch { }',
    '  [void]$out.Add([PSCustomObject]@{ name = $name; controlType = $ctName; automationId = $aid; bounds = $rect })',
    '  $count++',
    '}',
    '[PSCustomObject]@{',
    '  hwnd = $hwnd.ToInt64()',
    '  controlTypes = $params.controlTypes',
    '  count = $out.Count',
    '  truncated = ($elements.Count -gt $out.Count)',
    '  elements = $out',
    '} | ConvertTo-Json -Compress -Depth 6',
  ].join('\n')
}

export function createComputerListElementsTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.list_elements',
    repeatSemantics: 'event',
    description:
      'Enumerate named accessibility elements (buttons, list items, text fields, menu items, ...) inside a window through the platform accessibility tree (UI Automation, macOS Accessibility, AT-SPI). More reliable than reading a screenshot for standard controls. Element bounds are absolute screen coordinates: click the centre with space:"screen".',
    resumeSafety: 'replay-safe',
    inputSchema: {
      type: 'object',
      properties: {
        hwnd: { type: 'number', description: 'Window handle from computer.list_windows.' },
        pid: { type: 'number', description: 'Process id; the tool resolves the main window.' },
        title: {
          type: 'string',
          description: 'Case-insensitive title substring; first matching window wins.',
        },
        controlTypes: {
          type: 'array',
          items: { type: 'string' },
          description:
            'Control types to keep: ListItem, Button, TreeItem, Edit, Text, MenuItem, TabItem, CheckBox, RadioButton, Hyperlink. Defaults to ["ListItem","Button","TreeItem"].',
        },
        name: {
          type: 'string',
          description: 'Optional case-insensitive substring; keep only elements whose name contains it.',
        },
        max: {
          type: 'number',
          description: 'Maximum elements to return. Defaults to 80.',
        },
      },
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) return unsupportedPlatform(start)
      const nameFilter = parseString(input.name).trim().toLowerCase()
      const requestedMax = parseNumber(input.max, 80, { min: 1, max: 1000 })
      const params = {
        hwnd: input.hwnd,
        pid: input.pid,
        title: parseString(input.title).trim(),
        controlTypes: Array.isArray(input.controlTypes)
          ? input.controlTypes.map((value) => String(value))
          : ['ListItem', 'Button', 'TreeItem'],
        max: nameFilter ? 1000 : requestedMax,
      }
      const finish = (raw: unknown): ToolResult => ({
        output: formatElementsOutput(raw, { nameFilter, max: requestedMax }),
        status: 'success',
        durationMs: Date.now() - start,
      })
      try {
        if (backend) {
          return finish(
            await backend.listElements(
              { target: parseWindowTarget(input), controlTypes: params.controlTypes, max: params.max },
              { signal: context?.signal },
            ),
          )
        }
        const result = await runPowerShellJson<unknown>(buildComputerListElementsPowerShell(params), {
          signal: context?.signal,
          timeoutMs: 20_000,
        })
        return finish(result)
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export function createComputerStatusTool(): ToolDefinitionRuntime {
  return {
    name: 'computer.status',
    description:
      'Report whether desktop control is ready on this machine: backend, screen size, and for each capability (screenshot, input, windows, elements, clipboard) whether it is available and how to enable it (OS permission, display session, or missing helper). Call this first when a computer.* tool fails with a permission, display, or dependency error, and relay the hint to the user instead of retrying.',
    resumeSafety: 'replay-safe',
    inputSchema: {
      type: 'object',
      properties: {},
    },
    async execute(_input, context): Promise<ToolResult> {
      const start = Date.now()
      const backend = nativeBackend()
      if (!backend && !isWindows()) {
        return successOutput(
          {
            platform: process.platform,
            backend: null,
            available: false,
            reason: 'Desktop control is implemented for Windows, macOS, and Linux (X11).',
          },
          start,
        )
      }
      try {
        const maxImageEdge = computerMaxImageEdge()
        if (backend) {
          return successOutput({ ...(await backend.status({ signal: context?.signal })), maxImageEdge }, start)
        }
        const ready = { available: true }
        return successOutput(
          {
            platform: 'win32',
            backend: 'windows-powershell',
            available: true,
            capabilities: { screenshot: ready, input: ready, windows: ready, elements: ready, clipboard: ready },
            maxImageEdge,
          },
          start,
        )
      } catch (error) {
        return errorOutput(error, start)
      }
    },
  }
}

export { isComputerUsePlatform }

let computerToolActivityListener: ((sessionId: string, toolName: string) => void) | null = null

export function onComputerToolActivity(listener: ((sessionId: string, toolName: string) => void) | null): void {
  computerToolActivityListener = listener
}

let computerInputGate: (() => string | null) | null = null

export function setComputerInputGate(gate: (() => string | null) | null): void {
  computerInputGate = gate
}

const COMPUTER_INPUT_TOOL_NAMES = new Set([
  'computer.launch_app',
  'computer.open_url',
  'computer.focus_window',
  'computer.move_mouse',
  'computer.click',
  'computer.drag',
  'computer.type_text',
  'computer.hotkey',
  'computer.scroll',
])

function reportingActivity(tool: ToolDefinitionRuntime): ToolDefinitionRuntime {
  const execute = tool.execute.bind(tool)
  return {
    ...tool,
    async execute(input, context) {
      const held = COMPUTER_INPUT_TOOL_NAMES.has(tool.name)
        ? runInComputerScope(context?.sessionId, () => computerInputGate?.() ?? null)
        : null
      if (held) {
        return {
          output: `${held} No input was sent. Do not retry right away: use computer.wait, then computer.observe to see what changed, and continue only after control is handed back.`,
          status: 'error',
          code: 'USER_CONTROL_ACTIVE_TRANSIENT',
          durationMs: 0,
        }
      }
      const result = await runInComputerScope(context?.sessionId, () => execute(input, context))
      if (result.status === 'success' && context?.sessionId) {
        try {
          computerToolActivityListener?.(context.sessionId, tool.name)
        } catch {
        }
      }
      return result
    },
  }
}

export function createComputerUseTools(): ToolDefinitionRuntime[] {
  return [
    createComputerListWindowsTool(),
    createComputerLaunchAppTool(),
    createComputerOpenUrlTool(),
    createComputerFocusWindowTool(),
    createComputerObserveTool(),
    createComputerMoveMouseTool(),
    createComputerClickTool(),
    createComputerDragTool(),
    createComputerTypeTextTool(),
    createComputerHotkeyTool(),
    createComputerScrollTool(),
    createComputerWaitTool(),
    createComputerListElementsTool(),
    createComputerStatusTool(),
  ].map(reportingActivity)
}
