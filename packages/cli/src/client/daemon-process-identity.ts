import { execFile } from 'node:child_process'
import { readFile } from 'node:fs/promises'

export function isSepilotdDaemonArgv(argv: readonly string[]): boolean {
  if (argv.length === 0) return false
  if (argv.includes('__daemon')) return true
  const executable = (argv[0] ?? '').split(/[\\/]/).pop()?.replace(/\.exe$/i, '') ?? ''
  if (executable === 'sepilotd') return true
  return argv.slice(1).some((arg) => /(^|[\\/])daemon[\\/]dist[\\/]index\.js$/.test(arg))
}

function readArgvWithPs(pid: number): Promise<string[] | null> {
  return new Promise((resolve) => {
    execFile('ps', ['-p', String(pid), '-o', 'command='], { timeout: 3000 }, (error, stdout) => {
      const line = error ? '' : stdout.trim()
      resolve(line ? line.split(/\s+/) : null)
    })
  })
}

export function splitWindowsCommandLine(line: string): string[] {
  const args: string[] = []
  let current = ''
  let quoted = false
  let started = false
  for (const char of line) {
    if (char === '"') {
      quoted = !quoted
      started = true
    } else if (!quoted && /\s/.test(char)) {
      if (started) args.push(current)
      current = ''
      started = false
    } else {
      current += char
      started = true
    }
  }
  if (started) args.push(current)
  return args
}

function readArgvWithPowerShell(pid: number): Promise<string[] | null> {
  return new Promise((resolve) => {
    execFile(
      'powershell.exe',
      ['-NoProfile', '-NonInteractive', '-Command', `(Get-CimInstance Win32_Process -Filter "ProcessId=${pid}").CommandLine`],
      { timeout: 5000, windowsHide: true },
      (error, stdout) => {
        const line = error ? '' : stdout.trim()
        resolve(line ? splitWindowsCommandLine(line) : null)
      },
    )
  })
}

export async function readProcessArgv(pid: number): Promise<string[] | null> {
  if (!Number.isSafeInteger(pid) || pid <= 0) return null
  if (process.platform === 'win32') return readArgvWithPowerShell(pid)
  if (process.platform === 'linux') {
    try {
      const raw = await readFile(`/proc/${pid}/cmdline`, 'utf-8')
      const argv = raw.split('\0').filter(Boolean)
      return argv.length > 0 ? argv : null
    } catch {
      return null
    }
  }
  return readArgvWithPs(pid)
}

export type DaemonPidIdentity = 'daemon' | 'other-process' | 'unknown'

export async function identifyDaemonPid(
  pid: number,
  readArgv: (pid: number) => Promise<string[] | null> = readProcessArgv,
): Promise<DaemonPidIdentity> {
  const argv = await readArgv(pid)
  if (!argv) return 'unknown'
  return isSepilotdDaemonArgv(argv) ? 'daemon' : 'other-process'
}
