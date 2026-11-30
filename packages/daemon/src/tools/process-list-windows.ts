const UTF8_OUTPUT = '[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false);'

export const WINDOWS_PROCESS_TABLE_SCRIPT = `${UTF8_OUTPUT} $rows = @(Get-CimInstance Win32_Process | ForEach-Object { [pscustomobject]@{ pid = [int]$_.ProcessId; ppid = [int]$_.ParentProcessId; name = $_.Name; command = $_.CommandLine; startedAt = $(if ($_.CreationDate) { $_.CreationDate.ToUniversalTime().ToString('o') } else { $null }) } }); ConvertTo-Json -InputObject $rows -Compress`

export function windowsListenerScript(port: number): string {
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('port must be an integer from 1 to 65535')
  return `${UTF8_OUTPUT} $rows = @(Get-NetTCPConnection -State Listen -LocalPort ${port} -ErrorAction SilentlyContinue | ForEach-Object { $owner = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue; [pscustomobject]@{ address = $_.LocalAddress; port = [int]$_.LocalPort; pid = [int]$_.OwningProcess; name = $(if ($owner) { $owner.ProcessName } else { $null }) } }); ConvertTo-Json -InputObject $rows -Compress`
}

export interface ProcessTableRow {
  pid: number
  ppid: number
  state: string
  elapsed: string
  command: string
}

export interface TcpListenerRow {
  address: string
  port: number
  owners: Array<{ name: string; pid: number }>
}

function parseRows(stdout: string, what: string): Array<Record<string, unknown>> {
  const text = stdout.trim()
  if (!text) return []
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new Error(`Unrecognized ${what} output; nothing was inferred.`)
  }
  const rows = Array.isArray(parsed) ? parsed : [parsed]
  if (rows.some((row) => typeof row !== 'object' || row === null)) {
    throw new Error(`Unrecognized ${what} output; nothing was inferred.`)
  }
  return rows as Array<Record<string, unknown>>
}

export function formatElapsed(milliseconds: number): string {
  const total = Math.max(0, Math.floor(milliseconds / 1000))
  const days = Math.floor(total / 86_400)
  const hours = Math.floor((total % 86_400) / 3600)
  const pad = (value: number) => String(value).padStart(2, '0')
  const clock = `${pad(Math.floor((total % 3600) / 60))}:${pad(total % 60)}`
  if (days > 0) return `${days}-${pad(hours)}:${clock}`
  return hours > 0 ? `${pad(hours)}:${clock}` : clock
}

export function parseWindowsProcessTable(stdout: string, now: number = Date.now()): ProcessTableRow[] {
  return parseRows(stdout, 'process table').flatMap((row) => {
    if (typeof row.pid !== 'number' || typeof row.ppid !== 'number') return []
    const command = typeof row.command === 'string' && row.command.trim()
      ? row.command
      : typeof row.name === 'string' ? row.name : ''
    if (!command) return []
    const started = typeof row.startedAt === 'string' ? Date.parse(row.startedAt) : Number.NaN
    return [{
      pid: row.pid,
      ppid: row.ppid,
      state: 'running',
      elapsed: Number.isFinite(started) ? formatElapsed(now - started) : 'unknown',
      command,
    }]
  })
}

export function parseWindowsListeners(stdout: string, port: number): TcpListenerRow[] {
  const byAddress = new Map<string, TcpListenerRow>()
  for (const row of parseRows(stdout, 'TCP listener')) {
    if (typeof row.address !== 'string' || row.port !== port || typeof row.pid !== 'number') {
      throw new Error('Unrecognized TCP listener output; no port status was inferred.')
    }
    const listener = byAddress.get(row.address) ?? { address: row.address, port, owners: [] }
    listener.owners.push({ name: typeof row.name === 'string' ? row.name : 'unknown', pid: row.pid })
    byAddress.set(row.address, listener)
  }
  return [...byAddress.values()]
}
