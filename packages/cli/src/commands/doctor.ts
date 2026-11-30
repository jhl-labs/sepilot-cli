import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import type { SwarmAgentName } from '@sepilotd/api-client'
import { findExecutableInPath, resolveDaemonInvocation } from '@sepilotd/api-client/node'
import { resolveStandaloneDaemonInvocation } from '../client/standalone-daemon.js'
import { detectCliLocale } from '../utils/locale.js'
import { getOutputFormat, output, exitWithError } from '../output/formatter.js'
import { DaemonClient } from '../client/http.js'
import { loadCliVersion } from '../entrypoint.js'
import { describeVersionSkew } from '../utils/version-skew.js'

const SWARM_AGENT_NAMES: readonly SwarmAgentName[] = ['claude', 'codex', 'gemini', 'opencode']

const execAsync = promisify(execFile)

const DAEMON_CHECK_TIMEOUT_MS = 3_000

export interface DaemonConnectionCheck {
  url: string
  reachable: boolean
  status?: string
  version?: string
  cliVersion: string
  versionMatches?: boolean
  error?: string
}

export async function checkDaemonConnection(
  client: Pick<DaemonClient, 'baseUrl' | 'health'>,
  cliVersion: string,
): Promise<DaemonConnectionCheck> {
  try {
    const health = await client.health({ signal: AbortSignal.timeout(DAEMON_CHECK_TIMEOUT_MS) })
    return {
      url: client.baseUrl,
      reachable: true,
      status: health.status,
      version: health.version,
      cliVersion,
      versionMatches: health.version === cliVersion,
    }
  } catch (err) {
    return { url: client.baseUrl, reachable: false, cliVersion, error: err instanceof Error ? err.message : String(err) }
  }
}

const DOCTOR_COPY = {
  en: {
    daemonMissing: 'Cannot find sepilotd binary. Build or install @sepilotd/daemon first.',
    swarmHeader: 'Swarm Environment',
    tmuxInstalledSuffix: (path?: string) => `tmux installed${path ? ` (${path})` : ''}`,
    tmuxMissing: 'tmux not installed — swarm runs unavailable',
    agentAvailableSuffix: (name: string, path?: string) => `${name} agent available${path ? ` (${path})` : ''}`,
    agentMissingSuffix: (name: string) => `${name} agent not installed`,
    daemonHeader: 'Daemon connection',
    daemonReachable: (url: string, status?: string, version?: string) => `daemon reachable at ${url} (status ${status ?? 'unknown'}, version ${version ?? 'unknown'})`,
    daemonUnreachable: (url: string) => `daemon not reachable at ${url}; start it with: sepilot start`,
  },
  ko: {
    daemonMissing: 'sepilotd 바이너리를 찾을 수 없습니다. 먼저 @sepilotd/daemon을 빌드하거나 설치하세요.',
    swarmHeader: 'Swarm 환경',
    tmuxInstalledSuffix: (path?: string) => `tmux 설치됨${path ? ` (${path})` : ''}`,
    tmuxMissing: 'tmux가 설치되지 않음 — swarm 실행을 사용할 수 없습니다',
    agentAvailableSuffix: (name: string, path?: string) => `${name} 에이전트 사용 가능${path ? ` (${path})` : ''}`,
    agentMissingSuffix: (name: string) => `${name} 에이전트가 설치되지 않음`,
    daemonHeader: 'daemon 연결',
    daemonReachable: (url: string, status?: string, version?: string) => `daemon 응답함: ${url} (상태 ${status ?? '알 수 없음'}, 버전 ${version ?? '알 수 없음'})`,
    daemonUnreachable: (url: string) => `daemon에 닿지 않음: ${url}. 시작: sepilot start`,
  },
} as const

export async function doctorCommand(options: { url?: string } = {}) {
  const locale = detectCliLocale()
  const copy = DOCTOR_COPY[locale] ?? DOCTOR_COPY.en
  const daemonCheck = await checkDaemonConnection(new DaemonClient(options.url), loadCliVersion())
  if (!daemonCheck.reachable) process.exitCode = 1
  const daemon = resolveStandaloneDaemonInvocation()
    ?? resolveDaemonInvocation({ moduleSearchRoots: [import.meta.dirname] })
  if (!daemon) {
    exitWithError(copy.daemonMissing)
  }

  if (getOutputFormat() !== 'text') {
    await printDoctorJson(daemon, daemonCheck)
    return
  }

  printDaemonSection(daemonCheck, copy)

  try {
    const { stdout, stderr } = await execAsync(daemon.command, [...daemon.args, 'doctor'])
    if (stdout) process.stdout.write(stdout)
    if (stderr) process.stderr.write(stderr)
  } catch (err) {
    const execErr = err as { stdout?: Buffer | string; stderr?: Buffer | string }
    if (execErr.stdout) process.stdout.write(execErr.stdout)
    if (execErr.stderr) process.stderr.write(execErr.stderr)
  }

  await printSwarmSection()
}

async function printDoctorJson(daemon: { command: string; args: readonly string[] }, daemonCheck: DaemonConnectionCheck): Promise<void> {
  let security: unknown
  try {
    const { stdout } = await execAsync(daemon.command, [...daemon.args, 'doctor', '--json'])
    security = JSON.parse(stdout)
  } catch (err) {
    output({ ok: false, error: `sepilotd doctor did not return JSON: ${err instanceof Error ? err.message : String(err)}` })
    process.exitCode = 1
    return
  }
  output({ daemon: daemonCheck, security, swarm: await checkSwarmEnvironment() })
}

export interface SwarmCheckResult {
  tmux: { ok: boolean; path?: string }
  agents: Record<SwarmAgentName, { ok: boolean; path?: string }>
}

function defaultWhich(cmd: string): string | null {
  return findExecutableInPath(cmd)
}

export async function checkSwarmEnvironment(
  deps?: { which?: (cmd: string) => string | null },
): Promise<SwarmCheckResult> {
  const w = deps?.which ?? defaultWhich
  const tmuxPath = w('tmux')
  const result: SwarmCheckResult = {
    tmux: { ok: Boolean(tmuxPath), path: tmuxPath ?? undefined },
    agents: Object.fromEntries(
      SWARM_AGENT_NAMES.map((name) => [name, { ok: false }]),
    ) as SwarmCheckResult['agents'],
  }
  for (const a of SWARM_AGENT_NAMES) {
    const p = w(a)
    if (p) result.agents[a] = { ok: true, path: p }
  }
  return result
}

function printDaemonSection(check: DaemonConnectionCheck, copy: (typeof DOCTOR_COPY)[keyof typeof DOCTOR_COPY]): void {
  console.log(copy.daemonHeader)
  console.log('================================')
  if (!check.reachable) {
    console.log(`[FAIL] ${copy.daemonUnreachable(check.url)}`)
  } else {
    console.log(`[PASS] ${copy.daemonReachable(check.url, check.status, check.version)}`)
    const skew = describeVersionSkew(check.version, check.cliVersion, detectCliLocale())
    if (skew) console.log(`[WARN] ${skew}`)
  }
  console.log('')
}

async function printSwarmSection(): Promise<void> {
  const locale = detectCliLocale()
  const copy = DOCTOR_COPY[locale] ?? DOCTOR_COPY.en
  const swarmCheck = await checkSwarmEnvironment()
  console.log(`\n${copy.swarmHeader}`)
  console.log('================================')
  const tmuxIcon = swarmCheck.tmux.ok ? '[PASS]' : '[WARN]'
  const tmuxMsg = swarmCheck.tmux.ok
    ? copy.tmuxInstalledSuffix(swarmCheck.tmux.path)
    : copy.tmuxMissing
  console.log(`${tmuxIcon} ${tmuxMsg}`)

  for (const name of SWARM_AGENT_NAMES) {
    const info = swarmCheck.agents[name]
    const icon = info.ok ? '[PASS]' : '[WARN]'
    const msg = info.ok
      ? copy.agentAvailableSuffix(name, info.path)
      : copy.agentMissingSuffix(name)
    console.log(`${icon} ${msg}`)
  }
}
