import { execSync } from 'node:child_process'
import { mkdir, readFile, writeFile, unlink } from 'node:fs/promises'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import chalk from 'chalk'
import { resolveDaemonInvocation, waitForDaemonReady } from '@sepilotd/api-client/node'
import { detectCliLocale } from '../utils/locale.js'
import { resolveStandaloneDaemonInvocation } from '../client/standalone-daemon.js'
import { resolveDaemonReadyTimeoutMs } from '../client/daemon-readiness.js'
import {
  LOCAL_DAEMON_START_ERROR,
  resolveDaemonDataDir,
  resolveLocalDaemonListenTarget,
} from '../client/token.js'
import { stopDaemon } from './daemon.js'

const DAEMON_SERVICE_COPY = {
  en: {
    daemonBinNotFound: 'Cannot find a sepilotd daemon binary. Build or install @sepilotd/daemon, or set SEPILOTD_BIN.',
    systemctlFailed: (args: string) => `systemctl --user ${args} failed`,
    installLinuxOnly: 'install-service is implemented for Linux/systemd only. On Windows, enable "Start at login" from the desktop tray menu.',
    wrotePrefix: (path: string) => `Wrote ${path}`,
    skipEnableHint: (unit: string) => `Skipping enable. Run \`systemctl --user daemon-reload && systemctl --user enable --now ${unit}\` when ready.`,
    willStartOnLogin: (unit: string) => `sepilotd will now start on login (systemctl --user status ${unit} to inspect).`,
    finishManuallyHint: (unit: string) => 'You can finish manually:\n' + `  systemctl --user daemon-reload\n` + `  systemctl --user enable --now ${unit}`,
    uninstallLinuxOnly: 'uninstall-service is implemented for Linux/systemd only. On Windows, untick "Start at login" from the desktop tray menu.',
    removedPrefix: (path: string) => `Removed ${path}`,
    nothingToRemove: 'No systemd unit was installed; nothing to remove.',
    statusLinuxOnly: 'service status is implemented for Linux/systemd only.',
    unitFilePrefix: (path: string) => `Unit file: ${path}`,
    noUnitInstalled: 'No systemd unit installed. Run `sepilot daemon install-service`.',
    backedUpPrefix: (path: string) => `Backed up the previous unit to ${path}`,
    unchanged: (path: string) => `${path} is already up to date`,
    handingOver: 'Stopping the daemon started outside systemd so the service can own this profile...',
    restarting: (unit: string) => `Restarting ${unit} to apply the updated unit...`,
    alreadyRunning: (unit: string) => `${unit} is already running with this unit.`,
    serviceReady: (url: string) => `sepilotd service is healthy at ${url}.`,
    serviceNotReady: (unit: string) => `sepilotd service did not become healthy. Inspect: journalctl --user -u ${unit} -n 50`,
    handoverFailed: 'The daemon started outside systemd is still running; stop it (`sepilot stop`) and retry.',
  },
  ko: {
    daemonBinNotFound: 'sepilotd daemon 바이너리를 찾을 수 없습니다. @sepilotd/daemon을 빌드하거나 설치하거나 SEPILOTD_BIN을 설정하세요.',
    systemctlFailed: (args: string) => `systemctl --user ${args} 실패`,
    installLinuxOnly: 'install-service는 Linux/systemd 전용입니다. Windows에서는 데스크톱 트레이 메뉴에서 "로그인 시 시작"을 활성화하세요.',
    wrotePrefix: (path: string) => `${path} 작성됨`,
    skipEnableHint: (unit: string) => `활성화 건너뜀. 준비되면 \`systemctl --user daemon-reload && systemctl --user enable --now ${unit}\`을 실행하세요.`,
    willStartOnLogin: (unit: string) => `이제 sepilotd가 로그인 시 시작됩니다 (확인: systemctl --user status ${unit}).`,
    finishManuallyHint: (unit: string) => '수동으로 마무리할 수 있습니다:\n' + `  systemctl --user daemon-reload\n` + `  systemctl --user enable --now ${unit}`,
    uninstallLinuxOnly: 'uninstall-service는 Linux/systemd 전용입니다. Windows에서는 데스크톱 트레이 메뉴에서 "로그인 시 시작"을 해제하세요.',
    removedPrefix: (path: string) => `${path} 제거됨`,
    nothingToRemove: '설치된 systemd 유닛이 없습니다. 제거할 것이 없습니다.',
    statusLinuxOnly: 'service status는 Linux/systemd 전용입니다.',
    unitFilePrefix: (path: string) => `유닛 파일: ${path}`,
    noUnitInstalled: '설치된 systemd 유닛이 없습니다. `sepilot daemon install-service`를 실행하세요.',
    backedUpPrefix: (path: string) => `기존 유닛을 ${path}에 백업함`,
    unchanged: (path: string) => `${path}는 이미 최신입니다`,
    handingOver: 'systemd 밖에서 실행 중인 daemon을 중지하고 이 프로필을 서비스로 넘깁니다...',
    restarting: (unit: string) => `변경된 유닛을 적용하려고 ${unit}을 재시작합니다...`,
    alreadyRunning: (unit: string) => `${unit}이 이미 이 유닛으로 실행 중입니다.`,
    serviceReady: (url: string) => `sepilotd 서비스가 정상 응답합니다 (${url}).`,
    serviceNotReady: (unit: string) => `sepilotd 서비스가 정상 상태가 되지 않았습니다. 확인: journalctl --user -u ${unit} -n 50`,
    handoverFailed: 'systemd 밖에서 실행 중인 daemon이 아직 실행 중입니다. `sepilot stop`으로 중지한 뒤 다시 시도하세요.',
  },
} as const

function daemonServiceCopy() {
  return DAEMON_SERVICE_COPY[detectCliLocale()] ?? DAEMON_SERVICE_COPY.en
}

function quoteSystemdEnvironment(name: string, value: string): string {
  const escaped = value.replace(/\\/g, '\\\\').replace(/"/g, '\\"')
  return `Environment="${name}=${escaped}"`
}

const SYSTEMD_USER_DIR = join(homedir(), '.config', 'systemd', 'user')
const SYSTEMD_UNIT_NAME = 'sepilotd.service'
const SYSTEMD_UNIT_PATH = join(SYSTEMD_USER_DIR, SYSTEMD_UNIT_NAME)

export interface DaemonServiceOptions {
  noEnable?: boolean
}

function resolveServiceEnvironment(): Record<string, string> {
  const listenTarget = resolveLocalDaemonListenTarget()
  if (!listenTarget) throw new Error(LOCAL_DAEMON_START_ERROR)
  return {
    SEPILOTD_DATA_DIR: resolveDaemonDataDir(),
    SEPILOTD_HOST: listenTarget.host,
    SEPILOTD_PORT: String(listenTarget.port),
  }
}

function buildUnitFile(
  execLine: string,
  environment: Record<string, string>,
  hostToolchainPath = process.env.PATH ?? '',
): string {
  const toolchainEnvironment = hostToolchainPath
    ? `${quoteSystemdEnvironment('SEPILOTD_HOST_TOOLCHAIN_PATH', hostToolchainPath)}\n`
    : ''
  const serviceEnvironment = Object.entries(environment)
    .map(([name, value]) => `${quoteSystemdEnvironment(name, value)}\n`)
    .join('')
  return `[Unit]
Description=sepilotd — local AI agent daemon
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=${execLine}
${serviceEnvironment}${toolchainEnvironment}Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
`
}

function quoteShellArg(value: string): string {
  if (/^[A-Za-z0-9._\-/=:@+]+$/.test(value)) return value
  return `'${value.replace(/'/g, `'\\''`)}'`
}

function resolveExecLine(): string {
  const standalone = resolveStandaloneDaemonInvocation()
  if (standalone) {
    return [standalone.command, ...standalone.args].map(quoteShellArg).join(' ')
  }
  const inv = resolveDaemonInvocation({
    moduleSearchRoots: [import.meta.dirname],
    execPath: process.execPath,
  })
  if (!inv) {
    throw new Error(daemonServiceCopy().daemonBinNotFound)
  }
  const parts = [inv.command, ...inv.args].map(quoteShellArg)
  return parts.join(' ')
}

function querySystemctl(args: string[]): string | null {
  try {
    return execSync(['systemctl', '--user', ...args].join(' '), {
      encoding: 'utf-8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim()
  } catch {
    return null
  }
}

const RUNNING_UNIT_STATES = new Set(['active', 'activating', 'reloading'])

function isServiceRunning(): boolean {
  return RUNNING_UNIT_STATES.has(querySystemctl(['is-active', SYSTEMD_UNIT_NAME]) ?? '')
}

async function readUnitFile(): Promise<string | null> {
  try {
    return await readFile(SYSTEMD_UNIT_PATH, 'utf-8')
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') return null
    throw err
  }
}

async function writeUnitFile(unit: string): Promise<boolean> {
  const copy = daemonServiceCopy()
  const previous = await readUnitFile()
  if (previous === unit) {
    console.log(chalk.gray(copy.unchanged(SYSTEMD_UNIT_PATH)))
    return false
  }
  await mkdir(dirname(SYSTEMD_UNIT_PATH), { recursive: true })
  if (previous !== null) {
    const backupPath = `${SYSTEMD_UNIT_PATH}.bak-${new Date().toISOString().replace(/[:.]/g, '-')}`
    await writeFile(backupPath, previous, 'utf-8')
    console.log(chalk.gray(copy.backedUpPrefix(backupPath)))
  }
  await writeFile(SYSTEMD_UNIT_PATH, unit, 'utf-8')
  console.log(chalk.green(copy.wrotePrefix(SYSTEMD_UNIT_PATH)))
  return true
}

async function activateService(unitChanged: boolean): Promise<void> {
  const copy = daemonServiceCopy()
  runSystemctl(['daemon-reload'])
  if (isServiceRunning()) {
    runSystemctl(['enable', SYSTEMD_UNIT_NAME])
    if (unitChanged) {
      console.log(chalk.gray(copy.restarting(SYSTEMD_UNIT_NAME)))
      runSystemctl(['restart', SYSTEMD_UNIT_NAME])
    } else {
      console.log(chalk.gray(copy.alreadyRunning(SYSTEMD_UNIT_NAME)))
    }
    return
  }
  console.log(chalk.gray(copy.handingOver))
  if (!(await stopDaemon({}))) throw new Error(copy.handoverFailed)
  runSystemctl(['enable', '--now', SYSTEMD_UNIT_NAME])
}

async function waitForServiceHealthy(): Promise<void> {
  const copy = daemonServiceCopy()
  const listenTarget = resolveLocalDaemonListenTarget()
  if (!listenTarget) throw new Error(LOCAL_DAEMON_START_ERROR)
  const ready = await waitForDaemonReady(`${listenTarget.baseUrl}/api/v1/health`, {
    timeoutMs: resolveDaemonReadyTimeoutMs(),
    isProcessAlive: isServiceRunning,
  })
  if (!ready) throw new Error(copy.serviceNotReady(SYSTEMD_UNIT_NAME))
  console.log(chalk.green(copy.serviceReady(listenTarget.baseUrl)))
}

function runSystemctl(args: string[]): void {
  try {
    execSync(['systemctl', '--user', ...args].join(' '), { stdio: 'inherit' })
  } catch {
    throw new Error(daemonServiceCopy().systemctlFailed(args.join(' ')))
  }
}

export async function installServiceCommand(
  options: DaemonServiceOptions = {},
): Promise<void> {
  const copy = daemonServiceCopy()
  if (process.platform !== 'linux') {
    console.error(chalk.yellow(copy.installLinuxOnly))
    process.exit(2)
  }

  const execLine = resolveExecLine()
  const unit = buildUnitFile(execLine, resolveServiceEnvironment())
  const unitChanged = await writeUnitFile(unit)

  if (options.noEnable) {
    console.log(chalk.gray(copy.skipEnableHint(SYSTEMD_UNIT_NAME)))
    return
  }

  try {
    await activateService(unitChanged)
    await waitForServiceHealthy()
    console.log(chalk.green(copy.willStartOnLogin(SYSTEMD_UNIT_NAME)))
  } catch (err) {
    console.error(chalk.red(err instanceof Error ? err.message : String(err)))
    console.error(chalk.gray(copy.finishManuallyHint(SYSTEMD_UNIT_NAME)))
    process.exit(1)
  }
}

export async function uninstallServiceCommand(): Promise<void> {
  const copy = daemonServiceCopy()
  if (process.platform !== 'linux') {
    console.error(chalk.yellow(copy.uninstallLinuxOnly))
    process.exit(2)
  }

  try {
    runSystemctl(['disable', '--now', SYSTEMD_UNIT_NAME])
  } catch {
  }

  try {
    await unlink(SYSTEMD_UNIT_PATH)
    console.log(chalk.green(copy.removedPrefix(SYSTEMD_UNIT_PATH)))
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err
    console.log(chalk.gray(copy.nothingToRemove))
  }

  try {
    runSystemctl(['daemon-reload'])
  } catch {
  }
}

export async function showServiceStatus(): Promise<void> {
  const copy = daemonServiceCopy()
  if (process.platform !== 'linux') {
    console.error(chalk.yellow(copy.statusLinuxOnly))
    process.exit(2)
  }

  try {
    const unit = await readFile(SYSTEMD_UNIT_PATH, 'utf-8')
    console.log(chalk.gray(copy.unitFilePrefix(SYSTEMD_UNIT_PATH)))
    console.log(unit)
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
      console.log(chalk.gray(copy.noUnitInstalled))
      return
    }
    throw err
  }
  try {
    runSystemctl(['status', SYSTEMD_UNIT_NAME, '--no-pager'])
  } catch {
  }
}
