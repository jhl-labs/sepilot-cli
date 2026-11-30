import { createHash } from 'node:crypto'
import { run, sleep, which } from './exec.js'
import { SANDBOX_PROXY_FORWARDER, SANDBOX_PROXY_PORT } from './egress-proxy.js'
import { ComputerBackendError } from './types.js'

export interface AppContainerOptions {
  image: string
  computerLabel: string
  display: string
  home: string
  runtimeDir: string
  env: Record<string, string>
  network: 'on' | 'off'
  proxySocket?: string
  uid: number
  gid: number
  candidates: string[]
  args: string[]
}

export const CONTAINER_HOME = '/home/agent'
const LABEL = 'sepilot.computer'
const NOT_INSTALLED = 127

export function parseContainerImage(env: NodeJS.ProcessEnv): string | null {
  const image = env.SEPILOTD_COMPUTER_CONTAINER_IMAGE?.trim()
  return image && /^[A-Za-z0-9][A-Za-z0-9._/:@-]*$/.test(image) ? image : null
}

export function containerLabelFor(runtimeDir: string): string {
  return createHash('sha256').update(runtimeDir).digest('hex').slice(0, 16)
}

const LAUNCHER = [
  'n=$1; shift; found=',
  'while [ "$n" -gt 0 ]; do c=$1; shift; n=$((n - 1)); if [ -z "$found" ] && command -v "$c" >/dev/null 2>&1; then found=$c; fi; done',
  `[ -n "$found" ] || exit ${NOT_INSTALLED}`,
  'if [ -n "$SEPILOT_PROXY_SOCKET" ]; then python3 -c "$SEPILOT_PROXY_FORWARDER" "$SEPILOT_PROXY_SOCKET" & sleep 0.3; fi',
  'exec "$found" "$@"',
].join('\n')

export function buildContainerRunArgv(options: AppContainerOptions): string[] {
  const displayNumber = options.display.replace(/^:/, '').split('.')[0]
  const xSocket = `/tmp/.X11-unix/X${displayNumber}`
  const proxied = options.network === 'off' && options.proxySocket !== undefined
  const argv = [
    'run', '--detach', '--rm',
    '--label', `${LABEL}=${options.computerLabel}`,
    '--user', `${options.uid}:${options.gid}`,
    '--cap-drop', 'ALL',
    '--security-opt', 'no-new-privileges',
    '--pids-limit', '512',
    '--network', options.network === 'on' ? 'bridge' : 'none',
    '--tmpfs', '/tmp:mode=1777',
    '--mount', `type=bind,source=${xSocket},target=${xSocket},readonly`,
    '--mount', `type=bind,source=${options.runtimeDir},target=${options.runtimeDir}`,
    '--mount', `type=bind,source=${options.home},target=${CONTAINER_HOME}`,
    '--workdir', CONTAINER_HOME,
    '--env', `HOME=${CONTAINER_HOME}`,
    '--env', `XDG_RUNTIME_DIR=${options.runtimeDir}`,
    '--env', 'SEPILOTD_SANDBOX=container',
  ]
  for (const [name, value] of Object.entries(options.env)) argv.push('--env', `${name}=${value}`)
  if (proxied) {
    const proxyUrl = `http://127.0.0.1:${SANDBOX_PROXY_PORT}`
    for (const name of ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY']) {
      argv.push('--env', `${name}=${proxyUrl}`)
    }
    argv.push('--env', `SEPILOT_PROXY_SOCKET=${options.proxySocket}`, '--env', `SEPILOT_PROXY_FORWARDER=${SANDBOX_PROXY_FORWARDER}`)
  }
  argv.push(
    '--entrypoint', 'sh',
    options.image,
    '-c', LAUNCHER, 'sepilot-launch', String(options.candidates.length), ...options.candidates, ...options.args,
  )
  return argv
}

export async function dockerAvailable(): Promise<boolean> {
  if (!(await which('docker'))) return false
  const info = await run('docker', ['info', '--format', '{{.ServerVersion}}'], { allowFailure: true, timeoutMs: 10_000 })
  return info.code === 0
}

export async function startContainerApp(options: AppContainerOptions): Promise<number | null> {
  const started = await run('docker', buildContainerRunArgv(options), { allowFailure: true, timeoutMs: 60_000 })
  if (started.code !== 0) {
    throw new ComputerBackendError(
      `The application container did not start: ${started.stderr.trim().slice(0, 300) || `docker exited ${started.code}`}`,
      'APP_START_FAILED_PERMANENT',
    )
  }
  const id = started.stdout.trim()
  for (let attempt = 0; attempt < 10; attempt++) {
    const state = await run('docker', ['inspect', '--format', '{{.State.Running}} {{.State.ExitCode}} {{.State.Pid}}', id], {
      allowFailure: true,
      timeoutMs: 10_000,
    })
    if (state.code !== 0) {
      throw new ComputerBackendError(
        `'${options.candidates.join("' or '")}' exited at once inside the container image ${options.image}; it is probably not installed there.`,
        'APP_NOT_FOUND_PERMANENT',
      )
    }
    const [running, exitCode, pid] = state.stdout.trim().split(' ')
    if (running === 'true' && attempt >= 3) return Number(pid) > 0 ? Number(pid) : null
    if (running !== 'true') {
      throw new ComputerBackendError(
        Number(exitCode) === NOT_INSTALLED
          ? `None of ${options.candidates.join(', ')} is installed in the container image ${options.image}.`
          : `The application exited at once inside the container (status ${exitCode}).`,
        Number(exitCode) === NOT_INSTALLED ? 'APP_NOT_FOUND_PERMANENT' : 'APP_START_FAILED_PERMANENT',
      )
    }
    await sleep(150)
  }
  return null
}

export async function removeComputerContainers(computerLabel: string): Promise<void> {
  const listed = await run('docker', ['ps', '--all', '--quiet', '--filter', `label=${LABEL}=${computerLabel}`], {
    allowFailure: true,
    timeoutMs: 15_000,
  })
  const ids = listed.stdout.split('\n').map((line) => line.trim()).filter(Boolean)
  if (ids.length > 0) await run('docker', ['rm', '--force', ...ids], { allowFailure: true, timeoutMs: 30_000 })
}
