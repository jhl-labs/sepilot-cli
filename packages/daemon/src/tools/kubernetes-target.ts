import { basename, isAbsolute } from 'node:path'
import type { ToolResult } from './registry.js'

export interface KubernetesTargetGuard {
  expectedUid: string
  probeArgs: string[]
}

const OVERRIDE_FLAGS = new Set([
  '--server', '--cluster', '--user', '--token', '--username', '--password', '--as', '--as-group', '--as-uid',
  '--certificate-authority', '--client-certificate', '--client-key', '--tls-server-name', '--insecure-skip-tls-verify',
])

const invalid = (output: string): ToolResult => ({ status: 'error', code: 'KUBERNETES_TARGET_INVALID_PERMANENT', output, durationMs: 0 })

export function prepareKubernetesTargetGuard(input: Record<string, unknown>, executable: string, args: string[]): KubernetesTargetGuard | ToolResult | undefined {
  if (input.expectedClusterUid === undefined) return undefined
  if (typeof input.expectedClusterUid !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9-]{0,127}$/u.test(input.expectedClusterUid)) {
    return invalid('expectedClusterUid must be a trusted, nonempty namespace UID; do not infer it from the current target.')
  }
  if (basename(executable).replace(/\.exe$/iu, '') !== 'kubectl') return invalid('expectedClusterUid requires direct kubectl execution, not a shell or another program.')
  const values = new Map<string, string>()
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]!
    if (arg === '--') return invalid('Cluster-guarded execution does not accept a nested command after --.')
    const flag = arg.split('=', 1)[0]!
    if (OVERRIDE_FLAGS.has(flag)) return invalid('Cluster-guarded execution cannot override the selected context server, identity or TLS settings.')
    if (!['--kubeconfig', '--context'].includes(flag)) continue
    const value = arg.includes('=') ? arg.slice(arg.indexOf('=') + 1) : args[++index]
    if (!value?.trim() || value.startsWith('-') || values.has(flag)) return invalid('Provide exactly one nonempty --kubeconfig and --context; duplicate target flags are ambiguous.')
    values.set(flag, value)
  }
  const kubeconfig = values.get('--kubeconfig')
  const context = values.get('--context')
  if (!kubeconfig || !isAbsolute(kubeconfig) || !context) return invalid('Cluster-guarded execution requires an absolute --kubeconfig path and explicit --context. The default local context is never used.')
  return {
    expectedUid: input.expectedClusterUid,
    probeArgs: ['--kubeconfig', kubeconfig, '--context', context, '--request-timeout=10s', 'get', 'namespace', 'kube-system', '-o', 'jsonpath={.metadata.uid}'],
  }
}

export async function verifyKubernetesTarget(
  guard: KubernetesTargetGuard,
  run: (args: string[], timeoutMs: number) => Promise<{ stdout: string; exitCode?: number | null; code?: string; status?: string }>,
  timeoutMs: number,
): Promise<ToolResult | undefined> {
  const start = Date.now()
  const result = await run(guard.probeArgs, Math.min(10_000, timeoutMs))
  if (result.code || result.status === 'error' || result.exitCode !== 0) return {
    status: 'error', code: 'KUBERNETES_TARGET_UNVERIFIED', durationMs: Date.now() - start,
    output: 'Cluster identity could not be verified. The requested command was not executed. Check the selected kubeconfig/context, network access and permission to read the kube-system namespace.',
  }
  if (result.stdout.trim() !== guard.expectedUid) return {
    status: 'error', code: 'KUBERNETES_TARGET_MISMATCH_PERMANENT', durationMs: Date.now() - start,
    output: 'Cluster identity does not match expectedClusterUid. The requested command was not executed. Correct the selected target using the trusted inventory; do not replace the expected UID with the observed value.',
  }
  return undefined
}
