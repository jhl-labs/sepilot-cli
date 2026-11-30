import type { ToolDefinitionRuntime, ToolResult } from './registry.js'
import { resolveTerminalExpectedExitCodes, terminalExpectedExitCodeInputError } from './terminal.js'

const BACKGROUND_FIELD = 'runInBackground'

function withoutBackgroundField(input: Record<string, unknown>): Record<string, unknown> {
  const { [BACKGROUND_FIELD]: _ignored, ...rest } = input
  return rest
}

export function withBackgroundExecution(
  terminal: ToolDefinitionRuntime,
  processStart: ToolDefinitionRuntime,
): ToolDefinitionRuntime {
  const schema = terminal.inputSchema as { properties?: Record<string, unknown> }
  return {
    ...terminal,
    description: `${terminal.description} Set runInBackground=true for a temporary long-running command (build or test run) that should keep running while you continue: it starts as a managed background process, returns its process id immediately, and this conversation is told when it exits. Read its output with process.read or process.follow.`,
    inputSchema: {
      ...terminal.inputSchema,
      properties: {
        ...(schema.properties ?? {}),
        [BACKGROUND_FIELD]: {
          type: 'boolean',
          description: 'Run as a managed background process and return immediately with its process id. You are notified when it exits. The accepted exit codes apply once the process exits. This is a temporary bounded process. Use process.start for a session-lifetime server or declared loopback ports. timeoutMs, timeoutOutcome and network capabilities apply only in foreground mode.',
        },
      },
    },
    ...(terminal.validateInput ? {
      validateInput: (input: Record<string, unknown>, context: Parameters<NonNullable<ToolDefinitionRuntime['validateInput']>>[1]) =>
        terminal.validateInput!(withoutBackgroundField(input), context),
    } : {}),
    async execute(input, context): Promise<ToolResult> {
      if (input[BACKGROUND_FIELD] !== true) {
        return terminal.execute(withoutBackgroundField(input), context)
      }
      const startedAt = Date.now()
      if (input.expectedClusterUid !== undefined) return {
        status: 'error', code: 'BACKGROUND_CLUSTER_GUARD_UNSUPPORTED_PERMANENT', durationMs: Date.now() - startedAt,
        output: 'Cluster identity verification requires foreground terminal.run. Use a bounded rollout status, wait, logs or events command; the background command was not started.',
      }
      if (input.network !== undefined && input.network !== 'none') {
        return {
          status: 'error',
          code: 'BACKGROUND_NETWORK_UNSUPPORTED_PERMANENT',
          output: 'Background terminal execution cannot use the requested network capability. Use foreground terminal.run to reach an existing endpoint. To launch an agent-local server, use process.start with explicit loopback ports and the intended lifetime. For a service the user needs to open on the host, use service.start with the requested bind address.',
          durationMs: Date.now() - startedAt,
        }
      }
      const expected = resolveTerminalExpectedExitCodes(input)
      const expectedExitError = terminalExpectedExitCodeInputError(input, expected)
      if (expectedExitError) return expectedExitError
      const processInput: Record<string, unknown> = {
        executable: input.executable,
        args: Array.isArray(input.args) ? input.args : [],
        notifyOnExit: true,
        ...(expected.explicit ? { expectedExitCodes: expected.codes } : {}),
      }
      if (typeof input.cwd === 'string' && input.cwd.trim()) processInput.cwd = input.cwd
      const result = await processStart.execute(processInput, context)
      if (result.status !== 'success') return result
      return {
        ...result,
        output: `${result.output}\n\nStarted in the background. Continue with other work; this conversation is notified when the process exits. Read output with process.read or process.follow, stop it with process.stop.`,
      }
    },
  }
}
