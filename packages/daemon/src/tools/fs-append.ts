import { commitWorkspaceFileEdit, readWorkspaceFile } from '../agent/workspace-mutation/tracker.js'
import { throwIfAborted } from '../abort.js'
import { buildFileToolPosture, type FileToolPostureOptions } from './file-tool-posture.js'
import { resolveToolPath } from './path-utils.js'
import { contentEncodingSchema, decodeFileContent, normalizeFileContent } from './file-content.js'
import type { ToolDefinitionRuntime, ToolResult } from './registry.js'

export function createFsAppendTool(postureOptions?: FileToolPostureOptions): ToolDefinitionRuntime {
  return {
    name: 'fs.append',
    description:
      'Append `content` to `path`, creating parent directories as needed. Use this for growing large generated artifacts section-by-section instead of rewriting the whole file. Supports absolute paths, ~/ paths, and relative paths resolved against the active session cwd. Will fail on policy-protected paths (~/.ssh/, /etc/, secrets, *.pem/*.key).',
    resumeSafety: 'replay-risky',
    retryEffectIdentity(input, context) {
      const content = decodeFileContent(input)
      if (typeof input.path !== 'string' || !input.path || !content) return undefined
      return JSON.stringify([resolveToolPath(input.path, context.cwd), Buffer.from(content, 'utf8').toString('base64')])
    },
    normalizeInput: normalizeFileContent,
    scheduling: {
      mode: 'parallel-safe',
      resource: 'filesystem',
      key: (input) => (typeof input.path === 'string' ? input.path : null),
    },
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'File path to append to' },
        content: { type: 'string', minLength: 1, description: 'Content to append; whitespace is significant' },
        contentEncoding: contentEncodingSchema,
      },
      required: ['path', 'content'],
    },
    async execute(input: Record<string, unknown>, context): Promise<ToolResult> {
      const start = Date.now()
      const path = typeof input.path === 'string' ? resolveToolPath(input.path, context?.cwd) : ''
      const content = decodeFileContent(input)
      if (!path) {
        return {
          output: 'path is required',
          status: 'error',
          durationMs: Date.now() - start,
        }
      }
      if (!content) {
        return {
          output: 'Non-empty UTF-8 content is required (literal or canonical base64 with contentEncoding: base64)',
          status: 'error',
          durationMs: Date.now() - start,
        }
      }

      try {
        throwIfAborted(context?.signal, `Append to ${path} aborted`)
        const before = await readWorkspaceFile(path)
        const stale = await context?.workspaceMutation?.detectStale(path, before)
        const checkpoint = context?.editCheckpoint
        if (checkpoint && !checkpoint.recordObservedPreEdit) await checkpoint.recordPreEdit(path)
        const committed = await commitWorkspaceFileEdit(path, before, content, {
          signal: context?.signal,
          mode: 'append',
          onWrite: () => checkpoint?.recordObservedPreEdit?.(path, before),
          onCommitted: checkpoint?.recordCommittedEdit
            ? (after, parent) => checkpoint.recordCommittedEdit!(path, after, parent) : undefined,
        })
        const warning = stale ? `[workspace warning] ${stale.description}\n` : ''
        const executionPosture = buildFileToolPosture(postureOptions, context?.cwd)
        const result: ToolResult = {
          output: `${warning}Appended ${Buffer.byteLength(content, 'utf8')} bytes to ${path}`,
          status: 'success',
          durationMs: Date.now() - start,
          ...(executionPosture ? { executionPosture } : {}),
        }
        await context?.recordCommittedResult?.(result)
        await context?.workspaceMutation?.recordWrite(path, committed)
        return result
      } catch (err: unknown) {
        const errCode = (err as { code?: string }).code
        const message = (err as { message?: string }).message ?? String(err)
        const code = errCode === 'EACCES' || errCode === 'EPERM'
          ? 'EACCES_PERMANENT'
          : errCode === 'ENOSPC'
            ? 'ENOSPC_PERMANENT'
            : errCode === 'EISDIR' ? 'EISDIR_PERMANENT'
              : errCode === 'WORKSPACE_STALE_PERMANENT' ? errCode : 'UNKNOWN_PERMANENT'
        return {
          output: message,
          status: 'error',
          durationMs: Date.now() - start,
          code,
        }
      }
    },
  }
}
