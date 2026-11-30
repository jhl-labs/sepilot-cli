import { commitWorkspaceFileEdit, readWorkspaceFile, workspaceStaleError } from '../agent/workspace-mutation/tracker.js'
import { throwIfAborted } from '../abort.js'
import { buildUnifiedDiff } from './edit-diff.js'
import { buildFileToolPosture, type FileToolPostureOptions } from './file-tool-posture.js'
import { resolveSessionScratchPath, resolveToolPath } from './path-utils.js'
import { contentEncodingSchema, decodeFileContent, normalizeFileContent } from './file-content.js'
import type { ToolDefinitionRuntime, ToolResult } from './registry.js'

const EVIDENCE_TRUNCATION_MIN_BYTES = 1000
const EVIDENCE_TRUNCATION_RATIO = 0.75

function protectExistingFileFromAccidentalTruncation(
  path: string,
  currentContent: string,
  nextContent: string,
  overwrite: boolean,
): ToolResult | null {
  const protectedEvidence = path.replaceAll('\\', '/').includes('/_evidence/')
  if (
    currentContent.length >= EVIDENCE_TRUNCATION_MIN_BYTES
    && nextContent.length < currentContent.length * EVIDENCE_TRUNCATION_RATIO
    && (protectedEvidence || !overwrite)
  ) {
    return {
      output: [
        protectedEvidence
          ? `Refusing to overwrite evidence file with much shorter content: ${path}.`
          : `Refusing to overwrite an existing file with much shorter content without explicit overwrite confirmation: ${path}.`,
        `Current length is ${currentContent.length} chars; proposed length is ${nextContent.length} chars.`,
        protectedEvidence
          ? 'Read the current file and merge/update it instead of replacing the accumulated evidence ledger.'
          : 'Use fs.edit/apply_patch for a partial change. Pass overwrite:true only for a deliberate complete-file replacement after accounting for all existing content.',
      ].join('\n'),
      status: 'error',
      durationMs: 0,
      code: protectedEvidence
        ? 'EVIDENCE_TRUNCATION_PERMANENT'
        : 'ACCIDENTAL_TRUNCATION_PERMANENT',
    }
  }
  return null
}

export function createFsWriteTool(postureOptions?: FileToolPostureOptions): ToolDefinitionRuntime {
  return {
    name: 'fs.write',
    description:
      'Write `content` to `path`, creating parent directories as needed. fs.write OVERWRITES — use fs.edit (exact-match replace) or apply_patch for partial changes. If the file changed since the last observed version, re-read it and reconcile the changes before retrying. A large existing file cannot be replaced with much shorter content unless overwrite=true explicitly confirms a deliberate complete-file replacement. Evidence ledgers remain protected even with confirmation. Supports absolute paths, ~/ paths, and relative paths resolved against the active session cwd. Will fail on policy-protected paths (~/.ssh/, /etc/, secrets, *.pem/*.key).',
    resumeSafety: 'replay-risky',
    normalizeInput: input => normalizeFileContent({
      ...(!Object.hasOwn(input, 'temporary') ? { temporary: false } : {}),
      ...input,
    }),
    inputSchema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'File path to write' },
        content: { type: 'string', description: 'Content to write' },
        contentEncoding: contentEncodingSchema,
        overwrite: {
          type: 'boolean',
          description: 'Confirm a deliberate complete replacement when an existing file would be substantially shortened. Not needed for new files or ordinary same-size rewrites.',
        },
        createOnly: {
          type: 'boolean',
          description: 'Create a new file exclusively. Use true when existing files must not be overwritten; atomically fails if the path already exists, including a concurrent creation.',
        },
        temporary: {
          type: 'boolean',
          description: 'Choose the artifact lifetime explicitly: true for diagnostic/reproduction scripts and intermediate captures (redirected to a session scratch directory and cleaned after the run); false for durable user-requested deliverables or source files. Use the returned path when executing a temporary script.',
        },
      },
      required: ['path', 'content', 'temporary'],
    },
    async execute(input: Record<string, unknown>, context): Promise<ToolResult> {
      let path = ''
      try {
        path = typeof input.path === 'string'
          ? input.temporary === true
            ? resolveSessionScratchPath(
                input.path,
                context?.workspaceRoot ?? context?.cwd,
                context?.sessionId ?? '',
              ).path
            : resolveToolPath(input.path, context?.cwd)
          : ''
      } catch (err: unknown) {
        return {
          output: err instanceof Error ? err.message : String(err),
          status: 'error',
          durationMs: 0,
          code: 'INVALID_PATH_PERMANENT',
        }
      }
      const content = decodeFileContent(input)
      if (content === undefined) return { status: 'error', code: 'INVALID_CONTENT_PERMANENT', output: 'content must be literal UTF-8 text or canonical base64 of UTF-8 text', durationMs: 0 }
      const overwrite = input.overwrite === true
      const start = Date.now()
      try {
        throwIfAborted(context?.signal, `Write to ${path} aborted`)
        const createOnly = input.createOnly === true
        const before = createOnly ? null : await readWorkspaceFile(path)
        const stale = createOnly ? null : await context?.workspaceMutation?.detectStale(path, before)
        if (stale && process.env.SEPILOTD_WORKSPACE_STALE_SOFT !== '1') throw workspaceStaleError(path)
        const previousContent = before?.toString('utf-8') ?? ''
        const truncation = protectExistingFileFromAccidentalTruncation(
          path,
          previousContent,
          content,
          overwrite || input.temporary === true,
        )
        if (truncation) {
          return {
            ...truncation,
            durationMs: Date.now() - start,
          }
        }
        const checkpoint = context?.editCheckpoint
        if (checkpoint && !checkpoint.recordObservedPreEdit) await checkpoint.recordPreEdit(path)
        const committed = await commitWorkspaceFileEdit(path, before, content, {
          signal: context?.signal,
          mode: createOnly ? 'create-only' : undefined,
          onWrite: () => checkpoint?.recordObservedPreEdit?.(path, before),
          onCommitted: checkpoint?.recordCommittedEdit
            ? (after, parent) => checkpoint.recordCommittedEdit!(path, after, parent) : undefined,
        })
        const warning = stale ? `[workspace warning] ${stale.description}\n` : ''
        const editDiff = buildUnifiedDiff(path, previousContent, content)
        const executionPosture = buildFileToolPosture(postureOptions, context?.cwd)
        const result: ToolResult = {
          output: `${warning}Wrote ${Buffer.byteLength(content, 'utf-8')} bytes to ${path}`,
          status: 'success',
          durationMs: Date.now() - start,
          ...(editDiff ? { metadata: { editDiff, editPath: path } } : {}),
          ...(executionPosture ? { executionPosture } : {}),
        }
        await context?.recordCommittedResult?.(result)
        await context?.workspaceMutation?.recordWrite(path, committed)
        if (input.temporary === true && committed) {
          await context?.workspaceMutation?.recordScratch?.(path, committed)
        }
        return result
      } catch (err: unknown) {
        const errCode = (err as { code?: string }).code
        const message = (err as { message?: string }).message ?? String(err)
        const code = errCode === 'EEXIST' ? 'FILE_EXISTS_PERMANENT'
          : errCode === 'EACCES' || errCode === 'EPERM' ? 'EACCES_PERMANENT'
          : errCode === 'WORKSPACE_STALE_PERMANENT' ? errCode
          : errCode === 'ENOSPC' || errCode === 'EISDIR' ? `${errCode}_PERMANENT`
          : 'UNKNOWN_PERMANENT'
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
