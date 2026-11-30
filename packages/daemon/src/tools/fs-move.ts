import { createHash } from 'node:crypto'
import { constants, lstatSync, readdirSync, realpathSync, renameSync, type BigIntStats } from 'node:fs'
import { mkdir, open, stat } from 'node:fs/promises'
import { basename, dirname, relative, resolve } from 'node:path'
import { workspaceStaleError } from '../agent/workspace-mutation/tracker.js'
import { throwIfAborted } from '../abort.js'
import { buildFileToolPosture, type FileToolPostureOptions } from './file-tool-posture.js'
import { resolveToolPath } from './path-utils.js'
import type { ToolDefinitionRuntime, ToolResult } from './registry.js'

function moveEntry(path: string): BigIntStats | undefined {
  return lstatSync(path, { bigint: true, throwIfNoEntry: false })
}

function entryVersion(entry: BigIntStats | undefined): string | undefined {
  if (!entry) return
  const identity = [entry.dev, entry.ino, entry.birthtimeNs, entry.mode]
  return (entry.isDirectory() ? identity : [...identity, entry.size, entry.mtimeNs, entry.ctimeNs]).join(':')
}

async function readMoveBytes(path: string, expected: BigIntStats): Promise<Buffer> {
  const handle = await open(path, constants.O_RDONLY | (constants.O_NONBLOCK ?? 0)).catch(error => {
    if (error.code === 'ENOENT') throw workspaceStaleError(path)
    throw error
  })
  try {
    if (entryVersion(await handle.stat({ bigint: true })) !== entryVersion(expected)) throw workspaceStaleError(path)
    return await handle.readFile()
  } finally { await handle.close() }
}

function parentAnchor(path: string) {
  let anchor = dirname(path)
  while (!moveEntry(anchor)) {
    const parent = dirname(anchor)
    if (parent === anchor) throw workspaceStaleError(path)
    anchor = parent
  }
  const canonical = realpathSync(anchor)
  return { anchor, canonical, version: entryVersion(moveEntry(canonical)) }
}

function checkedParent(path: string, expected: ReturnType<typeof parentAnchor>): string {
  try {
    const canonical = realpathSync(expected.anchor)
    if (canonical === expected.canonical && entryVersion(moveEntry(canonical)) === expected.version) {
      const parent = realpathSync(dirname(path))
      if (parent === resolve(canonical, relative(expected.anchor, dirname(path)))) return parent
    }
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code
    if (code !== 'ENOENT' && code !== 'ENOTDIR') throw error
  }
  throw workspaceStaleError(path)
}

function destinationExists(path: string, trackedDirectory: boolean) {
  const recovery = trackedDirectory ? 'Choose an unused destination for a rewindable directory move.'
    : 'Pass overwrite:true to replace it, or move to a different path.'
  return Object.assign(new Error(`Destination already exists: ${path}. ${recovery}`), { code: 'EEXIST' })
}

export function createFsMoveTool(postureOptions?: FileToolPostureOptions): ToolDefinitionRuntime {
  return {
    name: 'fs.move',
    description:
      'Move or rename a file or directory from `from` to `to`, creating the destination parent directories as needed. Use this to reorganise files instead of rewriting their content at a new path and deleting the original. Refuses to overwrite an existing destination unless `overwrite` is true. Supports absolute paths, ~/ paths, and relative paths resolved against the active session cwd. Will fail on policy-protected paths (~/.ssh/, /etc/, secrets, *.pem/*.key).',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: {
        from: { type: 'string', description: 'Existing file or directory path' },
        to: { type: 'string', description: 'Destination path' },
        overwrite: {
          type: 'boolean',
          description: 'Replace the destination if it already exists (default false)',
        },
      },
      required: ['from', 'to'],
    },
    async execute(input: Record<string, unknown>, context): Promise<ToolResult> {
      const from = typeof input.from === 'string' ? resolveToolPath(input.from, context?.cwd) : ''
      const to = typeof input.to === 'string' ? resolveToolPath(input.to, context?.cwd) : ''
      const overwrite = input.overwrite === true
      const start = Date.now()

      if (!from || !to) {
        return {
          output: 'fs.move requires both `from` and `to` paths.',
          status: 'error',
          durationMs: Date.now() - start,
          code: 'INVALID_INPUT_PERMANENT',
        }
      }

      try {
        throwIfAborted(context?.signal, `Move of ${from} aborted`)
        const fromParent = parentAnchor(from)
        const toParent = parentAnchor(to)
        const source = moveEntry(from)
        if (!source) return { output: `Source does not exist: ${from}`, status: 'error', durationMs: Date.now() - start, code: 'ENOENT_PERMANENT' }
        const destination = moveEntry(to)
        const checkpoint = context?.editCheckpoint
        const directoryMove = source.isDirectory() ? checkpoint?.moveDirectory : undefined
        const requiresVacancy = !overwrite || !!directoryMove
        if (destination && requiresVacancy) throw destinationExists(to, !!directoryMove)
        const sameEntry = destination?.dev === source.dev && destination.ino === source.ino
        if (sameEntry) {
          const sourceName = basename(from)
          const targetName = basename(to)
          const caseRename = fromParent.canonical === toParent.canonical
            && sourceName !== targetName && sourceName.toLowerCase() === targetName.toLowerCase()
            && !readdirSync(toParent.canonical).includes(targetName)
          if (!caseRename) {
            return { output: 'Source and destination identify the same entry.', status: 'error', durationMs: Date.now() - start, code: 'INVALID_INPUT_PERMANENT' }
          }
        }
        if (source.isSymbolicLink()) await stat(from)

        const tracker = context?.workspaceMutation
        const checkedCheckpoint = !directoryMove && checkpoint?.recordObservedPreEdit && checkpoint.recordCommittedEdit
        const exactCheckpoint = !!checkedCheckpoint && !sameEntry && source.isFile() && (!destination || destination.isFile())
        const sourceBytes = source.isFile() && (tracker || exactCheckpoint) ? await readMoveBytes(from, source) : undefined
        const destinationBytes = tracker || exactCheckpoint
          ? destination?.isFile() ? await readMoveBytes(to, destination) : destination ? undefined : null
          : undefined
        const stale = (source.isFile() ? await tracker?.detectStale(from, sourceBytes) : undefined)
          ?? (destination ? await tracker?.detectStale(to, destinationBytes) : undefined)
        if (stale && process.env.SEPILOTD_WORKSPACE_STALE_SOFT !== '1') throw workspaceStaleError(stale.path)

        if (!directoryMove && !checkedCheckpoint) {
          await checkpoint?.recordPreEdit(from)
          await checkpoint?.recordPreEdit(to)
        }
        await mkdir(dirname(to), { recursive: true })
        const destinationParent = toParent.anchor === dirname(to) ? toParent : parentAnchor(to)
        const checkPlan = () => {
          throwIfAborted(context?.signal, `Move of ${from} aborted`)
          const sourceDirectory = checkedParent(from, fromParent)
          const targetDirectory = checkedParent(to, toParent)
          if (destinationParent !== toParent) checkedParent(to, destinationParent)
          const currentTarget = moveEntry(to)
          if (currentTarget && requiresVacancy) throw destinationExists(to, !!directoryMove)
          if (entryVersion(moveEntry(from)) !== entryVersion(source)) throw workspaceStaleError(from)
          if (entryVersion(currentTarget) !== entryVersion(destination)) throw workspaceStaleError(to)
          return { sourceDirectory, targetDirectory }
        }
        const parents = checkPlan()
        if (checkedCheckpoint) {
          checkpoint?.recordObservedPreEdit?.(from, sourceBytes ?? null)
          checkpoint?.recordObservedPreEdit?.(to, destinationBytes ?? null)
          checkPlan()
        }
        if (directoryMove) directoryMove.call(checkpoint, from, to)
        else renameSync(from, to)
        if (exactCheckpoint) {
          checkpoint?.recordCommittedEdit?.(from, null, parents.sourceDirectory)
          checkpoint?.recordCommittedEdit?.(to, sourceBytes!, parents.targetDirectory)
        }
        const committed = sourceBytes && {
          size: sourceBytes.length,
          mtimeMs: Number(source.mtimeNs / 1_000_000n) + Number(source.mtimeNs % 1_000_000n) / 1_000_000,
          contentHash: createHash('sha256').update(sourceBytes).digest('hex'),
        }
        const warning = stale ? `[workspace warning] ${stale.description}\n` : ''
        const executionPosture = buildFileToolPosture(postureOptions, context?.cwd)
        const result: ToolResult = {
          output: `${warning}Moved ${from} to ${to}`,
          status: 'success',
          durationMs: Date.now() - start,
          ...(executionPosture ? { executionPosture } : {}),
        }
        await context?.recordCommittedResult?.(result)
        if (!sameEntry) await tracker?.recordWrite(from, null)
        if (committed) await tracker?.recordWrite(to, committed)
        return result
      } catch (err: unknown) {
        const errCode = (err as { code?: string }).code
        const message = (err as { message?: string }).message ?? String(err)
        const code = errCode === 'WORKSPACE_STALE_PERMANENT' ? errCode
          : errCode === 'ENOENT' ? 'ENOENT_PERMANENT'
          : errCode === 'EACCES' || errCode === 'EPERM' ? 'EACCES_PERMANENT'
          : errCode === 'EEXIST' ? 'EEXIST_PERMANENT'
          : errCode === 'ENOSPC'
            ? 'ENOSPC_PERMANENT'
            : errCode === 'EXDEV'
              ? 'EXDEV_PERMANENT'
              : 'UNKNOWN_PERMANENT'
        return {
          output: errCode === 'EXDEV'
            ? `Cannot move across filesystems in one step: ${message}`
            : message,
          status: 'error',
          durationMs: Date.now() - start,
          code,
        }
      }
    },
  }
}
