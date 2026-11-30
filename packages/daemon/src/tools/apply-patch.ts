import { lstat, open, realpath, stat } from 'node:fs/promises'
import { basename, dirname, resolve } from 'node:path'
import { throwIfAborted } from '../abort.js'
import { assertWorkspaceFileUnchanged, commitWorkspaceFileEdit, sameWorkspaceFileIdentity, workspaceStaleError, type WorkspaceFileFingerprint, type WorkspaceFileIdentity } from '../agent/workspace-mutation/tracker.js'
import { parseApplyPatch, type ParsedPatchFile, type PatchHunk } from './apply-patch-parser.js'
import { buildFileToolPosture, type FileToolPostureOptions } from './file-tool-posture.js'
import { resolveToolPath } from './path-utils.js'
import type { ToolDefinitionRuntime, ToolResult } from './registry.js'

type LineEnding = '\r\n' | '\n'

interface FileLine {
  text: string
  ending?: LineEnding
}

const UTF8_BOM = '\ufeff'
const utf8Decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })

interface PatchLocation {
  entry: string
  ancestorPath: string
  ancestor: WorkspaceFileIdentity
}

interface PreparedPatchFile {
  file: ParsedPatchFile
  location: PatchLocation
  before: Buffer | null
  after: string | null
  expectedFile?: { entry: WorkspaceFileIdentity; content: WorkspaceFileIdentity }
}

class PatchTargetError extends Error {
  constructor(message: string, readonly code: 'EEXIST_PERMANENT' | 'PATCH_TARGET_CONFLICT_PERMANENT') {
    super(message)
  }
}

class PatchContextError extends Error {
  constructor(path: string, hunk: number, detail: string) {
    super(`${detail} in ${path} (hunk ${hunk})`)
  }

  recovery(): string {
    return [
      this.message,
      '[patch recovery]',
      'Read only the narrow line range around the intended change. Rebuild that hunk with unique surrounding lines from the current file.',
      'If using an @@ locator, copy a unique exact preceding line. Do not retry the same patch or read the whole file unless the affected range is genuinely unknown.',
      '[/patch recovery]',
    ].join('\n')
  }
}

export function createApplyPatchTool(postureOptions?: FileToolPostureOptions): ToolDefinitionRuntime {
  return {
    name: 'apply_patch',
    description:
      'Apply a multi-file patch in OpenAI apply-patch format. Supports Add/Update/Delete File. '
      + 'Wrap the patch in *** Begin Patch / *** End Patch. Create a new file with *** Add File: path followed by +lines. Add File refuses existing paths. Use separate file sections only for independent targets. '
      + 'Updates use *** Update File: path and @@ hunks with space-prefixed context, -removed lines and +added lines. '
      + 'Each hunk must match a single location. Add unique surrounding context or use @@ followed by a space and an exact, unique preceding source line. '
      + 'With a locator, the hunk body must match once after that line. '
      + 'Context and locators that occur in the original file must also be unique there. '
      + 'Every @@ hunk must contain an addition or removal: keep unchanged locator lines in the same hunk as the edit, '
      + 'rather than separate context-only hunks. Use exact current file content; read the affected range before retrying a mismatch. '
      + 'Updates preserve UTF-8 BOMs and existing line endings. All file sections are checked before any writes. Hunks are matched by context; failures return a clear diagnostic. '
      + 'Filesystem commit failures may leave partial changes; inspect the reported applied paths before retrying.',
    resumeSafety: 'replay-risky',
    inputSchema: {
      type: 'object',
      properties: { patch: { type: 'string' } },
      required: ['patch'],
    },
    async execute(input, context): Promise<ToolResult> {
      const start = Date.now()
      let parsed
      try {
        parsed = parseApplyPatch(String(input.patch ?? ''))
      } catch (e) {
        return {
          output: 'parse error: ' + (e as Error).message,
          status: 'error',
          durationMs: Date.now() - start,
        }
      }
      if (parsed.files.length === 0) {
        return {
          output: 'parse error: patch did not contain any Add/Update/Delete File sections',
          status: 'error',
          durationMs: Date.now() - start,
        }
      }
      const files = parsed.files.map((file: ParsedPatchFile) => ({
        ...file,
        path: resolveToolPath(file.path, context?.cwd),
      }))
      const touched: string[] = []
      const staleNotices: string[] = []
      let attemptedPath: string | undefined
      let lastCommitted: WorkspaceFileFingerprint | null = null
      try {
        throwIfAborted(context?.signal, 'Patch aborted')
        const prepared = await prepareFiles(files, async (path, before) => {
          const stale = await context?.workspaceMutation?.detectStale(path, before)
          if (!stale) return
          if (process.env.SEPILOTD_WORKSPACE_STALE_SOFT !== '1') throw workspaceStaleError(path)
          staleNotices.push(stale.description)
        })
        const checkpoint = context?.editCheckpoint
        if (checkpoint && !checkpoint.recordObservedPreEdit) {
          for (const { file } of prepared) await checkpoint.recordPreEdit(file.path)
        }
        throwIfAborted(context?.signal, 'Patch aborted')
        if (prepared.length > 1) {
          for (const target of prepared) {
            await assertPatchLocationUnchanged(target)
            if (target.expectedFile) {
              await assertWorkspaceFileUnchanged(target.location.entry, target.before)
            } else await assertPatchTargetMissing(target.location.entry)
          }
        }
        for (const target of prepared) {
          const { file: f, location, before, after, expectedFile } = target
          await assertPatchLocationUnchanged(target)
          lastCommitted = await commitWorkspaceFileEdit(location.entry, before, after, {
            expectedFile,
            signal: context?.signal,
            onWrite: () => {
              attemptedPath = f.path
              checkpoint?.recordObservedPreEdit?.(f.path, before)
            },
            onCommitted: checkpoint?.recordCommittedEdit
              ? (bytes, parent) => checkpoint.recordCommittedEdit!(f.path, bytes, parent) : undefined,
          })
          touched.push(f.path)
          if (touched.length < prepared.length) {
            await context?.workspaceMutation?.recordWrite(f.path, lastCommitted)
            attemptedPath = undefined
          }
        }
        const warning = staleNotices.length > 0
          ? `[workspace warning]\n${staleNotices.map((n) => `- ${n}`).join('\n')}\n`
          : ''
        const executionPosture = buildFileToolPosture(postureOptions, context?.cwd)
        const result: ToolResult = {
          output: warning + 'Applied patch to ' + touched.length + ' file(s): ' + touched.join(', '),
          status: 'success',
          durationMs: Date.now() - start,
          ...(executionPosture ? { executionPosture } : {}),
        }
        await context?.recordCommittedResult?.(result)
        await context?.workspaceMutation?.recordWrite(touched.at(-1)!, lastCommitted)
        return result
      } catch (e) {
        const message = (e as Error).message
        const contextError = e instanceof PatchContextError
        const appliedPaths = [...new Set(touched)]
        const partial = appliedPaths.length > 0 || attemptedPath !== undefined
        const partialNotice = partial ? [
          '[partial patch]',
          `The patch failed during commit. Earlier changes were not rolled back. Applied paths: ${appliedPaths.slice(0, 20).join(', ') || '(none confirmed)'}.`,
          appliedPaths.length > 20 ? `${appliedPaths.length - 20} more applied paths are recorded in patchApplication metadata.` : '',
          attemptedPath ? `The attempted path ${attemptedPath} may also have changed; inspect its current bytes.` : '',
          'Read the affected files or inspect the diff before building a new patch. Do not replay already-applied edits.',
          '[/partial patch]',
        ].filter(Boolean).join('\n') : ''
        return {
          output: [contextError ? e.recovery() : message, partialNotice].filter(Boolean).join('\n'),
          status: 'error',
          durationMs: Date.now() - start,
          ...(contextError ? { code: 'PATCH_CONTEXT_MISMATCH_PERMANENT' } : {}),
          ...(e instanceof PatchTargetError ? { code: e.code } : {}),
          ...((e as NodeJS.ErrnoException).code === 'WORKSPACE_STALE_PERMANENT' ? { code: 'WORKSPACE_STALE_PERMANENT' } : {}),
          ...(partial ? { metadata: { patchApplication: { complete: false, appliedPaths, ...(attemptedPath ? { attemptedPath } : {}) } } } : {}),
        }
      }
    },
  }
}

function patchTargetConflict(first: string, second: string, reason: string): PatchTargetError {
  return new PatchTargetError(`Patch targets ${first} and ${second} conflict. ${reason}`, 'PATCH_TARGET_CONFLICT_PERMANENT')
}

function validateTargetPaths(targets: readonly { entry: string; name: string }[]): void {
  const paths = new Map<string, string>()
  for (const { entry, name } of targets) {
    const existing = paths.get(entry)
    if (existing) throw patchTargetConflict(existing, name, 'A duplicate file section names the same directory entry.')
    paths.set(entry, name)
  }
  for (const [path, name] of paths) {
    let child = path
    let parent = dirname(child)
    while (parent !== child) {
      const existing = paths.get(parent)
      if (existing) throw patchTargetConflict(existing, name, 'A file target cannot also be an ancestor of another target in the same patch.')
      child = parent
      parent = dirname(child)
    }
  }
}

function missing(error: unknown): boolean {
  return (error as NodeJS.ErrnoException).code === 'ENOENT'
}

async function patchLocation(path: string): Promise<PatchLocation> {
  const leaf = basename(path)
  if (!leaf || path.endsWith('/') || (process.platform === 'win32' && path.endsWith('\\'))) {
    throw new Error(`Patch target must name a file: ${path}`)
  }
  const suffix = [leaf]
  let ancestorPath = dirname(path)
  for (;;) {
    try {
      const canonical = await realpath(ancestorPath)
      const ancestor = await stat(canonical)
      if (!ancestor.isDirectory()) throw new Error(`ENOTDIR: patch target parent is not a directory: ${ancestorPath}`)
      return { entry: resolve(canonical, ...suffix), ancestorPath, ancestor }
    } catch (error) {
      if (!missing(error)) throw error
      const parent = dirname(ancestorPath)
      if (parent === ancestorPath || await lstat(ancestorPath).catch(failure => {
        if (!missing(failure)) throw failure
        return undefined
      })) throw error
      suffix.unshift(basename(ancestorPath))
      ancestorPath = parent
    }
  }
}

async function assertPatchLocationUnchanged({ file, location, expectedFile }: PreparedPatchFile): Promise<void> {
  try {
    const current = await patchLocation(file.path)
    if (current.entry === location.entry
      && sameWorkspaceFileIdentity(await stat(location.ancestorPath), location.ancestor)
      && (!expectedFile || (sameWorkspaceFileIdentity(await lstat(location.entry), expectedFile.entry)
        && sameWorkspaceFileIdentity(await stat(location.entry), expectedFile.content)))) return
  } catch (error) {
    if (!['ENOENT', 'ENOTDIR', 'ELOOP'].includes((error as NodeJS.ErrnoException).code ?? '')) throw error
  }
  throw workspaceStaleError(file.path)
}

async function assertPatchTargetMissing(path: string): Promise<void> {
  try { await lstat(path) }
  catch (error) {
    if (missing(error)) return
    throw error
  }
  throw new PatchTargetError(`Add File target already exists: ${path}. Inspect the path before retrying. Use Update File with current context to edit an existing file.`, 'EEXIST_PERMANENT')
}

async function prepareFiles(files: ParsedPatchFile[], checkBaseline: (path: string, before: Buffer) => Promise<void>): Promise<PreparedPatchFile[]> {
  validateTargetPaths(files.map(file => ({ entry: resolve(file.path), name: file.path })))
  const targets: { file: ParsedPatchFile; location: PatchLocation }[] = []
  for (const file of files) targets.push({ file, location: await patchLocation(file.path) })
  validateTargetPaths(targets.map(({ file, location }) => ({ entry: location.entry, name: file.path })))

  const prepared: PreparedPatchFile[] = []
  const contentTargets = new Map<string, { file: ParsedPatchFile; link: boolean }>()
  for (const { file, location } of targets) {
    if (file.op === 'add') {
      await assertPatchTargetMissing(location.entry)
      prepared.push({ file, location, before: null, after: (file.addLines ?? []).join('\n') + '\n' })
      continue
    }
    const entry = await lstat(location.entry)
    const observed = entry.isSymbolicLink() ? await stat(location.entry) : entry
    if (!observed.isFile()) throw new Error(`Patch target is not a regular file: ${file.path}`)
    const handle = await open(location.entry, 'r')
    try {
      const content = await handle.stat()
      if (!sameWorkspaceFileIdentity(content, observed)) throw workspaceStaleError(file.path)
      const key = JSON.stringify([content.dev, content.ino])
      const previous = contentTargets.get(key)
      if (previous && (previous.file.op !== 'delete' || previous.link || entry.isSymbolicLink())) {
        throw patchTargetConflict(previous.file.path, file.path, 'Both sections refer to the same file content.')
      }
      contentTargets.set(key, { file, link: entry.isSymbolicLink() })
      const before = await handle.readFile()
      await checkBaseline(file.path, before)
      prepared.push({ file, location, before, expectedFile: { entry, content },
        after: file.op === 'delete' ? null : prepareUpdatedContent(file, before) })
    } finally { await handle.close() }
  }
  return prepared
}

function prepareUpdatedContent(f: ParsedPatchFile, bytes: Buffer): string {
  let current: string
  try {
    current = utf8Decoder.decode(bytes)
  } catch {
    throw new Error(`Cannot update ${f.path} as text because it contains invalid UTF-8. The patch was rejected before any files were written. Use an encoding-aware editor if the file needs changes.`)
  }
  const bom = current.startsWith(UTF8_BOM) ? UTF8_BOM : ''
  const content = current.slice(bom.length)
  const parts = content.split(/(\r?\n)/)
  const hadTrailing = content.endsWith('\n')
  if (hadTrailing) parts.pop()
  const original: FileLine[] = []
  for (let i = 0; i < parts.length; i += 2) {
    original.push({ text: parts[i]!, ending: parts[i + 1] as LineEnding | undefined })
  }
  const defaultEnding = original[0]?.ending ?? '\n'
  let lines = original
  for (const [index, hunk] of (f.hunks ?? []).entries()) {
    lines = applyHunk(lines, hunk, f.path, index + 1, bom, defaultEnding, original)
  }
  const next = bom + lines.map((line, i) => {
    const ending = i < lines.length - 1 || hadTrailing
      ? line.ending ?? lines[i - 1]?.ending ?? defaultEnding
      : ''
    return line.text + ending
  }).join('')
  if (next === current) {
    throw new Error(`patch produced no content change in ${f.path}`)
  }
  return next
}

function applyHunk(
  lines: FileLine[], h: PatchHunk, path: string, hunk: number, bom: string, defaultEnding: LineEnding, original: FileLine[],
): FileLine[] {
  const orderedLines = h.lines.length > 0
    ? h.lines
    : [
        ...h.contextBefore.map((text) => ({ kind: 'context' as const, text })),
        ...h.remove.map((text) => ({ kind: 'remove' as const, text })),
        ...h.add.map((text) => ({ kind: 'add' as const, text })),
      ]
  const needle = orderedLines
    .filter((line) => line.kind !== 'add')
    .map((line) => line.text)
  if (needle.length === 0) {
    throw new Error('empty update hunk has no context in ' + path)
  }
  if (lines !== original) {
    locateHunk(original, needle, h.locator, path, hunk, bom, 'original')
  }
  const match = locateHunk(lines, needle, h.locator, path, hunk, bom, 'staged')

  const replacement: FileLine[] = []
  let source = match
  let i = 0
  while (i < orderedLines.length) {
    if (orderedLines[i]!.kind === 'context') {
      replacement.push(lines[source++]!)
      i += 1
      continue
    }

    const blockStart = source
    const added: string[] = []
    while (i < orderedLines.length && orderedLines[i]!.kind !== 'context') {
      const line = orderedLines[i++]!
      if (line.kind === 'remove') source += 1
      else added.push(line.text)
    }

    const nearbyEnding = lines[source - 1]?.ending ?? lines[source]?.ending ?? lines[blockStart - 1]?.ending ?? defaultEnding
    for (const [offset, text] of added.entries()) {
      const ending = lines[Math.min(blockStart + offset, source - 1)]?.ending ?? nearbyEnding
      const copyIncludesBom = match === 0 && replacement.length === 0 && bom && text.startsWith(bom)
      replacement.push({ text: copyIncludesBom ? text.slice(bom.length) : text, ending })
    }
  }
  return [...lines.slice(0, match), ...replacement, ...lines.slice(source)]
}

function locateHunk(
  lines: FileLine[], needle: string[], locator: string | undefined, path: string, hunk: number, bom: string,
  snapshot: 'original' | 'staged',
): number {
  let start = 0
  if (locator !== undefined) {
    const preceding = findUniqueMatch(lines, [locator], 0, path, hunk, 'locator', bom, snapshot)
    if (preceding === -1) return -1
    start = preceding + 1
  }
  return findUniqueMatch(lines, needle, start, path, hunk, 'context', bom, snapshot)
}

function findUniqueMatch(
  lines: FileLine[], needle: string[], start: number, path: string, hunk: number, kind: 'locator' | 'context', bom: string,
  snapshot: 'original' | 'staged',
): number {
  let match = -1
  for (let i = start; i <= lines.length - needle.length; i += 1) {
    if (!needle.every((text, offset) => {
      const index = i + offset
      const source = lines[index]!.text
      return text === source || (index === 0 && bom && text === bom + source)
    })) continue
    if (match !== -1) {
      const detail = snapshot === 'original' ? `ambiguous ${kind} from the original file` : `ambiguous ${kind}`
      throw new PatchContextError(path, hunk, detail)
    }
    match = i
  }
  if (match === -1 && snapshot === 'staged') throw new PatchContextError(path, hunk, `${kind} not found`)
  return match
}
