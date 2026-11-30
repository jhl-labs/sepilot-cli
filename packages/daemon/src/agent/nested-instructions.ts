import { open, realpath, stat } from 'node:fs/promises'
import { dirname, join, relative, resolve, sep } from 'node:path'
import type { Message } from '@sepilotd/core'

export const NESTED_INSTRUCTION_FILENAMES = ['AGENTS.md', 'CLAUDE.md'] as const

const DEFAULT_PER_FILE_LIMIT = 4000
const MAX_DIRECTORIES_PER_CALL = 8
const MAX_INSTRUCTION_FILES = MAX_DIRECTORIES_PER_CALL * NESTED_INSTRUCTION_FILENAMES.length
const MAX_CONTEXT_CHARS = 12_000
const TRUNCATED_SUFFIX = '\n… [truncated]'
const NESTED_INSTRUCTION_CONTEXT_KEY = 'nestedInstructionContext'

const FILESYSTEM_TOOL_PREFIX = 'fs.'

export interface NestedInstructionFile {
  path: string
  directory: string
  content: string
}

export interface NestedInstructionLookup {
  targetPath: string
  cwd?: string
  workspaceRoot?: string
}

function isPathInside(candidate: string, parent: string): boolean {
  const rel = relative(parent, candidate)
  return rel === '' || (!rel.startsWith('..') && !rel.startsWith(sep) && !/^[A-Za-z]:/u.test(rel))
}

function normalizeContent(raw: string): string {
  const noBom = raw.startsWith('\uFEFF') ? raw.slice(1) : raw
  return noBom.replace(/\r\n/g, '\n').replace(/\s+$/u, '')
}

function truncate(content: string, limit: number): string {
  if (content.length <= limit) return content
  if (limit <= TRUNCATED_SUFFIX.length) return content.slice(0, Math.max(0, limit))
  return content.slice(0, limit - TRUNCATED_SUFFIX.length) + TRUNCATED_SUFFIX
}

async function readBounded(
  path: string,
  limit: number,
  boundary: string,
): Promise<string | null> {
  try {
    const resolved = await realpath(path)
    if (!isPathInside(resolved, boundary)) return null
    if (!(await stat(resolved)).isFile()) return null
    const handle = await open(resolved, 'r')
    try {
      const buffer = Buffer.allocUnsafe(Math.max(4, (limit + 1) * 4))
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0)
      return truncate(normalizeContent(buffer.subarray(0, bytesRead).toString('utf8')), limit)
    } finally {
      await handle.close()
    }
  } catch {
    return null
  }
}

export function nestedInstructionTargetPath(
  toolName: string,
  args: Record<string, unknown> | undefined,
): string | null {
  if (!toolName.startsWith(FILESYSTEM_TOOL_PREFIX) || !args) return null
  for (const key of ['path', 'cwd'] as const) {
    const value = args[key]
    if (typeof value === 'string' && value.trim().length > 0) return value
  }
  return null
}

export class NestedInstructionInjector {
  private readonly perFileLimit: number

  constructor(options: { perFileCharLimit?: number } = {}) {
    this.perFileLimit = options.perFileCharLimit ?? DEFAULT_PER_FILE_LIMIT
  }

  async collect(lookup: NestedInstructionLookup): Promise<NestedInstructionFile[]> {
    if (!lookup.cwd) return []
    let cwd: string
    try {
      cwd = await realpath(resolve(lookup.cwd))
    } catch {
      return []
    }
    let boundary = cwd
    if (lookup.workspaceRoot) {
      try {
        boundary = await realpath(resolve(lookup.workspaceRoot))
      } catch {
        return []
      }
    }
    const target = resolve(cwd, lookup.targetPath)
    if (!isPathInside(target, cwd) || target === cwd) return []

    let targetDir = dirname(target)
    try {
      if ((await stat(target)).isDirectory()) targetDir = target
    } catch {
    }

    const directories: string[] = []
    for (let dir = targetDir; dir !== cwd && isPathInside(dir, cwd); dir = dirname(dir)) {
      directories.push(dir)
      if (directories.length >= MAX_DIRECTORIES_PER_CALL) break
    }
    directories.reverse()

    const files: NestedInstructionFile[] = []
    for (const directory of directories) {
      for (const filename of NESTED_INSTRUCTION_FILENAMES) {
        const path = join(directory, filename)
        const content = await readBounded(path, this.perFileLimit, boundary)
        if (content !== null && content.trim().length > 0) {
          files.push({ path, directory, content })
        }
      }
    }
    return files
  }
}

export interface NestedInstructionContext {
  path: string
  text: string
}

export function buildNestedInstructionContext(
  files: readonly NestedInstructionFile[],
  cwd: string,
): NestedInstructionContext[] {
  const blocks: NestedInstructionContext[] = []
  let remainingChars = MAX_CONTEXT_CHARS
  for (let index = files.length - 1; index >= 0; index -= 1) {
    const file = files[index]!
    const dir = relative(cwd, file.directory).split(sep).join('/')
    const rel = relative(cwd, file.path).split(sep).join('/')
    const heading = `[Directory instructions ${rel} — apply while working under ${dir}/]\n`
    if (remainingChars < heading.length + TRUNCATED_SUFFIX.length + 32) continue
    const text = heading + truncate(file.content, remainingChars - heading.length)
    blocks.push({ path: file.path, text })
    remainingChars -= text.length + 2
  }
  return blocks.reverse()
}

export function nestedInstructionContextMetadata(blocks: NestedInstructionContext[]): Record<string, unknown> {
  return blocks.length ? { [NESTED_INSTRUCTION_CONTEXT_KEY]: blocks } : {}
}

export function nestedInstructionContextOf(message: Message): NestedInstructionContext[] {
  if (message.role !== 'tool') return []
  const value = message.metadata?.[NESTED_INSTRUCTION_CONTEXT_KEY]
  return Array.isArray(value) ? value.slice(0, MAX_INSTRUCTION_FILES).filter((block): block is NestedInstructionContext =>
    block !== null && typeof block === 'object' && typeof block.path === 'string' && typeof block.text === 'string') : []
}

export function renderNestedInstructionContext(messages: Message[], maxChars: number): Message[] {
  const newest = new Map<string, string>()
  const contexts = messages.map(nestedInstructionContextOf)
  for (let index = contexts.length - 1; index >= 0; index -= 1) {
    const files = contexts[index]!
    for (let fileIndex = files.length - 1; fileIndex >= 0; fileIndex -= 1) {
      const { path, text } = files[fileIndex]!
      if (!newest.has(path)) newest.set(path, text)
    }
  }
  if (!newest.size) return messages

  let remainingChars = Math.min(maxChars, MAX_CONTEXT_CHARS)
  const selected = new Map<string, string>()
  for (const [path, text] of newest) {
    const minimumChars = Math.min(text.length, text.indexOf('\n') + TRUNCATED_SUFFIX.length + 32)
    if (remainingChars < minimumChars + 2) continue
    const bounded = truncate(text, remainingChars - 2)
    selected.set(path, bounded)
    remainingChars -= bounded.length + 2
  }
  return messages.map((message, index) => {
    const context = contexts[index]!
    if (!context.length || typeof message.content !== 'string') return message
    const blocks: string[] = []
    for (const { path, text } of context) {
      const visible = selected.get(path)
      if (visible === undefined || newest.get(path) !== text) continue
      blocks.push(visible)
      selected.delete(path)
    }
    const metadata = { ...message.metadata }
    delete metadata[NESTED_INSTRUCTION_CONTEXT_KEY]
    return {
      ...message,
      metadata,
      content: blocks.length ? `${message.content}\n\n${blocks.join('\n')}` : message.content,
    }
  })
}

export const defaultNestedInstructionInjector = new NestedInstructionInjector()
