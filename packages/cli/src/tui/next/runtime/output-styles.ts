import { readdir, readFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { parse as parseYaml } from 'yaml'
import { BUILTIN_OUTPUT_STYLES as SHARED_OUTPUT_STYLES, DEFAULT_OUTPUT_STYLE } from '@sepilotd/api-client'

export { DEFAULT_OUTPUT_STYLE }

export const OUTPUT_STYLE_MAX_CHARS = 8_000
const OUTPUT_STYLE_NAME = /^[a-z0-9][a-z0-9._-]{0,63}$/

export type OutputStyleSource = 'builtin' | 'project' | 'user'

export interface OutputStyle {
  name: string
  description: string
  instructions: string
  source: OutputStyleSource
}

export const BUILTIN_OUTPUT_STYLES: readonly OutputStyle[] = SHARED_OUTPUT_STYLES.map((style) => ({
  ...style,
  source: 'builtin' as const,
}))

export interface OutputStyleDirectory {
  path: string
  source: Exclude<OutputStyleSource, 'builtin'>
}

export function outputStyleDirectories(cwd: string, homeDir: string, dataDir: string): OutputStyleDirectory[] {
  return [
    { path: join(cwd, '.sepilotd', 'output-styles'), source: 'project' },
    { path: join(cwd, '.claude', 'output-styles'), source: 'project' },
    { path: join(dataDir, 'output-styles'), source: 'user' },
    { path: join(homeDir, '.claude', 'output-styles'), source: 'user' },
  ]
}

export function parseOutputStyleMarkdown(
  fileName: string,
  content: string,
  source: OutputStyleDirectory['source'],
): OutputStyle | null {
  const match = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/.exec(content)
  let frontmatter: Record<string, unknown> = {}
  if (match) {
    try {
      const parsed: unknown = parseYaml(match[1] ?? '')
      if (parsed && typeof parsed === 'object') frontmatter = parsed as Record<string, unknown>
    } catch {
      return null
    }
  }
  const body = (match ? match[2] ?? '' : content).trim()
  const rawName = typeof frontmatter.name === 'string' ? frontmatter.name : basename(fileName, '.md')
  const name = rawName.trim().toLowerCase().replace(/\s+/g, '-')
  if (!OUTPUT_STYLE_NAME.test(name) || !body || body.length > OUTPUT_STYLE_MAX_CHARS) return null
  const description = typeof frontmatter.description === 'string' ? frontmatter.description.trim() : ''
  return { name, description, instructions: body, source }
}

export async function discoverOutputStyles(directories: readonly OutputStyleDirectory[]): Promise<OutputStyle[]> {
  const byName = new Map(BUILTIN_OUTPUT_STYLES.map((style) => [style.name, style]))
  for (const directory of directories) {
    let entries: string[]
    try {
      entries = await readdir(directory.path)
    } catch {
      continue
    }
    for (const entry of entries.filter((file) => file.endsWith('.md')).sort()) {
      try {
        const style = parseOutputStyleMarkdown(entry, await readFile(join(directory.path, entry), 'utf8'), directory.source)
        if (style && !byName.has(style.name)) byName.set(style.name, style)
      } catch {
      }
    }
  }
  return [...byName.values()]
}

export function findOutputStyle(styles: readonly OutputStyle[], name: string | undefined): OutputStyle | undefined {
  const wanted = name?.trim().toLowerCase()
  return wanted ? styles.find((style) => style.name === wanted) : undefined
}

export function formatOutputStyleList(styles: readonly OutputStyle[], current: string): string {
  const lines = styles.map((style) => {
    const marker = style.name === current ? '*' : ' '
    const origin = style.source === 'builtin' ? '' : ` (${style.source})`
    return `${marker} ${style.name}${origin}${style.description ? ` - ${style.description}` : ''}`
  })
  return [`Output style: ${current}`, ...lines, 'Usage: /output-style <name>'].join('\n')
}
