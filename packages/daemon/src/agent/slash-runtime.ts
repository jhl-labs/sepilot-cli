export interface ExpandDeps {
  args: string
  runCommand: (cmd: string) => Promise<string>
  readFile: (path: string) => Promise<string>
}

const CLAUDE_ARGUMENT_PLACEHOLDER = /\$(ARGUMENTS|\d+)/g
const STORED_COMMAND_ARGUMENT_PLACEHOLDER = /\$(ARGUMENTS|(?:ARG_FIRST|ARGS)(?![A-Za-z0-9_])|\d+)/g

export function expandArgumentPlaceholders(
  tpl: string,
  args: string,
  options: { storedCommand?: boolean } = {},
): string {
  const positional = args.split(/\s+/).filter(Boolean)
  const pattern = options.storedCommand ? STORED_COMMAND_ARGUMENT_PLACEHOLDER : CLAUDE_ARGUMENT_PLACEHOLDER
  return tpl.replace(pattern, (_, token: string) => {
    if (token === 'ARGUMENTS' || token === 'ARGS') return args
    if (token === 'ARG_FIRST') return positional[0] ?? ''
    return positional[Number(token) - 1] ?? ''
  })
}

export async function expandCommandTemplate(tpl: string, deps: ExpandDeps): Promise<string> {
  let out = expandArgumentPlaceholders(tpl, deps.args)
  out = await replaceAsync(out, /!`([^`]+)`/g, async (_, cmd) =>
    (await deps.runCommand(cmd)).trim(),
  )
  out = await replaceAsync(out, /@([^\s]+)/g, async (_, path) =>
    (await deps.readFile(path)).trim(),
  )
  return out
}

async function replaceAsync(
  s: string,
  re: RegExp,
  fn: (m: string, g1: string) => Promise<string>,
): Promise<string> {
  const parts: string[] = []
  let last = 0
  let m: RegExpExecArray | null
  re.lastIndex = 0
  while ((m = re.exec(s)) !== null) {
    parts.push(s.slice(last, m.index))
    parts.push(await fn(m[0], m[1]))
    last = m.index + m[0].length
  }
  parts.push(s.slice(last))
  return parts.join('')
}
