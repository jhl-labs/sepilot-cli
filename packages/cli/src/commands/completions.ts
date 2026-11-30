import { detectCliLocale } from '../utils/locale.js'

const COMPLETIONS_COPY = {
  en: {
    unsupportedShell: (shell: string) => `Unsupported shell: ${shell}`,
    supported: 'Supported: bash, zsh, fish',
    usage: 'Usage: sepilot completions --shell bash >> ~/.bashrc',
  },
  ko: {
    unsupportedShell: (shell: string) => `지원되지 않는 셸: ${shell}`,
    supported: '지원: bash, zsh, fish',
    usage: '사용법: sepilot completions --shell bash >> ~/.bashrc',
  },
} as const

export interface CompletionSubcommand {
  name: string
  description: string
}

export interface CompletionCommand extends CompletionSubcommand {
  subcommands: CompletionSubcommand[]
}

interface CommandLike {
  name(): string
  description(): string
  commands: readonly CommandLike[]
  _hidden?: boolean
}

export function completionTreeFrom(program: CommandLike): CompletionCommand[] {
  const visible = (command: CommandLike) => !command._hidden && command.name() !== 'help'
  return program.commands.filter(visible).map((command) => ({
    name: command.name(),
    description: command.description(),
    subcommands: command.commands.filter(visible).map((sub) => ({ name: sub.name(), description: sub.description() })),
  }))
}

export function completionsCommand(options: { shell?: string }, tree: CompletionCommand[]) {
  const shell = options.shell ?? detectShell()

  switch (shell) {
    case 'bash':
      console.log(generateBashCompletion(tree))
      break
    case 'zsh':
      console.log(generateZshCompletion(tree))
      break
    case 'fish':
      console.log(generateFishCompletion(tree))
      break
    default: {
      const copy = COMPLETIONS_COPY[detectCliLocale()] ?? COMPLETIONS_COPY.en
      console.log(copy.unsupportedShell(shell))
      console.log(copy.supported)
      console.log(copy.usage)
    }
  }
}

function detectShell(): string {
  const shell = process.env.SHELL ?? ''
  if (shell.includes('zsh')) return 'zsh'
  if (shell.includes('fish')) return 'fish'
  return 'bash'
}

function quoted(text: string): string {
  return text.replace(/\s+/g, ' ').trim().replace(/'/g, "'\\''")
}

function withSubcommands(tree: CompletionCommand[]): CompletionCommand[] {
  return tree.filter((command) => command.subcommands.length > 0)
}

function generateBashCompletion(tree: CompletionCommand[]): string {
  const cases = withSubcommands(tree)
    .map((command) => `      ${command.name}) COMPREPLY=($(compgen -W "${command.subcommands.map((sub) => sub.name).join(' ')}" -- "$cur")) ;;`)
    .join('\n')
  return `# sepilot bash completion
_sepilot_completions() {
  local cur="\${COMP_WORDS[COMP_CWORD]}"
  local commands="${tree.map((command) => command.name).join(' ')}"

  if [ "$COMP_CWORD" -eq 1 ]; then
    COMPREPLY=($(compgen -W "$commands" -- "$cur"))
  elif [ "$COMP_CWORD" -eq 2 ]; then
    case "\${COMP_WORDS[1]}" in
${cases}
    esac
  fi
}
complete -F _sepilot_completions sepilot`
}

function generateZshCompletion(tree: CompletionCommand[]): string {
  const describe = (item: CompletionSubcommand) => `'${item.name}:${quoted(item.description).replace(/:/g, '\\:')}'`
  const cases = withSubcommands(tree)
    .map((command) => `        ${command.name}) local -a subs; subs=(${command.subcommands.map(describe).join(' ')}); _describe 'subcommand' subs ;;`)
    .join('\n')
  return `# sepilot zsh completion
_sepilot() {
  local -a commands
  commands=(${tree.map(describe).join(' ')})

  _arguments '1:command:->cmds' '*::arg:->args'

  case "$state" in
    cmds) _describe 'command' commands ;;
    args)
      case $words[1] in
${cases}
      esac ;;
  esac
}
compdef _sepilot sepilot`
}

function generateFishCompletion(tree: CompletionCommand[]): string {
  const lines = tree.map((command) => `complete -c sepilot -n '__fish_use_subcommand' -a '${command.name}' -d '${quoted(command.description)}'`)
  for (const command of withSubcommands(tree)) {
    for (const sub of command.subcommands) {
      lines.push(`complete -c sepilot -n '__fish_seen_subcommand_from ${command.name}' -a '${sub.name}' -d '${quoted(sub.description)}'`)
    }
  }
  return `# sepilot fish completion\n${lines.join('\n')}`
}
