import type { Command } from 'commander'
import { closestMatch } from './closest-match.js'

interface CommandInternals {
  _actionHandler?: unknown
  registeredArguments?: readonly unknown[]
}

export function rejectUnknownSubcommands(root: Command): void {
  const visit = (command: Command) => {
    const internals = command as unknown as CommandInternals
    const takesNoArguments = (internals.registeredArguments?.length ?? 0) === 0
    if (command.commands.length > 0 && internals._actionHandler && takesNoArguments) {
      command.allowExcessArguments(true)
      command.hook('preAction', (self, actionCommand) => {
        if (actionCommand !== self || self.args.length === 0) return
        const typed = self.args[0]!
        const names = self.commands.flatMap((sub) => [sub.name(), ...sub.aliases()])
        const suggestion = closestMatch(typed, names)
        self.error(`error: unknown subcommand '${typed}' for '${self.name()}'${suggestion ? `\n(Did you mean ${suggestion}?)` : ''}`, { code: 'commander.unknownCommand' })
      })
    }
    command.commands.forEach(visit)
  }
  visit(root)
}
