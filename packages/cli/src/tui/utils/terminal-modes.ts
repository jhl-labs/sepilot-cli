const LEGACY_MOUSE_ENTER = [
  '\x1b[?1000h',
  '\x1b[?1002h',
  '\x1b[?1006h',
  '\x1b[?1007h',
].join('')

const LEGACY_MOUSE_EXIT = [
  '\x1b[?1007l',
  '\x1b[?1006l',
  '\x1b[?1002l',
  '\x1b[?1000l',
].join('')

export function legacyTerminalSequences(mouse: boolean): { enter: string; exit: string } {
  return {
    enter: '\x1b[?1049h\x1b[H' + (mouse ? LEGACY_MOUSE_ENTER : '') + '\x1b[?2004h',
    exit: '\x1b[?2004l' + (mouse ? LEGACY_MOUSE_EXIT : '') + '\x1b[?1049l',
  }
}

export const { enter: TUI_ENTER_SEQUENCE, exit: TUI_EXIT_SEQUENCE } = legacyTerminalSequences(true)
