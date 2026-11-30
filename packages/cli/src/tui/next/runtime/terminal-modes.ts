export function inlineTerminalSequences(mouse: boolean): { enter: string; exit: string } {
  return {
    enter: '\u001b[?2004h' + (mouse ? '\u001b[?1006h\u001b[?1000h' : ''),
    exit: (mouse ? '\u001b[?1000l\u001b[?1006l' : '') + '\u001b[?2004l',
  }
}
