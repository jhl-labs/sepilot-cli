import type { ComputerKeyChord, ComputerModifier } from './types.js'

const MODIFIER_ALIASES: Record<string, ComputerModifier> = {
  CTRL: 'ctrl',
  CONTROL: 'ctrl',
  ALT: 'alt',
  OPTION: 'alt',
  OPT: 'alt',
  SHIFT: 'shift',
  CMD: 'meta',
  COMMAND: 'meta',
  META: 'meta',
  WIN: 'meta',
  WINDOWS: 'meta',
  SUPER: 'meta',
}

const KEY_ALIASES: Record<string, string> = {
  RETURN: 'ENTER',
  ESCAPE: 'ESC',
  BKSP: 'BACKSPACE',
  DEL: 'DELETE',
  INS: 'INSERT',
  PGUP: 'PAGEUP',
  PGDN: 'PAGEDOWN',
  PAGE_UP: 'PAGEUP',
  PAGE_DOWN: 'PAGEDOWN',
  ARROWUP: 'UP',
  ARROWDOWN: 'DOWN',
  ARROWLEFT: 'LEFT',
  ARROWRIGHT: 'RIGHT',
  SPACEBAR: 'SPACE',
}

const NAMED_KEYS = new Set([
  'ENTER',
  'ESC',
  'TAB',
  'SPACE',
  'BACKSPACE',
  'DELETE',
  'INSERT',
  'HOME',
  'END',
  'PAGEUP',
  'PAGEDOWN',
  'UP',
  'DOWN',
  'LEFT',
  'RIGHT',
])

export function parseModifier(value: string): ComputerModifier | null {
  return MODIFIER_ALIASES[value.trim().toUpperCase()] ?? null
}

export function parseModifiers(value: unknown): ComputerModifier[] {
  if (!Array.isArray(value)) return []
  const out: ComputerModifier[] = []
  for (const entry of value) {
    const modifier = parseModifier(String(entry))
    if (modifier && !out.includes(modifier)) out.push(modifier)
  }
  return out
}

function canonicalKey(value: string): string | null {
  if (value.length === 1) return value
  const upper = value.trim().toUpperCase()
  const aliased = KEY_ALIASES[upper] ?? upper
  if (NAMED_KEYS.has(aliased)) return aliased
  if (/^F(?:[1-9]|1[0-9]|2[0-4])$/.test(aliased)) return aliased
  return null
}

export function parseKeyChord(keys: readonly string[]): ComputerKeyChord | { error: string } {
  const modifiers: ComputerModifier[] = []
  let key: string | null = null
  for (const raw of keys) {
    const modifier = parseModifier(raw)
    if (modifier) {
      if (!modifiers.includes(modifier)) modifiers.push(modifier)
      continue
    }
    const canonical = canonicalKey(raw)
    if (!canonical) return { error: `Unknown key '${raw}'.` }
    if (key !== null) return { error: 'keys must contain exactly one non-modifier key.' }
    key = canonical
  }
  if (key === null) return { error: 'keys must contain at least one non-modifier key' }
  return { modifiers, key }
}

const X11_NAMED: Record<string, string> = {
  ENTER: 'Return',
  ESC: 'Escape',
  TAB: 'Tab',
  SPACE: 'space',
  BACKSPACE: 'BackSpace',
  DELETE: 'Delete',
  INSERT: 'Insert',
  HOME: 'Home',
  END: 'End',
  PAGEUP: 'Prior',
  PAGEDOWN: 'Next',
  UP: 'Up',
  DOWN: 'Down',
  LEFT: 'Left',
  RIGHT: 'Right',
}

const X11_PUNCTUATION: Record<string, string> = {
  ' ': 'space',
  '!': 'exclam',
  '"': 'quotedbl',
  '#': 'numbersign',
  $: 'dollar',
  '%': 'percent',
  '&': 'ampersand',
  "'": 'apostrophe',
  '(': 'parenleft',
  ')': 'parenright',
  '*': 'asterisk',
  '+': 'plus',
  ',': 'comma',
  '-': 'minus',
  '.': 'period',
  '/': 'slash',
  ':': 'colon',
  ';': 'semicolon',
  '<': 'less',
  '=': 'equal',
  '>': 'greater',
  '?': 'question',
  '@': 'at',
  '[': 'bracketleft',
  '\\': 'backslash',
  ']': 'bracketright',
  '^': 'asciicircum',
  _: 'underscore',
  '`': 'grave',
  '{': 'braceleft',
  '|': 'bar',
  '}': 'braceright',
  '~': 'asciitilde',
}

const X11_MODIFIER: Record<ComputerModifier, string> = {
  ctrl: 'ctrl',
  alt: 'alt',
  shift: 'shift',
  meta: 'super',
}

export function x11ModifierName(modifier: ComputerModifier): string {
  return X11_MODIFIER[modifier]
}

export function toXdotoolKey(chord: ComputerKeyChord): string | null {
  let keysym: string | undefined
  if (chord.key.length === 1) {
    if (/^[a-z0-9]$/i.test(chord.key)) {
      keysym = chord.modifiers.length > 0 ? chord.key.toLowerCase() : chord.key
    } else {
      keysym = X11_PUNCTUATION[chord.key]
    }
  } else if (/^F\d+$/.test(chord.key)) {
    keysym = chord.key
  } else {
    keysym = X11_NAMED[chord.key]
  }
  if (!keysym) return null
  return [...chord.modifiers.map(x11ModifierName), keysym].join('+')
}

const MAC_KEY_CODES: Record<string, number> = {
  a: 0, s: 1, d: 2, f: 3, h: 4, g: 5, z: 6, x: 7, c: 8, v: 9, b: 11, q: 12, w: 13, e: 14, r: 15,
  y: 16, t: 17, '1': 18, '2': 19, '3': 20, '4': 21, '6': 22, '5': 23, '=': 24, '9': 25, '7': 26,
  '-': 27, '8': 28, '0': 29, ']': 30, o: 31, u: 32, '[': 33, i: 34, p: 35, l: 37, j: 38, "'": 39,
  k: 40, ';': 41, '\\': 42, ',': 43, '/': 44, n: 45, m: 46, '.': 47, '`': 50,
  ENTER: 36, TAB: 48, SPACE: 49, ' ': 49, BACKSPACE: 51, ESC: 53, HOME: 115, PAGEUP: 116,
  DELETE: 117, END: 119, PAGEDOWN: 121, LEFT: 123, RIGHT: 124, DOWN: 125, UP: 126, INSERT: 114,
  F1: 122, F2: 120, F3: 99, F4: 118, F5: 96, F6: 97, F7: 98, F8: 100, F9: 101, F10: 109, F11: 103,
  F12: 111, F13: 105, F14: 107, F15: 113, F16: 106, F17: 64, F18: 79, F19: 80, F20: 90,
}

const MAC_SHIFTED: Record<string, string> = {
  '!': '1', '@': '2', '#': '3', $: '4', '%': '5', '^': '6', '&': '7', '*': '8', '(': '9', ')': '0',
  _: '-', '+': '=', '{': '[', '}': ']', '|': '\\', ':': ';', '"': "'", '<': ',', '>': '.', '?': '/',
  '~': '`',
}

const MAC_FLAGS: Record<ComputerModifier, number> = {
  shift: 0x20000,
  ctrl: 0x40000,
  alt: 0x80000,
  meta: 0x100000,
}

export function macModifierFlags(modifiers: readonly ComputerModifier[]): number {
  return modifiers.reduce((flags, modifier) => flags | MAC_FLAGS[modifier], 0)
}

export function toMacKey(chord: ComputerKeyChord): { keyCode: number; flags: number } | null {
  let key = chord.key
  const modifiers = [...chord.modifiers]
  if (key.length === 1) {
    if (/^[A-Z]$/.test(key)) {
      if (modifiers.length === 0) modifiers.push('shift')
      key = key.toLowerCase()
    } else if (MAC_SHIFTED[key]) {
      key = MAC_SHIFTED[key]!
      if (!modifiers.includes('shift')) modifiers.push('shift')
    }
  }
  const keyCode = MAC_KEY_CODES[key]
  if (keyCode === undefined) return null
  return { keyCode, flags: macModifierFlags(modifiers) }
}
