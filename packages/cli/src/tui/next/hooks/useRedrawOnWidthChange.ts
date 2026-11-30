import { useEffect, useRef, useState } from 'react'

export const CLEAR_SCREEN_AND_SCROLLBACK = '\x1b[2J\x1b[3J\x1b[H'

export const WIDTH_REDRAW_DEBOUNCE_MS = 120

interface Writable {
  write(chunk: string): unknown
}

export function useRedrawOnWidthChange(columns: number, stdout: Writable | null | undefined): number {
  const [redrawKey, setRedrawKey] = useState(0)
  const drawnColumns = useRef(columns)

  useEffect(() => {
    if (columns === drawnColumns.current || !stdout) return
    const timer = setTimeout(() => {
      drawnColumns.current = columns
      stdout.write(CLEAR_SCREEN_AND_SCROLLBACK)
      setRedrawKey((key) => key + 1)
    }, WIDTH_REDRAW_DEBOUNCE_MS)
    return () => clearTimeout(timer)
  }, [columns, stdout])

  return redrawKey
}
