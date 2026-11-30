import { useCallback, useEffect, useRef, useState } from 'react'

export interface UseExitHintResult {
  exitHint: string | null
  show(message: string): void
  clear(): void
  isArmed(): boolean
}

export function useExitHint(timeoutMs: number): UseExitHintResult {
  const [exitHint, setExitHint] = useState<string | null>(null)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const armedRef = useRef(false)

  const cancelTimer = useCallback(() => {
    if (timerRef.current) {
      clearTimeout(timerRef.current)
      timerRef.current = null
    }
  }, [])

  const show = useCallback((message: string) => {
    cancelTimer()
    armedRef.current = true
    setExitHint(message)
    timerRef.current = setTimeout(() => {
      armedRef.current = false
      setExitHint(null)
      timerRef.current = null
    }, timeoutMs)
  }, [cancelTimer, timeoutMs])

  const clear = useCallback(() => {
    cancelTimer()
    armedRef.current = false
    setExitHint(null)
  }, [cancelTimer])

  const isArmed = useCallback(() => armedRef.current, [])

  useEffect(() => cancelTimer, [cancelTimer])

  return { exitHint, show, clear, isArmed }
}
