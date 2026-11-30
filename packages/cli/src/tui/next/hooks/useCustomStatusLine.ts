import { useEffect, useState } from 'react'
import { runStatusLineCommand, type StatusLineInput } from '../runtime/custom-status-line.js'

export const STATUS_LINE_DEBOUNCE_MS = 300

export interface CustomStatusLineState {
  text: string
  error: string | null
}

const EMPTY: CustomStatusLineState = { text: '', error: null }

export function useCustomStatusLine(
  command: string | undefined,
  input: StatusLineInput,
  cwd: string,
): CustomStatusLineState {
  const [state, setState] = useState<CustomStatusLineState>(EMPTY)
  const inputKey = JSON.stringify(input)

  useEffect(() => {
    if (!command) {
      setState(EMPTY)
      return
    }
    const controller = new AbortController()
    const timer = setTimeout(() => {
      runStatusLineCommand(command, JSON.parse(inputKey) as StatusLineInput, { cwd, signal: controller.signal })
        .then((text) => {
          if (!controller.signal.aborted) setState({ text, error: null })
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted) return
          setState((current) => ({ text: current.text, error: error instanceof Error ? error.message : String(error) }))
        })
    }, STATUS_LINE_DEBOUNCE_MS)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [command, cwd, inputKey])

  return state
}
