import { AsyncLocalStorage } from 'node:async_hooks'

interface ComputerScope {
  sessionId?: string
  desktopKey?: string
}

const scope = new AsyncLocalStorage<ComputerScope>()

export function runInComputerScope<T>(sessionId: string | undefined, run: () => T): T {
  return sessionId ? scope.run({ sessionId }, run) : run()
}

export function runOnComputer<T>(desktopKey: string, run: () => T): T {
  return scope.run({ desktopKey }, run)
}

export function currentComputerScope(): string | undefined {
  return scope.getStore()?.sessionId
}

export function pinnedComputerKey(): string | undefined {
  return scope.getStore()?.desktopKey
}
