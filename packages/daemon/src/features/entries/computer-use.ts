import { createComputerUseTools, onComputerToolActivity, setComputerInputGate } from '../../tools/computer-use.js'
import { resolveNativeComputerBackend } from '../../tools/computer/backend.js'
import { runOnComputer } from '../../tools/computer/scope.js'
import type { ComputerBackend } from '../../tools/computer/types.js'
import { currentVirtualDesktopKey, virtualDesktopKeyForSession, virtualDesktops } from '../../tools/computer/virtual-desktop.js'
import { ComputerScreenViewSource } from '../../views/computer-screen-view-source.js'
import { liveViewRegistry } from '../../views/live-view-registry.js'
import type { FeatureToolRegistrar } from '../types.js'

const SESSION_KEY_PREFIX = 'session:'

function backendForDesktop(backend: ComputerBackend, key: string): ComputerBackend {
  return new Proxy(backend, {
    get(target, property, receiver) {
      const value = Reflect.get(target, property, receiver)
      if (typeof value !== 'function') return value
      return (...args: unknown[]) =>
        runOnComputer(key, () => (value as (...inner: unknown[]) => unknown).apply(target, args))
    },
  })
}

export const registerTools: FeatureToolRegistrar = (registry) => {
  for (const tool of createComputerUseTools()) {
    registry.register(tool)
  }

  const views = liveViewRegistry(registry)
  const sources = new Map<string, ComputerScreenViewSource>()
  const sourceForCurrentCall = (): ComputerScreenViewSource | undefined =>
    sources.get(currentVirtualDesktopKey(process.env))

  virtualDesktops().onChange((key, desktop) => {
    if (!desktop) {
      sources.get(key)?.close('Virtual desktop stopped')
      sources.delete(key)
      return
    }
    const backend = resolveNativeComputerBackend('linux')
    if (!backend) return
    const source = new ComputerScreenViewSource(
      backendForDesktop(backend, key),
      'Agent computer',
      `${desktop.width}x${desktop.height} virtual desktop ${desktop.display}`,
    )
    if (key.startsWith(SESSION_KEY_PREFIX)) source.update({ sessionId: key.slice(SESSION_KEY_PREFIX.length) })
    sources.set(key, source)
    views.register(source)
  })
  setComputerInputGate(() =>
    sourceForCurrentCall()?.view.controller === 'human'
      ? 'The user has taken control of the agent computer.'
      : null,
  )
  onComputerToolActivity((sessionId) => {
    const source = sources.get(virtualDesktopKeyForSession(process.env, sessionId))
    if (!source) return
    source.update({ sessionId })
    views.markActivity(source.view.id)
  })
}
