import type { DaemonProviderInfo } from '@sepilotd/api-client'

export interface ModelRef {
  provider?: string
  model: string
}

export function resolveModelRef(model: string, providers: readonly DaemonProviderInfo[]): ModelRef {
  const slash = model.indexOf('/')
  if (slash <= 0 || slash === model.length - 1) return { model }
  const listedWhole = providers.some((provider) => (
    provider.models.some(({ id }) => id === model) || provider.configuredModelIds.includes(model)
  ))
  if (listedWhole) return { model }
  const prefix = model.slice(0, slash).toLowerCase()
  const provider = providers.find(({ id }) => id.toLowerCase() === prefix)
  return provider ? { provider: provider.id, model: model.slice(slash + 1) } : { model }
}
