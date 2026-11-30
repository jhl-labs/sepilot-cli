export function isOllamaCloudModel(name: string): boolean {
  return /(?::|-)cloud$/i.test(name)
}

export function isLikelyEmbeddingModel(name: string): boolean {
  return /embed|(?:^|\/)bge-|(?:^|\/)mxbai|minilm/i.test(name)
}

export function orderOllamaModelsForChat(models: readonly string[]): string[] {
  const rank = (name: string) => (isLikelyEmbeddingModel(name) ? 2 : isOllamaCloudModel(name) ? 1 : 0)
  return models
    .map((name, index) => ({ name, index }))
    .sort((left, right) => rank(left.name) - rank(right.name) || left.index - right.index)
    .map(({ name }) => name)
}

export function describeOllamaModel(name: string): string {
  if (isLikelyEmbeddingModel(name)) return 'embedding model (not for chat)'
  if (isOllamaCloudModel(name)) return "runs on Ollama's servers; prompts leave this machine"
  return 'local model'
}
