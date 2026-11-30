import { Ollama } from 'ollama'
import { randomUUID } from 'node:crypto'
import type {
  ILLMProvider,
  LLMRequestOptions,
  ChatRequest,
  ChatResponse,
  StreamChunk,
  ModelInfo,
  ModelCatalogAuthority,
  ModelCatalogRefreshResult,
  Message,
  ToolCall,
} from '@sepilotd/core'
import {
  getAbortError,
  throwIfAborted,
} from '../abort.js'
import { getProviderSdkFetch } from './http-timeout.js'
import { toApiError, wrapError } from './utils.js'
import { normalizeToolSchema } from './schema-normalize.js'
import { partitionSystemMessages } from './system-messages.js'

export interface OllamaProviderConfig {
  baseUrl: string
  headers?: HeadersInit
  models: string[]
}

interface OllamaToolCall {
  id?: string
  function?: { name?: string; arguments?: Record<string, unknown> }
}

export function resolveOllamaToolCallName(
  returnedName: string,
  callId: string | undefined,
  offeredNames: ReadonlySet<string>,
): string {
  if (!returnedName || offeredNames.has(returnedName) || !callId) return returnedName
  const match = /^functions\.(.+):\d+$/.exec(callId)
  const named = match?.[1]
  if (named && offeredNames.has(named) && named.endsWith(`.${returnedName}`)) return named
  return returnedName
}

interface OllamaChatResponse {
  message?: {
    content?: string
    thinking?: string
    tool_calls?: OllamaToolCall[]
  }
  prompt_eval_count?: number
  eval_count?: number
  done?: boolean
  done_reason?: string
}

interface OllamaChatChunk {
  message?: {
    content?: string
    thinking?: string
    tool_calls?: Array<{ id?: string; function: { name: string; arguments: Record<string, unknown> } }>
  }
  done?: boolean
  done_reason?: string
  prompt_eval_count?: number
  eval_count?: number
}

function mapOllamaFinishReason(
  doneReason: string | undefined,
  done: boolean | undefined,
  hasToolCalls: boolean,
): ChatResponse['finishReason'] {
  if (hasToolCalls) return 'tool_use'
  if (doneReason === 'length') return 'length'
  if (doneReason === 'stop') return 'stop'
  return done ? 'stop' : 'length'
}

function mapRole(role: Message['role']): string {
  return role
}

export function toOllamaMessage(msg: Message): {
  role: string
  content: string
  images?: string[]
} {
  if (typeof msg.content === 'string') {
    return { role: mapRole(msg.role), content: msg.content }
  }
  const textParts: string[] = []
  const images: string[] = []
  for (const part of msg.content) {
    if (part.type === 'text') {
      textParts.push(part.text)
    } else if (part.type === 'image' && part.source.type === 'base64') {
      images.push(part.source.data)
    }
  }
  return {
    role: mapRole(msg.role),
    content: textParts.join('\n'),
    ...(images.length > 0 ? { images } : {}),
  }
}

const EMBEDDING_ONLY_PATTERN =
  /(?:^|[-_/:])(embed(?:ding)?|bge[-_].*m3|nomic[-_]embed|all[-_]minilm|mxbai|gte|arctic[-_]embed|snowflake[-_]arctic[-_]embed)(?:[-_:]|$)/i
const VISION_PATTERN =
  /(?:^|[-_/:])(vl|vision|image|multimodal|llava|bakllava|moondream|minicpm[-_]v|granite[-_.].*vision)(?:[-_:]|$)/i
const OLLAMA_CONTEXT_WINDOW = 128_000
const OLLAMA_DEFAULT_MAX_OUTPUT_TOKENS = 32_768
const OLLAMA_CAPABILITY_PROBE_TIMEOUT_MS = 10_000
const OLLAMA_CAPABILITY_PROBE_MAX_CONCURRENCY = 4

export interface OllamaCapabilityProbeOptions {
  timeoutMs?: number
  maxConcurrency?: number
}

interface OllamaModelCapabilityProbe {
  capabilities: string[] | null
  permanentlyUnavailable: boolean
}

export function isOllamaCapabilityProbeEnabled(): boolean {
  const raw = process.env.SEPILOTD_OLLAMA_CAPABILITY_PROBE?.trim().toLowerCase()
  return raw !== '0' && raw !== 'false' && raw !== 'off'
}

export function ollamaCapabilitiesFromProbe(capabilities: string[]): {
  vision: boolean
  toolUse: boolean
  embedding: boolean
  thinking: boolean
} {
  const set = new Set(capabilities.map((c) => c.toLowerCase()))
  return {
    vision: set.has('vision'),
    toolUse: set.has('tools'),
    embedding: set.has('embedding'),
    thinking: set.has('thinking'),
  }
}

function buildModelInfo(id: string, probed?: string[]): ModelInfo {
  const isEmbedding = probed
    ? probed.map((c) => c.toLowerCase()).includes('embedding')
    : EMBEDDING_ONLY_PATTERN.test(id)
  const probedCaps = probed ? ollamaCapabilitiesFromProbe(probed) : null
  const hasVision = probedCaps ? probedCaps.vision : VISION_PATTERN.test(id) && !isEmbedding
  const hasToolUse = probedCaps ? probedCaps.toolUse : !isEmbedding
  const hasThinking = probedCaps ? probedCaps.thinking : false
  return {
    id,
    name: id,
    contextWindow: OLLAMA_CONTEXT_WINDOW,
    maxOutputTokens: isEmbedding ? 0 : OLLAMA_DEFAULT_MAX_OUTPUT_TOKENS,
    capabilities: {
      vision: hasVision,
      toolUse: hasToolUse,
      streaming: !isEmbedding,
      embedding: isEmbedding,
      thinking: hasThinking,
      thinkingEffort: 'binary',
    },
  }
}

export function ollamaThinkOption(
  level: ChatRequest['thinkingLevel'] | 'auto' | undefined,
  model: ModelInfo | undefined,
): { think?: boolean | 'low' | 'medium' | 'high' } {
  if (level === undefined || level === 'auto' || !model?.capabilities.thinking) return {}
  if (level === 'off') return { think: false }
  if (model.capabilities.thinkingControl === 'think-levels') return { think: level === 'max' ? 'high' : level }
  return { think: true }
}

export async function fetchOllamaModelCapabilities(
  baseUrl: string,
  model: string,
  headers?: HeadersInit,
  signal?: AbortSignal,
): Promise<string[] | null> {
  return (await probeOllamaModelCapabilities(baseUrl, model, headers, signal)).capabilities
}

async function probeOllamaModelCapabilities(
  baseUrl: string,
  model: string,
  headers?: HeadersInit,
  signal?: AbortSignal,
): Promise<OllamaModelCapabilityProbe> {
  try {
    const url = new URL('/api/show', baseUrl).toString()
    const requestHeaders = new Headers(headers)
    if (!requestHeaders.has('content-type')) {
      requestHeaders.set('content-type', 'application/json')
    }
    const res = await getProviderSdkFetch()(url, {
      method: 'POST',
      headers: requestHeaders,
      body: JSON.stringify({ model }),
      signal,
    })
    if (!res.ok) {
      await res.body?.cancel().catch(() => undefined)
      return { capabilities: null, permanentlyUnavailable: res.status === 410 }
    }
    const data = (await res.json()) as { capabilities?: unknown }
    if (!Array.isArray(data.capabilities)) {
      return { capabilities: null, permanentlyUnavailable: false }
    }
    return {
      capabilities: data.capabilities.filter((c): c is string => typeof c === 'string'),
      permanentlyUnavailable: false,
    }
  } catch {
    return { capabilities: null, permanentlyUnavailable: false }
  }
}

function mergeProbedModelInfo(
  previous: ModelInfo | undefined,
  id: string,
  caps: string[],
): ModelInfo {
  const probed = buildModelInfo(id, caps)
  if (!previous) return probed
  let maxOutputTokens = previous.maxOutputTokens
  if (probed.capabilities.embedding) {
    maxOutputTokens = 0
  } else if (previous.capabilities.embedding) {
    maxOutputTokens = probed.maxOutputTokens
  }
  return {
    ...previous,
    maxOutputTokens,
    capabilities: probed.capabilities,
  }
}

export class OllamaProvider implements ILLMProvider {
  readonly id = 'ollama'
  readonly name = 'Ollama'
  readonly models: ModelInfo[]
  readonly baseUrl: string
  readonly headers?: HeadersInit
  private catalogAuthority: ModelCatalogAuthority = 'configured'
  private client: Ollama
  private readonly providerFetch: typeof globalThis.fetch

  constructor(config: OllamaProviderConfig) {
    this.baseUrl = config.baseUrl
    this.headers = config.headers
    this.providerFetch = getProviderSdkFetch()
    this.client = new Ollama({
      host: config.baseUrl,
      headers: config.headers,
      fetch: this.providerFetch,
    })
    this.models = config.models.map((m) => buildModelInfo(m))
  }

  private clientForSignal(signal?: AbortSignal): Ollama {
    if (!signal) return this.client

    return new Ollama({
      host: this.baseUrl,
      headers: this.headers,
      fetch: (input, init) => {
        const sdkSignal = init?.signal
        const requestSignal = sdkSignal && sdkSignal !== signal
          ? AbortSignal.any([sdkSignal, signal])
          : signal
        return this.providerFetch(input, { ...init, signal: requestSignal })
      },
    })
  }

  static async listAvailableModels(
    baseUrl: string,
    headers?: HeadersInit,
  ): Promise<string[]> {
    const url = new URL('/api/tags', baseUrl).toString()
    const res = await getProviderSdkFetch()(url, { headers })
    if (!res.ok) {
      throw new Error(`Ollama /api/tags responded ${res.status}`)
    }
    const data = (await res.json()) as { models?: Array<{ name?: string }> }
    return (data.models ?? [])
      .map((m) => m.name)
      .filter((name): name is string => typeof name === 'string' && name.length > 0)
  }

  get modelCatalogAuthority(): ModelCatalogAuthority {
    return this.catalogAuthority
  }

  async refreshModelCatalog(): Promise<ModelCatalogRefreshResult> {
    const discovered = Array.from(new Set(
      (await OllamaProvider.listAvailableModels(this.baseUrl, this.headers))
        .map((id) => id.trim())
        .filter((id) => id.length > 0),
    ))
    const previousById = new Map(this.models.map((model) => [model.id, model] as const))
    const probe = await this.probeModelCapabilities(discovered)
    const available = discovered.filter((id) => !probe.permanentlyUnavailable.has(id))
    const discoveredSet = new Set(available)
    const added = available.filter((id) => !previousById.has(id))
    const removed = this.models
      .map((model) => model.id)
      .filter((id) => !discoveredSet.has(id))
    const nextModels = available.map((id) => {
      const previous = previousById.get(id)
      const probed = probe.capabilities.get(id)
      return probed === undefined
        ? previous ?? buildModelInfo(id)
        : mergeProbedModelInfo(previous, id, probed)
    })

    this.models.splice(0, this.models.length, ...nextModels)
    this.catalogAuthority = 'endpoint'

    return { modelIds: available, added, removed }
  }

  addDiscoveredModels(modelIds: string[]): string[] {
    const existing = new Set(this.models.map((m) => m.id))
    const added: string[] = []
    for (const id of modelIds) {
      if (existing.has(id)) continue
      this.models.push(buildModelInfo(id))
      existing.add(id)
      added.push(id)
    }
    return added
  }

  async probeCapabilities(options: OllamaCapabilityProbeOptions = {}): Promise<void> {
    const probedCapabilities = (await this.probeModelCapabilities(
      this.models.map((model) => model.id),
      options,
    )).capabilities
    for (let index = 0; index < this.models.length; index += 1) {
      const info = this.models[index]
      if (!info) continue
      const probed = probedCapabilities.get(info.id)
      if (probed !== undefined) {
        this.models[index] = mergeProbedModelInfo(info, info.id, probed)
      }
    }
  }

  private async probeModelCapabilities(
    modelIds: string[],
    options: OllamaCapabilityProbeOptions = {},
  ): Promise<{
    capabilities: Map<string, string[]>
    permanentlyUnavailable: Set<string>
  }> {
    const capabilities = new Map<string, string[]>()
    const permanentlyUnavailable = new Set<string>()
    if (!isOllamaCapabilityProbeEnabled() || modelIds.length === 0) {
      return { capabilities, permanentlyUnavailable }
    }

    const requestedTimeout = options.timeoutMs ?? OLLAMA_CAPABILITY_PROBE_TIMEOUT_MS
    const timeoutMs = Number.isFinite(requestedTimeout)
      ? Math.max(1, Math.trunc(requestedTimeout))
      : OLLAMA_CAPABILITY_PROBE_TIMEOUT_MS
    const requestedConcurrency = options.maxConcurrency
      ?? OLLAMA_CAPABILITY_PROBE_MAX_CONCURRENCY
    const maxConcurrency = Number.isFinite(requestedConcurrency)
      ? Math.max(1, Math.min(modelIds.length, Math.trunc(requestedConcurrency)))
      : Math.min(modelIds.length, OLLAMA_CAPABILITY_PROBE_MAX_CONCURRENCY)
    const signal = AbortSignal.timeout(timeoutMs)
    let nextIndex = 0

    const worker = async (): Promise<void> => {
      while (!signal.aborted) {
        const index = nextIndex
        nextIndex += 1
        const modelId = modelIds[index]
        if (!modelId) return
        const probed = await probeOllamaModelCapabilities(
          this.baseUrl,
          modelId,
          this.headers,
          signal,
        )
        if (probed.permanentlyUnavailable) {
          permanentlyUnavailable.add(modelId)
        } else if (probed.capabilities !== null) {
          capabilities.set(modelId, probed.capabilities)
        }
      }
    }

    await Promise.all(Array.from({ length: maxConcurrency }, () => worker()))
    return { capabilities, permanentlyUnavailable }
  }

  async chat(request: ChatRequest, options?: LLMRequestOptions): Promise<ChatResponse> {
    throwIfAborted(options?.signal, 'Ollama request aborted')
    try {
      const client = this.clientForSignal(options?.signal)
      const normalized = partitionSystemMessages(request.messages, request.systemPrompt)
      const messages = normalized.messages.map((m) => toOllamaMessage(m))

      if (normalized.systemText) {
        messages.unshift({ role: 'system', content: normalized.systemText })
      }

      const tools = request.tools?.map(t => ({
        type: 'function' as const,
        function: {
          name: t.name,
          description: t.description,
          parameters: normalizeToolSchema(t.inputSchema, 'ollama') as Record<string, unknown>,
        },
      }))

      const response = (await client.chat({
        model: request.model,
        messages,
        stream: false,
        tools: tools?.length ? tools : undefined,
        ...ollamaThinkOption(request.thinkingLevel, this.models.find((model) => model.id === request.model)),
        options: {
          temperature: request.temperature,
          num_predict: request.maxTokens,
        },
      } as Parameters<typeof this.client.chat>[0])) as OllamaChatResponse

      const offeredToolNames = new Set(request.tools?.map((tool) => tool.name) ?? [])
      const toolCalls: ToolCall[] = (response.message?.tool_calls ?? []).map((tc) => ({
        id: randomUUID(),
        name: resolveOllamaToolCallName(tc.function?.name ?? '', tc.id, offeredToolNames),
        arguments: (tc.function?.arguments ?? {}) as Record<string, unknown>,
      }))

      return {
        message: {
          role: 'assistant',
          content: response.message?.content ?? '',
          toolCalls: toolCalls.length > 0 ? toolCalls : undefined,
        },
        thinking: response.message?.thinking || undefined,
        usage: {
          inputTokens: response.prompt_eval_count ?? 0,
          outputTokens: response.eval_count ?? 0,
        },
        finishReason: mapOllamaFinishReason(response.done_reason, response.done, toolCalls.length > 0),
      }
    } catch (err) {
      if (options?.signal?.aborted) {
        throw getAbortError(options.signal, 'Ollama request aborted')
      }
      throw wrapError(err)
    }
  }

  async embed(texts: string[], model: string): Promise<number[][]> {
    try {
      const response = await this.client.embed({
        model,
        input: texts,
      })

      return response.embeddings ?? []
    } catch (err) {
      throw wrapError(err)
    }
  }

  async *stream(request: ChatRequest, options?: LLMRequestOptions): AsyncIterable<StreamChunk> {
    throwIfAborted(options?.signal, 'Ollama stream aborted')
    try {
      const normalized = partitionSystemMessages(request.messages, request.systemPrompt)
      const messages = normalized.messages.map((m) => toOllamaMessage(m))

      if (normalized.systemText) {
        messages.unshift({ role: 'system', content: normalized.systemText })
      }

      const tools = request.tools?.map(t => ({
        type: 'function' as const,
        function: { name: t.name, description: t.description, parameters: normalizeToolSchema(t.inputSchema, 'ollama') as Record<string, unknown> },
      }))

      const offeredToolNames = new Set(request.tools?.map((tool) => tool.name) ?? [])
      const streamResult = await this.client.chat({
        model: request.model,
        messages,
        stream: true,
        tools: tools?.length ? tools : undefined,
        ...ollamaThinkOption(request.thinkingLevel, this.models.find((model) => model.id === request.model)),
        options: {
          temperature: request.temperature,
          num_predict: request.maxTokens,
        },
      } as Parameters<typeof this.client.chat>[0])
      const response = streamResult as unknown as AsyncIterable<OllamaChatChunk>

      const onAbort = () => {
        this.client.abort()
      }
      options?.signal?.addEventListener('abort', onAbort, { once: true })

      try {
        for await (const chunk of response) {
          if (chunk.message?.thinking) {
            yield { type: 'thinking', text: chunk.message.thinking }
          }

          if (chunk.message?.content) {
            yield { type: 'text', text: chunk.message.content }
          }

          const chunkToolCalls = chunk.message?.tool_calls

          if (chunkToolCalls?.length) {
            for (const tc of chunkToolCalls) {
              const id = randomUUID()
              yield {
                type: 'tool_call_start' as const,
                toolCall: {
                  id,
                  name: resolveOllamaToolCallName(tc.function?.name ?? '', tc.id, offeredToolNames),
                },
              }
              yield {
                type: 'tool_call_delta' as const,
                toolCallId: id,
                delta: JSON.stringify(tc.function?.arguments ?? {}),
              }
              yield { type: 'tool_call_end' as const, toolCallId: id }
            }
          }

          if (chunk.done) {
            yield {
              type: 'usage',
              usage: {
                inputTokens: chunk.prompt_eval_count ?? 0,
                outputTokens: chunk.eval_count ?? 0,
              },
            }
            const hasToolCalls = Boolean(chunkToolCalls?.length)
            yield {
              type: 'done',
              finishReason: mapOllamaFinishReason(chunk.done_reason, chunk.done, hasToolCalls),
            }
            break
          }
        }
      } finally {
        options?.signal?.removeEventListener('abort', onAbort)
      }
    } catch (err) {
      if (options?.signal?.aborted) {
        yield { type: 'error', error: toApiError(getAbortError(options.signal, 'Ollama stream aborted')) }
        return
      }
      yield { type: 'error', error: toApiError(err) }
    }
  }
}
