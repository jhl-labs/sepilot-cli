import { isAbsolute } from 'node:path'
import type { FastifyInstance } from 'fastify'
import { z } from 'zod'
import '../fastify-types.js'
import { openApiComponentsFromZod } from '../openapi-zod.js'
import {
  openApiJsonResponseRef,
  type OpenApiComponentOverrides,
  type OpenApiOverrideMap,
} from '../openapi.js'
import {
  resolveCommand,
  type UserCommandSpec,
} from '../../agent/user-commands/loader.js'
import { zodRequestValidation } from './utils.js'

const idParamsSchema = z.object({ id: z.string().min(1) })

const absolutePath = z.string().trim().min(1).max(4096).refine(isAbsolute, 'must be an absolute path')

const customCommandQuerySchema = z.object({
  cwd: absolutePath.optional(),
  workspaceRoot: absolutePath.optional(),
}).strict()

const customCommandSummarySchema = z.object({
  id: z.string(),
  description: z.string().optional(),
  argumentHint: z.string().optional(),
  agent: z.string().optional(),
  model: z.string().optional(),
  scope: z.enum(['project', 'global']),
})

const commandSummarySchema = z.object({
  id: z.string(),
  name: z.string(),
  description: z.string(),
  args: z.enum(['none', 'optional', 'required']),
  agent: z.string().optional(),
  model: z.string().optional(),
})

const userCommandRequestSchema = z.object({
  id: z.string().regex(/^[a-z0-9][a-z0-9-_]*$/i),
  name: z.string().min(1).optional(),
  description: z.string().min(1),
  args: z.enum(['none', 'optional', 'required']).optional(),
  agent: z.string().min(1).optional(),
  model: z.string().min(1).optional(),
  body: z.string().min(1),
})

const resolveRequestSchema = z.object({
  args: z.string().optional(),
})

const resolveResponseSchema = z.object({
  id: z.string(),
  prompt: z.string(),
  agent: z.string().optional(),
  model: z.string().optional(),
})

export const commandOpenApiComponents: OpenApiComponentOverrides = openApiComponentsFromZod({
  schemas: {
    UserCommandSummary: commandSummarySchema,
    CustomCommandSummary: customCommandSummarySchema,
    CustomCommandListResponse: z.object({ data: z.array(customCommandSummarySchema) }),
    UserCommandListResponse: z.object({ data: z.array(commandSummarySchema) }),
    UserCommandRequest: userCommandRequestSchema,
    UserCommandResolveRequest: resolveRequestSchema,
    UserCommandResolveResponse: resolveResponseSchema,
  },
})

export const commandOpenApiOverrides: OpenApiOverrideMap = {
  '/api/v1/commands': {
    get: {
      summary: 'List custom commands',
      tags: ['Commands'],
      responses: { 200: openApiJsonResponseRef('UserCommandListResponse') },
    },
    post: {
      summary: 'Create or replace a custom command',
      tags: ['Commands'],
      requestBody: {
        content: {
          'application/json': { schema: { $ref: '#/components/schemas/UserCommandRequest' } },
        },
      },
      responses: { 200: openApiJsonResponseRef('UserCommandSummary') },
    },
  },
  '/api/v1/commands/custom': {
    get: {
      summary: 'List markdown slash commands visible from a working directory',
      description: 'Project (.sepilotd/.claude/... commands) and user-level definitions the chat '
        + 'routes expand for that cwd. Templates are not returned.',
      tags: ['Commands'],
      parameters: [
        { in: 'query', name: 'cwd', required: false, schema: { type: 'string' } },
        { in: 'query', name: 'workspaceRoot', required: false, schema: { type: 'string' } },
      ],
      responses: { 200: openApiJsonResponseRef('CustomCommandListResponse') },
    },
  },
  '/api/v1/commands/{id}': {
    delete: {
      summary: 'Delete a custom command',
      tags: ['Commands'],
      parameters: [{ in: 'path', name: 'id', required: true, schema: { type: 'string' } }],
      responses: { 204: { description: 'Command removed' } },
    },
  },
  '/api/v1/commands/{id}/resolve': {
    post: {
      summary: 'Resolve a command into a chat prompt with substituted args',
      tags: ['Commands'],
      parameters: [{ in: 'path', name: 'id', required: true, schema: { type: 'string' } }],
      requestBody: {
        content: {
          'application/json': { schema: { $ref: '#/components/schemas/UserCommandResolveRequest' } },
        },
      },
      responses: { 200: openApiJsonResponseRef('UserCommandResolveResponse') },
    },
  },
}

function summarize(spec: UserCommandSpec) {
  return {
    id: spec.id,
    name: spec.name,
    description: spec.description,
    args: spec.args,
    agent: spec.agent,
    model: spec.model,
  }
}

export async function commandRoutes(app: FastifyInstance) {
  app.get('/commands', async (_request, reply) => {
    const runtime = app.runtime
    if (!runtime?.userCommandStore) {
      reply.code(503)
      return { error: 'user command store not available' }
    }
    return { data: runtime.userCommandStore.list().map((r) => summarize(r.spec)) }
  })

  app.get('/commands/custom', async (request, reply) => {
    const runtime = app.runtime
    if (request.authContext?.kind === 'extension') {
      reply.code(403)
      return { error: { code: 'CUSTOM_COMMANDS_ADMIN_DENIED', message: 'Listing custom commands requires the daemon master token.' } }
    }
    if (!runtime?.customDefs) {
      reply.code(503)
      return { error: { code: 'SERVICE_UNAVAILABLE', message: 'custom command discovery not available' } }
    }
    const parsed = customCommandQuerySchema.safeParse(request.query ?? {})
    if (!parsed.success) {
      reply.code(400)
      return { error: { code: 'INVALID_REQUEST', message: 'Invalid custom command query' } }
    }
    const { cwd, workspaceRoot } = parsed.data
    const commands = await runtime.customDefs.commandsForCwd(cwd, workspaceRoot)
    const markdownIds = new Set(commands.map((command) => command.id))
    const stored = (runtime.userCommandStore?.list() ?? [])
      .filter((record) => !markdownIds.has(record.id))
      .map(({ spec }) => ({
        id: spec.id,
        ...(spec.description ? { description: spec.description } : {}),
        ...(spec.agent ? { agent: spec.agent } : {}),
        ...(spec.model ? { model: spec.model } : {}),
        scope: 'global' as const,
      }))
    return {
      data: [
        ...commands.map((command) => ({
          id: command.id,
          ...(command.description ? { description: command.description } : {}),
          ...(command.argumentHint ? { argumentHint: command.argumentHint } : {}),
          ...(command.agent ? { agent: command.agent } : {}),
          ...(command.model ? { model: command.model } : {}),
          scope: runtime.customDefs.isGlobalSource(command.source) ? 'global' as const : 'project' as const,
        })),
        ...stored,
      ].sort((left, right) => left.id.localeCompare(right.id)),
    }
  })

  app.post('/commands', async (request, reply) => {
    const runtime = app.runtime
    if (!runtime?.userCommandStore) {
      reply.code(503)
      return { error: 'user command store not available' }
    }
    const parsed = userCommandRequestSchema.safeParse(request.body)
    if (!parsed.success) {
      reply.code(400)
      return { error: 'invalid command payload', details: parsed.error.flatten() }
    }
    const body = parsed.data
    const spec: UserCommandSpec = {
      id: body.id,
      name: body.name ?? body.id,
      description: body.description,
      args: body.args ?? 'optional',
      agent: body.agent,
      model: body.model,
      body: body.body,
    }
    const record = await runtime.userCommandStore.writeCommand(spec)
    return { data: summarize(record.spec) }
  })

  app.delete<{ Params: { id: string } }>('/commands/:id', {
    preValidation: zodRequestValidation({
      params: { schema: idParamsSchema, message: 'Invalid command id' },
    }),
  }, async (request, reply) => {
    const runtime = app.runtime
    if (!runtime?.userCommandStore) {
      reply.code(503)
      return { error: 'user command store not available' }
    }
    const params = request.params
    const removed = await runtime.userCommandStore.deleteCommand(params.id)
    if (!removed) {
      reply.code(404)
      return { error: 'command not found' }
    }
    reply.code(204)
    return null
  })

  app.post<{ Params: { id: string } }>('/commands/:id/resolve', {
    preValidation: zodRequestValidation({
      params: { schema: idParamsSchema, message: 'Invalid command id' },
    }),
  }, async (request, reply) => {
    const runtime = app.runtime
    if (!runtime?.userCommandStore) {
      reply.code(503)
      return { error: 'user command store not available' }
    }
    const parsed = resolveRequestSchema.safeParse(request.body ?? {})
    if (!parsed.success) {
      reply.code(400)
      return { error: 'invalid resolve payload', details: parsed.error.flatten() }
    }
    const params = request.params
    const record = runtime.userCommandStore.get(params.id)
    if (!record) {
      reply.code(404)
      return { error: 'command not found' }
    }
    try {
      const resolved = resolveCommand(record.spec, parsed.data.args ?? '')
      return { data: resolved }
    } catch (err) {
      reply.code(400)
      return { error: (err as Error).message }
    }
  })
}
