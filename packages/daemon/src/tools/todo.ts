import { randomUUID } from 'node:crypto'
import { openTodoBlockers, type TodoItem, type TodoListEvent } from '@sepilotd/core'
import type { ToolDefinitionRuntime, ToolResult, ToolExecutionContext } from './registry.js'
import { hashProjectPath } from '../memory/scope.js'
import type { TaskBoardStore } from '../memory/task-board.js'

export interface TodoToolDeps {
  appendEvent: (sessionId: string, event: TodoListEvent) => Promise<void>
  taskBoard?: TaskBoardStore
}

const TODO_STATUSES = new Set<string>([
  'pending',
  'in_progress',
  'completed',
  'blocked',
  'cancelled',
])
const CLOSED_TODO_STATUSES = new Set<TodoItem['status']>(['completed', 'cancelled'])

export function parseTodoItems(value: unknown): TodoItem[] | null {
  if (!Array.isArray(value)) return null
  const items: TodoItem[] = []
  for (const entry of value) {
    if (typeof entry !== 'object' || entry === null) return null
    const record = entry as Record<string, unknown>
    const id = typeof record.id === 'string' ? record.id.trim() : ''
    const contentValue =
      record.content ?? record.title ?? record.text ?? record.task ?? record.description
    const status = record.status
    if (!id || typeof contentValue !== 'string' || !contentValue.trim()) return null
    if (typeof status !== 'string' || !TODO_STATUSES.has(status)) return null
    const owner = typeof record.owner === 'string' ? record.owner.trim().slice(0, MAX_OWNER_LENGTH) : ''
    const blockedByValue = typeof record.blockedBy === 'string' ? [record.blockedBy] : record.blockedBy
    if (blockedByValue !== undefined && !Array.isArray(blockedByValue)) return null
    const blockedBy = [...new Set((blockedByValue ?? [])
      .filter((value): value is string => typeof value === 'string')
      .map((value) => value.trim())
      .filter(Boolean))]
    items.push({
      id,
      content: contentValue.trim(),
      status: status as TodoItem['status'],
      ...(owner ? { owner } : {}),
      ...(blockedBy.length > 0 ? { blockedBy } : {}),
    })
  }
  return items
}

const MAX_OWNER_LENGTH = 64

function openBlockers(item: TodoItem, byId: Map<string, TodoItem>): string[] {
  return openTodoBlockers(item, [...byId.values()]).map((blocker) => blocker.id)
}

export function validateTodoDependencies(items: TodoItem[]): string | null {
  if (!items.some((item) => item.blockedBy?.length)) return null
  const byId = new Map<string, TodoItem>()
  for (const item of items) {
    if (byId.has(item.id)) return `duplicate id "${item.id}"; ids must be unique when blockedBy is used`
    byId.set(item.id, item)
  }
  for (const item of items) {
    for (const blocker of item.blockedBy ?? []) {
      if (blocker === item.id) return `"${item.id}" cannot be blocked by itself`
      if (!byId.has(blocker)) return `"${item.id}" is blocked by "${blocker}", which is not in the list`
    }
  }
  const state = new Map<string, 'visiting' | 'done'>()
  const visit = (id: string, path: string[]): string | null => {
    if (state.get(id) === 'done') return null
    if (state.get(id) === 'visiting') return `dependency cycle: ${[...path.slice(path.indexOf(id)), id].join(' -> ')}`
    state.set(id, 'visiting')
    for (const blocker of byId.get(id)?.blockedBy ?? []) {
      const cycle = visit(blocker, [...path, id])
      if (cycle) return cycle
    }
    state.set(id, 'done')
    return null
  }
  for (const item of items) {
    const cycle = visit(item.id, [])
    if (cycle) return cycle
  }
  for (const item of items) {
    if (item.status !== 'in_progress' && item.status !== 'completed') continue
    const open = openBlockers(item, byId)
    if (open.length > 0) return `"${item.id}" is ${item.status} but still waits on ${open.map((id) => `"${id}"`).join(', ')}; finish or cancel those first, or drop them from blockedBy`
  }
  return null
}

export function describeTodoItems(list: TodoItem[], shown: TodoItem[] = list): string[] {
  const byId = new Map(list.map((item) => [item.id, item]))
  const withIds = list.some((item) => item.blockedBy?.length)
  return shown.map((item) => describeItem(item, byId, withIds))
}

function describeItem(item: TodoItem, byId: Map<string, TodoItem>, withId = false): string {
  const notes = [
    ...(item.owner ? [`owner: ${item.owner}`] : []),
    ...(() => {
      const open = openBlockers(item, byId)
      return open.length > 0 ? [`waiting on: ${open.join(', ')}`] : []
    })(),
  ]
  return `- [${item.status}] ${withId ? `${item.id}: ` : ''}${item.content}${notes.length > 0 ? ` (${notes.join('; ')})` : ''}`
}

function formatTodoOutput(items: TodoItem[]): string {
  const incomplete = items.filter((item) => !CLOSED_TODO_STATUSES.has(item.status))
  const lines = [`todo list updated (${items.length} item(s))`]
  if (incomplete.length === 0) {
    lines.push(
      items.every((item) => item.status === 'completed')
        ? '[todo-list] all items completed'
        : '[todo-list] all items closed',
    )
    return lines.join('\n')
  }

  const byId = new Map(items.map((item) => [item.id, item]))
  lines.push('[todo-list]', 'incomplete:')
  lines.push(...describeTodoItems(items, incomplete.slice(0, 8)))
  if (incomplete.length > 8) {
    lines.push(`- ... ${incomplete.length - 8} more incomplete item(s)`)
  }
  if (items.some((item) => item.blockedBy?.length)) {
    const ready = incomplete.filter((item) => item.status === 'pending' && openBlockers(item, byId).length === 0)
    if (ready.length > 0) lines.push(`ready to start: ${ready.map((item) => item.id).join(', ')}`)
  }
  lines.push('[/todo-list]')
  return lines.join('\n')
}

export function createTodoWriteTool(deps: TodoToolDeps): ToolDefinitionRuntime {
  return {
    name: 'todowrite',
    description:
      'Replace the current session todo list. Use this to plan and mark progress. ' +
      'Items are {id, content, status} where status is pending | in_progress | completed | blocked | cancelled. ' +
      'Optional owner names who works on an item; optional blockedBy lists ids that must be completed or cancelled before it can start.',
    resumeSafety: 'replay-safe',
    scheduling: { mode: 'parallel-safe', resource: 'todo-list' },
    inputSchema: {
      type: 'object',
      properties: {
        items: {
          type: 'array',
          items: {
            type: 'object',
            properties: {
              id: { type: 'string' },
              content: { type: 'string' },
              title: { type: 'string', description: 'Accepted alias for content when a model emits title instead of content.' },
              text: { type: 'string', description: 'Accepted alias for content.' },
              task: { type: 'string', description: 'Accepted alias for content.' },
              status: {
                type: 'string',
                enum: ['pending', 'in_progress', 'completed', 'blocked', 'cancelled'],
              },
              owner: { type: 'string', description: 'Who works on this item (agent, subagent or person).' },
              blockedBy: { type: 'array', items: { type: 'string' }, description: 'Ids of items in this list that must be completed or cancelled first.' },
            },
            required: ['id', 'status'],
          },
        },
      },
      required: ['items'],
    },
    async execute(input, ctx?: ToolExecutionContext): Promise<ToolResult> {
      const start = Date.now()
      const items = input.items
      if (!Array.isArray(items)) {
        return {
          output: 'items must be an array',
          status: 'error',
          durationMs: Date.now() - start,
        }
      }
      if (!ctx?.sessionId) {
        return {
          output: 'no session context',
          status: 'error',
          durationMs: Date.now() - start,
        }
      }
      const parsed = parseTodoItems(items)
      if (!parsed) {
        return {
          output: 'items must be an array of {id, content, status}; allowed statuses are pending, in_progress, completed, blocked, cancelled; title/text/task are accepted aliases for content',
          status: 'error',
          durationMs: Date.now() - start,
        }
      }
      const dependencyProblem = validateTodoDependencies(parsed)
      if (dependencyProblem) {
        return {
          output: `todo list not updated: ${dependencyProblem}`,
          status: 'error',
          durationMs: Date.now() - start,
        }
      }
      const event: TodoListEvent = {
        id: randomUUID(),
        timestamp: new Date().toISOString(),
        type: 'todo_list',
        items: parsed,
      }
      await deps.appendEvent(ctx.sessionId, event)
      if (deps.taskBoard && ctx.cwd) {
        try {
          await deps.taskBoard.upsertTasks(hashProjectPath(ctx.cwd), event.items)
        } catch {
        }
      }
      return {
        output: formatTodoOutput(event.items),
        status: 'success',
        durationMs: Date.now() - start,
      }
    },
  }
}
