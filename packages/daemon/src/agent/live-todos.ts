import { openTodoBlockers, type TodoItem } from '@sepilotd/core'

export const MAX_LIVE_TODO_ITEMS = 20
const MAX_LIVE_TODO_TEXT = 120
const MAX_LIVE_TODO_WAITING_ON = 5

export interface LiveTodoSnapshot {
  content: string
  status: string
  owner?: string
  waitingOn?: string[]
}

export function truncateLiveTodoText(text: string): string {
  const normalized = text.trim().replace(/\s+/g, ' ')
  return normalized.length > MAX_LIVE_TODO_TEXT ? `${normalized.slice(0, MAX_LIVE_TODO_TEXT - 1)}…` : normalized
}

export function liveTodoSnapshots(todos: TodoItem[]): LiveTodoSnapshot[] {
  return todos.slice(0, MAX_LIVE_TODO_ITEMS).map((todo) => {
    const waitingOn = openTodoBlockers(todo, todos)
      .slice(0, MAX_LIVE_TODO_WAITING_ON)
      .map((blocker) => truncateLiveTodoText(blocker.content))
    return {
      content: truncateLiveTodoText(todo.content),
      status: todo.status,
      ...(todo.owner ? { owner: todo.owner } : {}),
      ...(waitingOn.length > 0 ? { waitingOn } : {}),
    }
  })
}
