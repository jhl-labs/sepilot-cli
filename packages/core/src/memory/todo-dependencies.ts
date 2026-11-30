import type { TodoItem } from './types.js'

const isClosed = (item: Pick<TodoItem, 'status'>) => item.status === 'completed' || item.status === 'cancelled'

export function openTodoBlockers<T extends Pick<TodoItem, 'id' | 'status'>>(
  item: Pick<TodoItem, 'blockedBy'>,
  items: readonly T[],
): T[] {
  const byId = new Map(items.map((candidate) => [candidate.id, candidate]))
  return (item.blockedBy ?? [])
    .map((id) => byId.get(id))
    .filter((blocker): blocker is T => blocker !== undefined && !isClosed(blocker))
}
