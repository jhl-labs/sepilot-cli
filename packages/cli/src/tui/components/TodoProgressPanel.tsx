import { Box, Text } from 'ink'

export interface TodoProgressItem {
  content: string
  status: string
  owner?: string
  waitingOn?: string[]
}

export function todoProgressNotes(todo: TodoProgressItem): string {
  return [
    ...(todo.owner ? [`owner: ${todo.owner}`] : []),
    ...(todo.waitingOn?.length ? [`waiting on: ${todo.waitingOn.join(', ')}`] : []),
  ].join('; ')
}

interface TodoProgressPanelProps {
  todos: TodoProgressItem[]
  maxRows?: number
}

const STATUS_GLYPH: Record<string, string> = {
  pending: '○',
  in_progress: '◐',
  completed: '●',
  blocked: '⊗',
  cancelled: '⊘',
}

const STATUS_COLOR: Record<string, string> = {
  pending: 'gray',
  in_progress: 'cyan',
  completed: 'green',
  blocked: 'red',
  cancelled: 'yellow',
}

export function TodoProgressPanel({ todos, maxRows = 8 }: TodoProgressPanelProps) {
  if (todos.length === 0) {
    return null
  }
  const visible = todos.slice(0, maxRows)
  const overflow = todos.length - visible.length
  const done = todos.filter((todo) => todo.status === 'completed').length
  return (
    <Box
      flexDirection="column"
      borderStyle="round"
      borderColor="cyan"
      paddingX={1}
      width="100%"
      minWidth={0}
    >
      <Text color="cyan" bold>
        Todo {done}/{todos.length}
      </Text>
      {visible.map((todo, index) => {
        const notes = todoProgressNotes(todo)
        return (
        <Text key={`${index}-${todo.content}`} wrap="truncate-end">
          <Text color={STATUS_COLOR[todo.status] ?? 'white'}>
            {STATUS_GLYPH[todo.status] ?? '·'}
          </Text>
          <Text
            color={todo.status === 'in_progress' ? 'cyan' : todo.status === 'completed' ? 'gray' : 'white'}
            dimColor={todo.status === 'completed'}
          >
            {' '}
            {todo.content}
          </Text>
          {notes ? <Text dimColor>{` (${notes})`}</Text> : null}
        </Text>
        )
      })}
      {overflow > 0 && <Text dimColor>(+{overflow} more)</Text>}
    </Box>
  )
}
