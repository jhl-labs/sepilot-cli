import type { DaemonMemoryEntry, DaemonMemorySemanticStatus } from '@sepilotd/api-client'
import { Box, Text, useInput } from 'ink'
import { useState } from 'react'
import { ControlSafeTextInput } from '../../components/ControlSafeTextInput.js'
import { colors } from '../../theme.js'
import { compactMemoryContent, formatMemoryScore } from '../../utils/memory.js'

export interface MemorySearchDialogProps {
  initialQuery: string
  width: number
  status: DaemonMemorySemanticStatus | null
  results: DaemonMemoryEntry[]
  loading: boolean
  error: string | null
  onSearch(query: string): void
  onDelete?(entry: DaemonMemoryEntry): void
  onClose(): void
}

const VISIBLE_RESULTS = 10

export function MemorySearchDialog({
  initialQuery,
  width,
  status,
  results,
  loading,
  error,
  onSearch,
  onDelete,
  onClose,
}: MemorySearchDialogProps) {
  const [query, setQuery] = useState(initialQuery)
  const [listFocused, setListFocused] = useState(false)
  const [selected, setSelected] = useState(0)
  const [pendingDelete, setPendingDelete] = useState<DaemonMemoryEntry | null>(null)
  const visible = results.slice(0, VISIBLE_RESULTS)
  const selectedIndex = Math.min(selected, Math.max(0, visible.length - 1))
  const listActive = listFocused && visible.length > 0

  useInput((input, key) => {
    if (pendingDelete) {
      if (input.toLowerCase() === 'y' && onDelete) onDelete(pendingDelete)
      setPendingDelete(null)
      return
    }
    if (key.escape) {
      onClose()
      return
    }
    if (key.tab && visible.length > 0 && onDelete) {
      setListFocused((value) => !value)
      return
    }
    if (!listActive) return
    if (key.upArrow) setSelected(Math.max(0, selectedIndex - 1))
    else if (key.downArrow) setSelected(Math.min(visible.length - 1, selectedIndex + 1))
    else if (input.toLowerCase() === 'd') {
      const entry = visible[selectedIndex]
      if (entry && entry.writable !== false) setPendingDelete(entry)
    }
  })
  const selectedReadOnly = listActive && visible[selectedIndex]?.writable === false

  const hint = pendingDelete
    ? 'y delete · any other key keeps it'
    : selectedReadOnly
      ? 'another scope: read-only here · ↑↓ select · tab query · esc close'
      : listActive
      ? '↑↓ select · d delete · tab query · esc close'
      : `enter search${onDelete && visible.length > 0 ? ' · tab results' : ''} · esc close`

  return (
    <Box flexDirection="column" width={width} borderStyle="round" borderColor={colors.info} paddingX={1}>
      <Text color={colors.info} bold>Memory Search</Text>
      <Text color={colors.dimText}>
        {status ? `semantic ${status.status}${status.configuredProviderId && status.configuredModel ? ` · ${status.configuredProviderId}/${status.configuredModel}` : ''}` : 'semantic status unavailable'}
      </Text>
      <Box>
        <Text color={colors.dimText}>query </Text>
        <ControlSafeTextInput
          value={query}
          onChange={setQuery}
          onSubmit={(value) => { if (value.trim()) onSearch(value.trim()) }}
          placeholder="search durable memory…"
          focus={!loading && !listActive && !pendingDelete}
        />
      </Box>
      {loading ? <Text color={colors.dimText}>Searching…</Text> : null}
      {error ? <Text color={colors.error}>{error}</Text> : null}
      {!loading && !error && results.length === 0 ? <Text color={colors.dimText}>Enter a query to search memory.</Text> : null}
      {!loading && !error ? visible.map((entry, index) => (
        <Text key={entry.id} wrap="truncate-end">
          <Text color={colors.info}>{listActive && index === selectedIndex ? '› ' : '  '}</Text>
          <Text color={colors.info}>{formatMemoryScore(entry.score)}</Text>
          <Text color={colors.dimText}>{` · ${entry.source} · `}</Text>
          <Text>{compactMemoryContent(entry.content, 80)}</Text>
        </Text>
      )) : null}
      {pendingDelete ? (
        <Text color={colors.warning} wrap="truncate-end">
          {`Delete "${compactMemoryContent(pendingDelete.content, 60)}"? This cannot be undone.`}
        </Text>
      ) : null}
      <Text color={colors.dimText}>{hint}</Text>
    </Box>
  )
}
