import { Box, Text } from 'ink'
import { useMemo, useState } from 'react'
import { colors } from '../../theme.js'
import type { Message } from '../../types.js'
import { buildTranscriptReaderRows, type TranscriptReaderRow } from '../../utils/transcript.js'
import { conversationPresentation } from '../runtime/conversation-presentation.js'
import { ClickTarget } from '../runtime/inline-pointer.js'

interface TranscriptView {
  rows: TranscriptReaderRow[]
  first: number
  end: number
  total: number
}

interface BrowsePosition {
  scope: string
  snapshot: Message[]
  width: number
  rows: TranscriptReaderRow[]
  end: number
}

export function useTranscriptHistory(messages: Message[], scope: string, width: number, height: number) {
  const [position, setPosition] = useState<BrowsePosition | null>(null)
  const current = position?.scope === scope ? position : null
  const rows = useMemo(() => {
    if (!current) return []
    return current.width === width ? current.rows : buildTranscriptReaderRows(current.snapshot, width)
  }, [current, width])
  const pageSize = Math.max(1, height - 1)
  const end = Math.min(rows.length, Math.max(pageSize, current?.end ?? 0))
  const first = Math.max(0, end - pageSize)

  function move(delta: number): void {
    if (height < 2) return
    setPosition(previous => {
      if (previous?.scope === scope) {
        const lines = previous.width === width
          ? previous.rows
          : buildTranscriptReaderRows(previous.snapshot, width)
        const next = Math.min(lines.length, Math.max(pageSize, previous.end) + delta)
        if (delta > 0 && next >= lines.length) return null
        return { ...previous, width, rows: lines, end: Math.min(lines.length, Math.max(pageSize, next)) }
      }
      if (delta > 0) return null
      const snapshot = conversationPresentation(messages, false).filter(message => message.variant !== 'thinking')
      if (!snapshot.length) return null
      const lines = buildTranscriptReaderRows(snapshot, width)
      return { scope, snapshot, width, rows: lines, end: Math.min(lines.length, Math.max(pageSize, lines.length + delta)) }
    })
  }

  return {
    view: current && height >= 2 ? { rows: rows.slice(first, end), first, end, total: rows.length } : null,
    move,
    pageSize,
    close: () => setPosition(null),
  }
}

export function TranscriptHistory({ view, onLatest }: {
  view: TranscriptView
  onLatest?(): void
}) {
  return (
    <Box flexDirection="column">
      <ClickTarget onClick={onLatest}>
        <Text color={colors.info} wrap="truncate-end">
          History {view.first + 1}–{view.end}/{view.total} · {onLatest ? 'Esc / click here' : 'Esc'} for latest
        </Text>
      </ClickTarget>
      {view.rows.map(row => (
        <Text key={row.key} color={colors[row.tone]} bold={row.tone === 'primary'} wrap="truncate-end">
          {row.text || ' '}
        </Text>
      ))}
    </Box>
  )
}
