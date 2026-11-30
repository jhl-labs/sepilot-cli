export interface HistorySearchState {
  query: string
  index: number | null
  draft: string
  failing: boolean
}

function findBackward(history: readonly string[], query: string, from: number): number | null {
  const needle = query.toLocaleLowerCase()
  for (let index = Math.min(from, history.length - 1); index >= 0; index -= 1) {
    if (history[index]!.toLocaleLowerCase().includes(needle)) return index
  }
  return null
}

export function startHistorySearch(draft: string): HistorySearchState {
  return { query: '', index: null, draft, failing: false }
}

export function updateHistorySearchQuery(state: HistorySearchState, history: readonly string[], query: string): HistorySearchState {
  if (!query) return { ...state, query, index: null, failing: false }
  const index = findBackward(history, query, history.length - 1)
  return index === null ? { ...state, query, failing: true } : { ...state, query, index, failing: false }
}

export function olderHistoryMatch(state: HistorySearchState, history: readonly string[]): HistorySearchState {
  if (!state.query) {
    const from = (state.index ?? history.length) - 1
    return from >= 0 ? { ...state, index: from, failing: false } : { ...state, failing: true }
  }
  const index = findBackward(history, state.query, (state.index ?? history.length) - 1)
  return index === null ? { ...state, failing: true } : { ...state, index, failing: false }
}

export function historySearchMatch(state: HistorySearchState, history: readonly string[]): string | null {
  return state.index === null ? null : history[state.index] ?? null
}

export function historySearchLabel(state: HistorySearchState, locale: 'en' | 'ko' = 'en'): string {
  const prefix = state.failing
    ? (locale === 'ko' ? '기록 검색 (없음)' : 'failing reverse-i-search')
    : (locale === 'ko' ? '기록 검색' : 'reverse-i-search')
  const keys = locale === 'ko' ? 'Ctrl+R 이전 · Enter 선택 · Esc 취소' : 'Ctrl+R older · Enter use · Esc cancel'
  return `(${prefix}) '${state.query}' · ${keys}`
}
