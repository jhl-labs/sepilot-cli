import chalk from 'chalk'
import { DaemonClient } from '../client/http.js'
import { output, getOutputFormat, exitWithError } from '../output/formatter.js'
import { detectCliLocale } from '../utils/locale.js'
import { findMatchSnippet } from '../utils/match-snippet.js'
import { formatLocalDateTime } from '../utils/local-time.js'
import { friendlyErrorMessage, isDaemonUnreachable } from '../utils/error-message.js'

const HISTORY_COPY = {
  en: {
    noMatch: 'No matching sessions found.',
    foundPrefix: (count: number, query: string) => `Found ${count} sessions matching "${query}":\n`,
    untitled: '(untitled)',
    msgsSuffix: (n: number) => `${n} msgs`,
    andMore: (count: number) => `\n  ... and ${count} more. Use --limit to show more.`,
    cannotConnect: 'Cannot connect to sepilotd. Is the daemon running? Start with: sepilot start',
  },
  ko: {
    noMatch: '일치하는 세션을 찾을 수 없습니다.',
    foundPrefix: (count: number, query: string) => `"${query}"에 일치하는 세션 ${count}개 발견:\n`,
    untitled: '(제목 없음)',
    msgsSuffix: (n: number) => `메시지 ${n}개`,
    andMore: (count: number) => `\n  ... 그리고 ${count}개 더. 더 표시하려면 --limit을 사용하세요.`,
    cannotConnect: 'sepilotd에 연결할 수 없습니다. daemon이 실행 중인가요? 시작: sepilot start',
  },
} as const

export async function historyCommand(query: string, options: { url?: string; limit?: string }) {
  const copy = HISTORY_COPY[detectCliLocale()] ?? HISTORY_COPY.en
  const client = new DaemonClient(options.url)

  const limit = Number.parseInt(options.limit ?? '20', 10)
  if (!Number.isInteger(limit) || limit < 1) exitWithError(`--limit must be a positive integer (got: ${options.limit})`)

  try {
    const sessions = await client.sessions(query, { perPage: limit })

    if (getOutputFormat() === 'json') {
      output(sessions)
      return
    }

    if (!sessions.items?.length) {
      console.log(chalk.gray(copy.noMatch))
      return
    }

    const items = sessions.items.slice(0, limit)
    const snippets = await Promise.all(items.map(async (session) => {
      try {
        return findMatchSnippet((await client.session(session.id)).events ?? [], query)
      } catch {
        return null
      }
    }))

    console.log(chalk.gray(copy.foundPrefix(sessions.totalCount, query)))

    for (const [index, s] of items.entries()) {
      const ts = formatLocalDateTime(s.updatedAt)
      const id = s.id.length > 18 ? `${s.id.slice(0, 17)}…` : s.id.padEnd(18)
      console.log(`  ${chalk.cyan(id)}  ${chalk.gray(ts)}  ${s.title ?? copy.untitled}`)
      console.log(chalk.gray(`                                      ${s.provider}/${s.model} · ${copy.msgsSuffix(s.messageCount)} · ${s.status}`))
      const snippet = snippets[index]
      if (snippet) console.log(`                                      ${chalk.gray(`${snippet.role}:`)} ${highlightMatch(snippet.text, query)}`)
    }

    if (sessions.totalCount > limit) {
      console.log(chalk.gray(copy.andMore(sessions.totalCount - limit)))
    }
  } catch (err) {
    exitWithError(isDaemonUnreachable(err) ? copy.cannotConnect : friendlyErrorMessage(err))
  }
}

function highlightMatch(text: string, query: string): string {
  const at = text.toLocaleLowerCase().indexOf(query.trim().toLocaleLowerCase())
  if (at < 0) return text
  const end = at + query.trim().length
  return `${text.slice(0, at)}${chalk.bold.yellow(text.slice(at, end))}${text.slice(end)}`
}
