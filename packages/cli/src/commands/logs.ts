import { join } from 'node:path'
import chalk from 'chalk'
import { exitWithError, output, getOutputFormat } from '../output/formatter.js'
import { readAppendedLines, readTailLines } from '../utils/read-tail.js'
import { detectCliLocale } from '../utils/locale.js'
import { resolveSepilotdDataDir } from '@sepilotd/api-client/node'

const LOGS_COPY = {
  en: {
    lastEntriesPrefix: (count: number, type: string) => `Last ${count} entries from ${type} log:\n`,
    logNotFound: (path: string) => `Log file not found: ${path}`,
    initHint: 'Run "sepilot init" to initialize, then start the daemon.',
  },
  ko: {
    lastEntriesPrefix: (count: number, type: string) => `${type} 로그의 마지막 항목 ${count}개:\n`,
    logNotFound: (path: string) => `로그 파일을 찾을 수 없습니다: ${path}`,
    initHint: '초기화하려면 "sepilot init"을 실행한 후 daemon을 시작하세요.',
  },
} as const

const LOG_FILES = {
  audit: ['security', 'audit.log'],
  daemon: ['logs', 'daemon.log'],
} as const
type LogType = keyof typeof LOG_FILES
const FOLLOW_POLL_MS = 500

export async function logsCommand(options: { lines?: string; type?: string; follow?: boolean }) {
  const copy = LOGS_COPY[detectCliLocale()] ?? LOGS_COPY.en
  const dataDir = resolveSepilotdDataDir()
  const maxLines = Number(options.lines ?? '50')
  if (!Number.isInteger(maxLines) || maxLines < 1) exitWithError(`--lines must be a positive integer (got: ${options.lines})`)
  const logType = options.type ?? 'audit'
  if (!(logType in LOG_FILES)) exitWithError(`--type must be one of ${Object.keys(LOG_FILES).join(', ')} (got: ${logType})`)
  const logPath = join(dataDir, ...LOG_FILES[logType as LogType])

  let tail: { lines: string[]; size: number }
  try {
    tail = await readTailLines(logPath, maxLines)
  } catch {
    console.error(chalk.red(copy.logNotFound(logPath)))
    console.error(chalk.gray(copy.initHint))
    process.exitCode = 1
    return
  }

  const json = getOutputFormat() === 'json'
  if (json && !options.follow) {
    output(tail.lines.map(parseLogLine))
    return
  }
  if (!json) console.log(chalk.gray(copy.lastEntriesPrefix(tail.lines.length, logType)))
  const print = (line: string) => json ? console.log(JSON.stringify(parseLogLine(line))) : printLogLine(line)
  tail.lines.forEach(print)
  if (!options.follow) return

  let offset = tail.size
  await new Promise<void>((done) => {
    const timer = setInterval(() => {
      void readAppendedLines(logPath, offset).then((appended) => {
        offset = appended.offset
        appended.lines.forEach(print)
      }, () => undefined)
    }, FOLLOW_POLL_MS)
    process.once('SIGINT', () => {
      clearInterval(timer)
      done()
    })
  })
}

function parseLogLine(line: string): unknown {
  try {
    return JSON.parse(line)
  } catch {
    return { raw: line }
  }
}

function printLogLine(line: string): void {
  try {
    const entry = JSON.parse(line)
    const ts = entry.timestamp ?? entry.ts ?? ''
    const event = entry.event ?? ''
    const severity = /error|violation|denied|rejected|failed/i.test(event)
      ? chalk.red
      : /warn|throttle/i.test(event)
        ? chalk.yellow
        : chalk.gray
    console.log(`${chalk.gray(ts)} ${severity(event.padEnd(30))} ${entry.tool ?? entry.channel ?? ''}`)
  } catch {
    console.log(chalk.gray(line))
  }
}
