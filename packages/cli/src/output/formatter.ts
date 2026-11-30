import chalk from 'chalk'

export type OutputFormat = 'text' | 'json' | 'stream-json'

let format: OutputFormat = 'text'
export function writeOutputText(value: string): void {
  process.stdout.write(value.endsWith('\n') ? value : `${value}\n`)
}

export function setOutputFormat(f: OutputFormat): void {
  format = f
}

export function getOutputFormat(): OutputFormat {
  return format
}

export function structuredText(data: unknown): string | null {
  if (format === 'json') return JSON.stringify(data, null, 2)
  if (format === 'stream-json') return JSON.stringify(data)
  return null
}

export function output<T>(data: T, textFormatter?: (data: T) => string): void {
  const structured = structuredText(data)
  if (structured !== null) {
    writeOutputText(structured)
  } else if (textFormatter) {
    console.log(textFormatter(data))
  } else {
    console.log(data)
  }
}

export function outputError<T>(data: T, textFormatter: (data: T) => string): void {
  const structured = structuredText(data)
  if (structured !== null) {
    writeOutputText(structured)
  } else {
    console.error(textFormatter(data))
  }
}

export function exitWithError(message: string): never {
  if (format === 'json') writeOutputText(JSON.stringify({ ok: false, error: message }, null, 2))
  else console.error(chalk.red(message))
  process.exit(1)
}
