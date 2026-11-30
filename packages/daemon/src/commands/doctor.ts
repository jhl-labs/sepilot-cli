import { buildDoctorReport } from '../diagnostics/doctor.js'

export async function doctorCommand(options?: { dataDir?: string; json?: boolean }): Promise<void> {
  const report = await buildDoctorReport({ dataDir: options?.dataDir })
  if (options?.json) {
    process.stdout.write(`${JSON.stringify(report)}\n`)
    return
  }

  console.log('sepilotd Security Health Check')
  console.log('================================\n')

  for (const result of report.data) {
    console.log(`${statusLabel(result.status)} ${result.message}`)
  }

  console.log(`\nScore: ${report.summary.score.toFixed(1)}/10 (${report.summary.grade})`)
  console.log(`Warnings: ${report.summary.warnings}, Errors: ${report.summary.errors}`)

  if (report.summary.warnings > 0 || report.summary.errors > 0) {
    console.log('\nRecommendations:')
    const recommendations = new Map<string, { status: string; count: number }>()
    for (const result of report.data) {
      if (result.status === 'PASS') continue
      const text = result.recommendation ?? result.message
      const seen = recommendations.get(text)
      if (seen) seen.count += 1
      else recommendations.set(text, { status: result.status, count: 1 })
    }
    for (const [text, { status, count }] of recommendations) {
      console.log(`  [${status}] ${text}${count > 1 ? ` (${count} items)` : ''}`)
    }
  }
}

function statusLabel(status: 'PASS' | 'WARN' | 'FAIL'): string {
  if (status === 'PASS') return '[PASS]'
  if (status === 'WARN') return '[WARN]'
  return '[FAIL]'
}
