import type { CliLocale } from './locale.js'

export function describeVersionSkew(daemonVersion: string | undefined, cliVersion: string, locale: CliLocale = 'en'): string | null {
  if (!daemonVersion || daemonVersion === cliVersion) return null
  return locale === 'ko'
    ? `daemon 버전 ${daemonVersion}이 CLI ${cliVersion}와 다릅니다. 업그레이드했다면 daemon을 다시 시작하세요(sepilot restart)`
    : `daemon version ${daemonVersion} differs from CLI ${cliVersion}; restart the daemon after upgrading (sepilot restart)`
}
