export function colorDisabled(env: Record<string, string | undefined> = process.env): boolean {
  return Boolean(env.NO_COLOR) && !env.FORCE_COLOR
}

const SGR_RE = /\x1b\[([0-9;]*)m/g

export function stripColorCodes(text: string): string {
  return text.replace(SGR_RE, (sequence, rawParams: string) => {
    if (rawParams === '') return sequence
    const params = rawParams.split(';').map(Number)
    const kept: number[] = []
    for (let index = 0; index < params.length; index += 1) {
      const param = params[index]!
      if (param === 38 || param === 48 || param === 58) {
        index += params[index + 1] === 2 ? 4 : 2
        continue
      }
      if ((param >= 30 && param <= 37) || param === 39 || (param >= 40 && param <= 47) || param === 49
        || (param >= 90 && param <= 97) || (param >= 100 && param <= 107)) continue
      kept.push(param)
    }
    return kept.length > 0 ? `\x1b[${kept.join(';')}m` : ''
  })
}
