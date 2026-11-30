import { Text } from 'ink'
import { loadCliVersion } from '../../entrypoint.js'
import { colors } from '../theme.js'

export function BrandMark() {
  return (
    <Text wrap="truncate-end">
      <Text color={colors.info} bold>◆</Text>
      {' '}
      <Text color={colors.primary} bold>SEPILOT</Text>
      {'  '}
      <Text color={colors.dimText}>v{loadCliVersion()}</Text>
    </Text>
  )
}
