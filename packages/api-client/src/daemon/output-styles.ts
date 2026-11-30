export interface OutputStyleDefinition {
  name: string
  description: string
  instructions: string
}

export const DEFAULT_OUTPUT_STYLE = 'default'

export const BUILTIN_OUTPUT_STYLES: readonly OutputStyleDefinition[] = [
  {
    name: DEFAULT_OUTPUT_STYLE,
    description: 'No extra instructions; the agent answers as configured.',
    instructions: '',
  },
  {
    name: 'explanatory',
    description: 'Explains implementation choices and codebase patterns while working.',
    instructions: [
      'Output style: explanatory.',
      'While completing the task, briefly explain why you chose an approach and which codebase patterns or trade-offs informed it.',
      'Put each explanation in a short "Insight" note of two or three sentences next to the change it explains.',
      'Keep the task itself the priority; do not add explanations that repeat what the code already says.',
    ].join('\n'),
  },
  {
    name: 'learning',
    description: 'Pairs with you: leaves small, meaningful pieces for you to write.',
    instructions: [
      'Output style: learning.',
      'Work as a pairing partner who helps the user learn by doing.',
      'For a small, meaningful piece of logic (a few lines that encode a real decision), stop and ask the user to write it instead of writing it yourself.',
      'Mark that spot with a `TODO(human)` comment, explain what it must do and which trade-offs matter, then wait.',
      'Write boilerplate, wiring and repetitive code yourself. Ask for at most one human contribution per turn.',
    ].join('\n'),
  },
  {
    name: 'concise',
    description: 'Short answers: results first, no preamble or recap.',
    instructions: [
      'Output style: concise.',
      'Lead with the result. Skip preambles, restated questions and closing summaries.',
      'Use the fewest words that keep the answer correct and actionable; prefer short lists over paragraphs.',
    ].join('\n'),
  },
]

export function findBuiltinOutputStyle(name: string | null | undefined): OutputStyleDefinition | undefined {
  const wanted = name?.trim().toLowerCase()
  return wanted ? BUILTIN_OUTPUT_STYLES.find((style) => style.name === wanted) : undefined
}
