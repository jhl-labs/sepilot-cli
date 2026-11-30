import { assertFileResetOwner, clearOwnedResetFiles, snapshotOwnedResetFiles, type OwnedFileReset } from './reset.js'
import { searchJournalPage, type JournalSearchOptions } from './journal-search.js'
import { currentJournalContent, findMarkdownSection, journalInventory, journalRemSnapshot, journalSectionText, pendingJournalContext, readJournal, remSourceMarker, restoreJournal, withJournalLock } from './journal-lifecycle.js'
import { createHash, randomUUID } from 'node:crypto'
import { readFileSync, renameSync } from 'node:fs'
import { mkdir, readFile, writeFile, rm } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { createLogger } from '../logger.js'

export interface FileMemoryPromptContext {
  longTermMemory?: string
  todayNote?: string
  yesterdayNote?: string
}

export interface FileMemorySection {
  title: string
  content: string
}

export interface FileMemoryRevision {
  id: string
  revision: string
}

interface PendingLongTermChange {
  before: string
  afterDigest?: string
  revisions?: FileMemoryRevision[]
}

export interface FileMemoryOptions {
  captureLongTermChange?: (before: string, after: string) => FileMemoryRevision[] | undefined
  onLongTermChange?: (before: string, after: string, revisions?: readonly FileMemoryRevision[]) => Promise<void>
  afterLongTermChange?: () => Promise<void>
  beforePromptRead?: () => Promise<void>
  projectLongTermRead?: (content: string) => string
  journalProjectionPending?: () => boolean
  resetState?: () => { id: string; pending: boolean } | undefined
  maxLongTermChars?: number
  maxDailyNoteChars?: number
}

const DEFAULT_OPTIONS: Required<FileMemoryOptions> = {
  captureLongTermChange: () => undefined,
  onLongTermChange: async () => {},
  afterLongTermChange: async () => {},
  beforePromptRead: async () => {},
  projectLongTermRead: content => content,
  journalProjectionPending: () => false,
  resetState: () => undefined,
  maxLongTermChars: 4000,
  maxDailyNoteChars: 2000,
}

const EMPTY_LONG_TERM_MEMORY = '# Long-Term Memory\n\n'
const longTermWrites = new Map<string, Promise<unknown>>()
const log = createLogger('file-memory')
const fileDigest = (text: string) => createHash('sha256').update(text).digest('hex')

const DAILY_PROMPT_PRIORITY_SECTIONS = [
  'Open Loop Queue',
  'Open Loops',
  'Backlog',
  'Reflection Ledger',
  'REM Summary',
  'Tasks',
  'Questions',
]

export class FileMemory {
  private readonly options: Required<FileMemoryOptions>
  private readonly hasChangeListener: boolean
  private ownerScopeTags?: string[]

  setOwnerScopeTags(tags: string[]): void { this.ownerScopeTags = [...tags] }

  constructor(
    private readonly memoryDir: string,
    options: FileMemoryOptions = {},
  ) {
    this.options = { ...DEFAULT_OPTIONS, ...options }
    this.hasChangeListener = Boolean(options.onLongTermChange)
  }

  isResetPending(): boolean { return this.options.resetState()?.pending === true }

  captureResetReadGuard(): () => boolean {
    const initial = this.options.resetState()
    return () => {
      const current = this.options.resetState()
      return !initial?.pending && !current?.pending && current?.id === initial?.id
    }
  }

  requireResetComplete(): void {
    if (this.isResetPending()) throw new Error('File memory is unavailable while an owned reset is pending')
  }

  async snapshotReset(owner: string): Promise<OwnedFileReset['files']> {
    return withJournalLock(this.memoryDir, () => this.withLongTermLock(async () => {
      assertFileResetOwner(this.memoryDir, owner)
      return snapshotOwnedResetFiles(this.memoryDir)
    }))
  }

  async init(now = new Date(), createDailyNote = true): Promise<void> {
    if (this.isResetPending()) return
    await mkdir(this.dailyDir(), { recursive: true })
    if (this.ownerScopeTags) await writeFile(join(this.memoryDir, '.scope.json'), JSON.stringify(this.ownerScopeTags), { mode: 0o600 })
    await this.withLongTermLock(async () => {
      if (this.isResetPending()) return
      await this.recoverLongTermChange()
      await this.ensureFile(this.getMemoryPath(), EMPTY_LONG_TERM_MEMORY)
    })
    if (createDailyNote && !this.isResetPending()) {
      await this.ensureFile(this.getDailyNotePath(now), `# ${formatDateKey(now)}\n\n`)
    }
  }

  async clearAll(reconcileSemantic = true, reset?: { owner: string; files: OwnedFileReset['files']; isCurrent(): boolean }): Promise<void> {
    if (reset) {
      await withJournalLock(this.memoryDir, () => this.withLongTermLock(async () => {
        if (!reset.isCurrent()) return
        assertFileResetOwner(this.memoryDir, reset.owner)
        clearOwnedResetFiles(this.memoryDir, reset.files)
      }))
      return
    }
    await this.mutateLongTerm(() => EMPTY_LONG_TERM_MEMORY, { reconcileSemantic })
    await withJournalLock(this.memoryDir, async () => {
      await rm(this.dailyDir(), { recursive: true, force: true })
      await rm(join(this.memoryDir, 'journal-archive'), { recursive: true, force: true })
      await rm(join(this.memoryDir, 'journal-maintenance.json'), { force: true })
      await rm(join(this.memoryDir, 'consolidation'), { recursive: true, force: true })
    })
  }

  getMemoryPath(): string {
    return join(this.memoryDir, 'MEMORY.md')
  }

  getDailyNotePath(date: Date): string {
    return join(this.dailyDir(), `${formatDateKey(date)}.md`)
  }

  async getDailyNoteReadPath(date: Date): Promise<string> {
    this.requireResetComplete()
    const entry = (await journalInventory(this.memoryDir)).find((item) => item.date === formatDateKey(date))
    return entry?.archived ? join(this.memoryDir, 'journal-archive', `${entry.date}.md.gz`) : this.getDailyNotePath(date)
  }

  async getPromptContext(now = new Date(), options?: { includeDailyNotes?: boolean }): Promise<FileMemoryPromptContext> {
    const stillCurrent = this.captureResetReadGuard()
    if (!stillCurrent()) return {}
    const recovered = await this.recoverPendingLongTermEdit().then(() => true, (error: unknown) => {
      log.warn('Pending file edit could not be reconciled during recall', { error: String(error) })
      return false
    })
    await this.options.beforePromptRead()
    if (!stillCurrent()) return {}
    return withJournalLock(this.memoryDir, async () => {
      if (!stillCurrent()) return {}
      const journal = options?.includeDailyNotes !== false && !this.options.journalProjectionPending()
        ? await this.readPromptJournal(now)
        : undefined
      return this.withLongTermLock(async () => {
        const content = recovered ? await this.readLongTermFile().catch(() => undefined) : undefined
        if (!stillCurrent()) return {}
        const longTermMemory = this.renderPromptFile(this.projectLongTermFile(content), this.options.maxLongTermChars, [], { stripPrivate: true })
        return journal && !this.options.journalProjectionPending()
          ? { longTermMemory, ...journal }
          : { longTermMemory }
      })
    })
  }

  private async readPromptJournal(now: Date): Promise<Pick<FileMemoryPromptContext, 'todayNote' | 'yesterdayNote'>> {
    const yesterday = new Date(now)
    yesterday.setDate(yesterday.getDate() - 1)
    const pending = await pendingJournalContext(this.memoryDir, formatDateKey(yesterday), Math.min(700, Math.floor(this.options.maxDailyNoteChars / 2)))
    const [todayNote, yesterdayNote] = await Promise.all([
      this.readPromptFile(
        this.getDailyNotePath(now),
        Math.max(0, this.options.maxDailyNoteChars - pending.length - (pending ? 2 : 0)),
        DAILY_PROMPT_PRIORITY_SECTIONS,
        { journalRecall: true },
      ),
      this.readPromptFile(
        this.getDailyNotePath(yesterday),
        this.options.maxDailyNoteChars,
        DAILY_PROMPT_PRIORITY_SECTIONS,
        { journalRecall: true },
      ),
    ])
    return { todayNote: [pending, todayNote].filter(Boolean).join('\n\n') || undefined, yesterdayNote }
  }

  async recoverPendingLongTermEdit(): Promise<void> {
    await this.withLongTermLock(async () => { if (!this.isResetPending()) await this.recoverLongTermChange() })
  }

  async readMemory(): Promise<string | undefined> {
    const stillCurrent = this.captureResetReadGuard()
    if (!stillCurrent()) return undefined
    return withJournalLock(this.memoryDir, () => this.withLongTermLock(async () => {
      const content = await this.readLongTermFile().catch(() => undefined)
      return stillCurrent() ? this.projectLongTermFile(content) : undefined
    }))
  }

  private projectLongTermFile(content: string | undefined): string | undefined {
    try { return content !== undefined ? this.options.projectLongTermRead(content) : undefined }
    catch { return undefined }
  }

  async readMemorySections(): Promise<FileMemorySection[]> {
    return parseMarkdownSections(await this.readMemory() ?? '')
  }

  async readMemorySection(sectionTitle: string): Promise<string | undefined> {
    const content = await this.readMemory()
    if (!content) {
      return undefined
    }

    const section = findMarkdownSection(content, sectionTitle)
    if (!section) {
      return undefined
    }

    const body = normalizeMarkdownSectionBody(content.slice(section.bodyStart, section.bodyEnd))
    return body.length > 0 ? body : undefined
  }

  async mergeMemorySectionItems(
    sectionTitle: string,
    items: string[],
  ): Promise<number> {
    await this.init()
    let added = 0
    await this.editMemorySections(sectionTitle, ({ content }) => {
      const seen = new Set(memoryBulletLines(content).map(({ item }) => normalizeBulletItem(item)))
      const additions: string[] = []
      for (const item of items) {
        const normalized = normalizeBulletItem(item)
        if (!normalized || seen.has(normalized)) continue
        seen.add(normalized)
        additions.push(`- ${item.trim().replace(/^-+\s*/, '')}`)
        added++
      }
      return added ? [content, additions.join('\n')].filter(Boolean).join('\n') : undefined
    })
    return added
  }

  async appendJournalQueueItem(item: string, marker: string, isCurrent: () => boolean): Promise<void> {
    await withJournalLock(this.memoryDir, async () => {
      if (!isCurrent()) return
      await this.init(new Date(), false)
      await this.editMemorySections('Open Loop Queue', ({ content }) =>
        content.includes(marker) ? undefined : [content, `- ${item} ${marker}`].filter(Boolean).join('\n'),
      { reconcileSemantic: false, isCurrent })
    })
  }

  async withVisibleJournal<T>(read: (root: string) => Promise<T>): Promise<T | undefined> {
    const stillCurrent = this.captureResetReadGuard()
    const mayRead = () => stillCurrent() && !this.options.journalProjectionPending()
    return withJournalLock(this.memoryDir, async () => {
      if (!mayRead()) return undefined
      const result = await read(this.memoryDir)
      return mayRead() ? result : undefined
    })
  }

  async readDailyNote(date = new Date(), view: 'raw' | 'visible' = 'visible'): Promise<string | undefined> {
    if (view === 'visible') return this.withVisibleJournal(root => readJournal(root, formatDateKey(date)))
    const stillCurrent = this.captureResetReadGuard()
    if (!stillCurrent()) return undefined
    const note = await readJournal(this.memoryDir, formatDateKey(date), 'raw')
    return stillCurrent() ? note : undefined
  }

  async searchDailyNotesPage(query: string, options: JournalSearchOptions = {}) {
    this.requireResetComplete()
    const page = await this.withVisibleJournal(root => searchJournalPage(root, query, options))
    if (!page) throw new Error('Journal changes are awaiting file projection; retry the search after recovery')
    return page
  }

  async searchDailyNotes(
    query: string,
    options: { maxMatches?: number; withinDays?: number; contextLines?: number } = {},
  ): Promise<Array<{
    date: string
    section?: string
    line: string
    lineNumber: number
    contextBefore?: string[]
    contextAfter?: string[]
  }>> {
    const stillCurrent = this.captureResetReadGuard()
    const trimmed = query.trim()
    if (!trimmed || !stillCurrent()) return []
    const lowerQuery = trimmed.toLowerCase()
    const maxMatches = Math.max(1, Math.min(Math.floor(options.maxMatches ?? 25), 200))
    const contextLines = Math.max(0, Math.min(Math.floor(options.contextLines ?? 0), 10))
    const dates = await this.listDailyNoteDates(options.withinDays ?? 90)
    const hits: Array<{
      date: string
      section?: string
      line: string
      lineNumber: number
      contextBefore?: string[]
      contextAfter?: string[]
    }> = []
    for (const dateKey of dates) {
      if (hits.length >= maxMatches) break
      const isoMatch = dateKey.match(/^(\d{4})-(\d{2})-(\d{2})$/)
      if (!isoMatch) continue
      const date = new Date(Number(isoMatch[1]), Number(isoMatch[2]) - 1, Number(isoMatch[3]))
      const content = await this.readDailyNote(date)
      if (!content) continue
      const lines = content.split('\n')
      let currentSection: string | undefined
      for (let i = 0; i < lines.length && hits.length < maxMatches; i++) {
        const line = lines[i]
        const sectionMatch = line.match(/^##\s+(.+?)\s*$/)
        if (sectionMatch) {
          currentSection = sectionMatch[1].trim()
          continue
        }
        if (line.toLowerCase().includes(lowerQuery)) {
          const hit: typeof hits[number] = {
            date: dateKey,
            section: currentSection,
            line: line.trim(),
            lineNumber: i + 1,
          }
          if (contextLines > 0) {
            const beforeStart = Math.max(0, i - contextLines)
            const afterEnd = Math.min(lines.length, i + 1 + contextLines)
            if (beforeStart < i) {
              hit.contextBefore = lines.slice(beforeStart, i).map((line) => line.trimEnd())
            }
            if (afterEnd > i + 1) {
              hit.contextAfter = lines.slice(i + 1, afterEnd).map((line) => line.trimEnd())
            }
          }
          hits.push(hit)
        }
      }
    }
    return stillCurrent() ? hits : []
  }

  async listDailyNoteDates(limit: number = 14): Promise<string[]> {
    const stillCurrent = this.captureResetReadGuard()
    if (!stillCurrent()) return []
    const safeLimit = Math.max(1, Math.min(Math.floor(limit), 90))
    const dates = (await journalInventory(this.memoryDir)).map((entry) => entry.date).slice(0, safeLimit)
    return stillCurrent() ? dates : []
  }

  async readDailySection(
    sectionTitle: string,
    date = new Date(),
  ): Promise<string | undefined> {
    const content = await this.readDailyNote(date)
    if (!content) {
      return undefined
    }

    return journalSectionText(content, sectionTitle) || undefined
  }

  async appendToDailySection(
    sectionTitle: string,
    entry: string,
    date = new Date(),
    publishThrough?: (publish: () => void) => void,
  ): Promise<void> {
    const normalizedEntry = entry.trim()
    if (!normalizedEntry) {
      return
    }

    await this.updateDailySection(
      sectionTitle,
      (existing) => existing ? `${existing}\n\n${normalizedEntry}` : normalizedEntry,
      date,
      publishThrough,
    )
  }

  async replaceDailySection(
    sectionTitle: string,
    content: string,
    date = new Date(),
  ): Promise<void> {
    const normalizedContent = content.trim()
    if (!normalizedContent) {
      return
    }

    await this.updateDailySection(
      sectionTitle,
      () => normalizedContent,
      date,
    )
  }

  async readRemSnapshot(date: Date): Promise<ReturnType<typeof journalRemSnapshot>> {
    return journalRemSnapshot(await this.readDailyNote(date, 'raw') ?? '')
  }

  async replaceRemSummary(date: Date, expected: ReturnType<typeof journalRemSnapshot>, summary: string): Promise<boolean> {
    const section = `${remSourceMarker(expected.light)}\n${summary}`
    const path = this.getDailyNotePath(date)
    let published = false
    await this.updateDailySection('REM Summary', (_existing, raw) => {
      const current = journalRemSnapshot(raw)
      return current.light === expected.light && current.summary === expected.summary ? section : ''
    }, date, (publish, before) => {
      try {
        if (readFileSync(path, 'utf8') !== before) return
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') return
        throw error
      }
      publish()
      published = true
    })
    return published
  }

  async replaceMemorySection(
    sectionTitle: string,
    content: string,
  ): Promise<void> {
    const normalizedContent = content.trimEnd()
    if (!normalizedContent.trim()) {
      return
    }

    await this.init()

    await this.editMemorySections(sectionTitle, () => normalizedContent)
  }

  async removeMemorySectionItem(
    sectionTitle: string,
    itemQuery: string,
  ): Promise<{ removed: boolean; sectionDeleted: boolean; remainingItems: number; ambiguous?: boolean }> {
    const query = normalizeBulletItem(itemQuery)
    if (!query) return { removed: false, sectionDeleted: false, remainingItems: 0 }

    await this.init()
    let result: Awaited<ReturnType<FileMemory['removeMemorySectionItem']>> = { removed: false, sectionDeleted: false, remainingItems: 0 }
    await this.editMemorySections(sectionTitle, ({ content }) => {
      const items = memoryBulletLines(content)
      result = { removed: false, sectionDeleted: false, remainingItems: items.length }
      let index = items.findIndex(({ item }) => normalizeBulletItem(item) === query)
      if (index < 0) {
        const matches = items.flatMap(({ item }, i) => normalizeBulletItem(item).includes(query) ? [i] : [])
        if (matches.length > 1) {
          result.ambiguous = true
          return
        }
        index = matches[0] ?? -1
      }
      if (index < 0) return
      const lines = content.split('\n')
      lines.splice(items[index]!.line, 1)
      const updated = lines.join('\n').trimEnd()
      result = { removed: true, sectionDeleted: !updated.trim(), remainingItems: items.length - 1 }
      return updated
    })
    return result
  }

  async deleteMemorySection(sectionTitle: string): Promise<boolean> {
    await this.init()
    let deleted = false
    await this.editMemorySections(sectionTitle, (_section, exists) => {
      deleted = exists
      return exists ? '' : undefined
    })
    return deleted
  }

  async editMemorySections(
    sectionTitle: string | undefined,
    edit: (section: FileMemorySection, exists: boolean) => string | undefined,
    options?: { reconcileSemantic?: boolean; isCurrent?: () => boolean },
  ): Promise<void> {
    await this.mutateLongTerm(current => editMarkdownMemorySections(current, sectionTitle, edit), options)
  }

  private async withLongTermLock<T>(operation: () => Promise<T>): Promise<T> {
    const path = resolve(this.getMemoryPath())
    const task = (longTermWrites.get(path) ?? Promise.resolve()).catch(() => {}).then(operation)
    longTermWrites.set(path, task)
    try { return await task } finally { if (longTermWrites.get(path) === task) longTermWrites.delete(path) }
  }

  private async mutateLongTerm(
    update: (current: string) => string,
    { reconcileSemantic = true, isCurrent }: { reconcileSemantic?: boolean; isCurrent?: () => boolean } = {},
  ): Promise<void> {
    const changed = await this.withLongTermLock(async () => {
      this.requireResetComplete()
      const recovered = await this.recoverLongTermChange()
      if (isCurrent && !isCurrent()) return recovered
      const path = this.getMemoryPath()
      const before = await this.readLongTermFile()
      const current = before ?? EMPTY_LONG_TERM_MEMORY
      const after = update(current)
      if (after === current) return recovered
      await mkdir(this.memoryDir, { recursive: true })
      const temporary = `${path}.${randomUUID()}.tmp`
      const pending = join(this.memoryDir, 'MEMORY.pending.json')
      const pendingTemp = this.hasChangeListener && reconcileSemantic ? `${pending}.${randomUUID()}.tmp` : undefined
      try {
        await writeFile(temporary, after, { mode: 0o600, flag: 'wx' })
        if (pendingTemp) {
          const change: PendingLongTermChange = {
            before: current,
            afterDigest: fileDigest(after),
            revisions: this.options.captureLongTermChange(current, after),
          }
          await writeFile(pendingTemp, JSON.stringify(change), { mode: 0o600, flag: 'wx' })
        }
        if (isCurrent && !isCurrent()) return recovered
        this.requireResetComplete()
        if (this.readLongTermFileSync() !== before) throw new Error('Long-term memory changed while staging the edit; reread it and retry')
        if (pendingTemp) renameSync(pendingTemp, pending)
        renameSync(temporary, path)
        return pendingTemp ? await this.recoverLongTermChange() : recovered
      } finally {
        await rm(temporary, { force: true })
        if (pendingTemp) await rm(pendingTemp, { force: true })
      }
    })
    if (changed && reconcileSemantic) await this.options.afterLongTermChange()
  }

  private async recoverLongTermChange(): Promise<boolean> {
    if (!this.hasChangeListener) return false
    const pending = join(this.memoryDir, 'MEMORY.pending.json')
    let saved: PendingLongTermChange
    try { saved = JSON.parse(await readFile(pending, 'utf8')) }
    catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return false; throw error }
    const current = await this.readLongTermFile() ?? saved.before
    const changed = current !== saved.before
    if (changed && saved.afterDigest !== undefined && fileDigest(current) !== saved.afterDigest) {
      log.warn('Skipped interrupted memory reconciliation because the file no longer matches the staged edit', { path: this.getMemoryPath() })
      await rm(pending, { force: true })
      return false
    }
    if (changed) await this.options.onLongTermChange(saved.before, current, saved.revisions)
    await rm(pending, { force: true })
    return changed
  }

  private async readLongTermFile(): Promise<string | undefined> {
    return readFile(this.getMemoryPath(), 'utf8').catch((error: NodeJS.ErrnoException) => {
      if (error.code === 'ENOENT') return undefined
      throw error
    })
  }

  private readLongTermFileSync(): string | undefined {
    try { return readFileSync(this.getMemoryPath(), 'utf8') }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error }
  }

  private dailyDir(): string {
    return join(this.memoryDir, 'daily')
  }

  private async ensureFile(path: string, initialContent: string): Promise<void> {
    try { await writeFile(path, initialContent, { encoding: 'utf8', mode: 0o600, flag: 'wx' }) }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error }
  }

  private async readPromptFile(
    path: string,
    maxChars: number,
    prioritySectionTitles: string[] = [],
    options: { stripPrivate?: boolean; journalRecall?: boolean } = {},
  ): Promise<string | undefined> {
    try {
      return this.renderPromptFile(await readFile(path, 'utf-8'), maxChars, prioritySectionTitles, options)
    } catch { return undefined }
  }

  private renderPromptFile(
    raw: string | undefined,
    maxChars: number,
    prioritySectionTitles: string[],
    options: { stripPrivate?: boolean; journalRecall?: boolean },
  ): string | undefined {
    if (raw === undefined) return undefined
    if (options.journalRecall) raw = currentJournalContent(raw, true)
    if (options.stripPrivate) raw = stripPrivateSections(raw)
    const content = sanitizePromptContent(raw).trim()
    return hasSubstantiveContent(content) ? trimMarkdownSections(content, maxChars, prioritySectionTitles) : undefined
  }

  private async readTextFile(path: string): Promise<string | undefined> {
    const stillCurrent = this.captureResetReadGuard()
    if (!stillCurrent()) return undefined
    try {
      const content = await readFile(path, 'utf-8')
      return stillCurrent() ? content : undefined
    } catch {
      return undefined
    }
  }

  private async updateDailySection(
    sectionTitle: string,
    update: (existing: string, currentContent: string) => string,
    date: Date,
    publishThrough?: (publish: () => void, before: string) => void,
  ): Promise<void> {
    await withJournalLock(this.memoryDir, async () => {
      this.requireResetComplete()
      await restoreJournal(this.memoryDir, formatDateKey(date))
      await this.init(date, !publishThrough)
      await this.updateNamedSection(
        this.getDailyNotePath(date),
        sectionTitle,
        update,
        `# ${formatDateKey(date)}\n\n`,
        publishThrough,
      )
    })
  }

  private async updateNamedSection(
    path: string,
    sectionTitle: string,
    update: (existing: string, currentContent: string) => string,
    initialContent: string,
    publishThrough?: (publish: () => void, before: string) => void,
  ): Promise<void> {
    const previousContent = await this.readTextFile(path)
    const currentContent = previousContent ?? initialContent
    const section = findMarkdownSection(currentContent, sectionTitle)
    const existingBody = section
      ? normalizeMarkdownSectionBody(currentContent.slice(section.bodyStart, section.bodyEnd))
      : ''
    const nextBody = update(existingBody, currentContent).trimEnd()

    if (!nextBody.trim()) {
      return
    }

    const nextContent = replaceNamedSection(currentContent, sectionTitle, nextBody, section)

    if (publishThrough) {
      const temporary = `${path}.${randomUUID()}.tmp`
      try {
        await writeFile(temporary, nextContent, { encoding: 'utf-8', mode: 0o600, flag: 'wx' })
        publishThrough(() => {
          let current: string | undefined
          try { current = readFileSync(path, 'utf8') }
          catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error }
          if (current !== previousContent) throw new Error('Journal projection changed before publication')
          renameSync(temporary, path)
        }, currentContent)
      } finally {
        await rm(temporary, { force: true })
      }
    }
    else await writeFile(path, nextContent, 'utf-8')
  }
}

export function editMarkdownMemorySections(
  current: string,
  sectionTitle: string | undefined,
  edit: (section: FileMemorySection, exists: boolean) => string | undefined,
): string {
  const titles = sectionTitle === undefined
    ? new Set(parseMarkdownSections(current).map(section => section.title)) : [sectionTitle]
  let next = current
  for (const title of titles) {
    const section = findMarkdownSection(next, title)
    const content = section ? normalizeMarkdownSectionBody(next.slice(section.bodyStart, section.bodyEnd)) : ''
    const body = edit({ title, content }, !!section)
    if (body !== undefined && (body !== content || body === '' && section)) {
      next = replaceNamedSection(next, title, body, section)
    }
  }
  return next
}

function replaceNamedSection(current: string, title: string, body: string, section: ReturnType<typeof findMarkdownSection>): string {
  const replacement = body.trim() ? `## ${title}\n\n${body.trimEnd()}` : ''
  if (!section && !replacement) return current
  const before = section ? current.slice(0, section.start).trimEnd() : current.trimEnd()
  const after = section ? current.slice(section.end).trimStart() : ''
  return `${[before, replacement, after].filter(Boolean).join('\n\n').trimEnd() || EMPTY_LONG_TERM_MEMORY.trimEnd()}\n`
}

function formatDateKey(date: Date): string {
  const year = String(date.getFullYear())
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

function hasSubstantiveContent(content: string): boolean {
  const stripped = stripHtmlComments(content)
    .replace(/^#{1,6}\s+.*$/gm, '')
    .trim()

  return stripped.length > 0
}

function sanitizePromptContent(content: string): string {
  return stripHtmlComments(content)
    .replace(/\n{3,}/g, '\n\n')
}

const COMMENT_OPEN = '<!--'
const COMMENT_CLOSE = '-->'

export function stripHtmlComments(content: string): string {
  const kept: string[] = []
  let position = 0
  let closerRemains = true
  for (;;) {
    let bodyStart: number
    const splicedChars = splicedCommentOpenerLength(kept, content, position)
    if (splicedChars > 0) {
      dropKeptTail(kept, splicedChars)
      bodyStart = position + COMMENT_OPEN.length - splicedChars
    } else {
      const start = content.indexOf(COMMENT_OPEN, position)
      if (start < 0) break
      if (start > position) kept.push(content.slice(position, start))
      bodyStart = start + COMMENT_OPEN.length
    }
    const end: number = closerRemains ? content.indexOf(COMMENT_CLOSE, bodyStart) : -1
    closerRemains = end >= 0
    position = end < 0 ? bodyStart : end + COMMENT_CLOSE.length
  }
  kept.push(content.slice(position))
  return kept.join('')
}

function splicedCommentOpenerLength(kept: readonly string[], content: string, position: number): number {
  if (position === 0) return 0
  let tail = ''
  for (let i = kept.length - 1; i >= 0 && tail.length < COMMENT_OPEN.length - 1; i -= 1) {
    tail = kept[i]!.slice(-(COMMENT_OPEN.length - 1 - tail.length)) + tail
  }
  for (let chars = Math.min(tail.length, COMMENT_OPEN.length - 1); chars > 0; chars -= 1) {
    if (tail.endsWith(COMMENT_OPEN.slice(0, chars)) && content.startsWith(COMMENT_OPEN.slice(chars), position)) {
      return chars
    }
  }
  return 0
}

function dropKeptTail(kept: string[], chars: number): void {
  let remaining = chars
  while (remaining > 0 && kept.length > 0) {
    const last = kept.pop()!
    if (last.length > remaining) {
      kept.push(last.slice(0, last.length - remaining))
      return
    }
    remaining -= last.length
  }
}

const PRIVATE_MARKER = /<!--\s*private(?::[a-zA-Z0-9_-]+)?\s*-->/i

function stripPrivateSections(content: string): string {
  if (!PRIVATE_MARKER.test(content)) return content
  const sections = content.includes('\n#')
    ? content.split(/\n(?=#{1,6}\s)/)
    : [content]
  const kept: string[] = []
  for (const section of sections) {
    if (PRIVATE_MARKER.test(section)) continue
    kept.push(section)
  }
  return kept.join('\n')
}

function trimMarkdownSections(
  content: string,
  maxChars: number,
  prioritySectionTitles: string[] = [],
): string {
  if (content.length <= maxChars) {
    return content
  }

  const parsedSections = content.includes('\n#')
    ? content.split(/\n(?=#{1,6}\s)/)
    : [content]
  const sections = orderPromptSections(parsedSections, prioritySectionTitles)

  let total = 0
  const kept: string[] = []

  for (const section of sections) {
    const nextLength = total + section.length + (kept.length > 0 ? 1 : 0)
    if (nextLength <= maxChars) {
      kept.push(section)
      total = nextLength
      continue
    }

    if (kept.length === 0) {
      return truncateText(section, maxChars)
    }

    kept.push('...[truncated]')
    return kept.join('\n')
  }

  return kept.join('\n')
}

function orderPromptSections(
  sections: string[],
  prioritySectionTitles: string[],
): string[] {
  if (prioritySectionTitles.length === 0 || sections.length < 3) {
    return sections
  }

  const titlePriority = new Map(
    prioritySectionTitles.map((title, index) => [title.toLowerCase(), index]),
  )
  const header: string[] = []
  const prioritized: Array<{ section: string; priority: number; index: number }> = []
  const remaining: Array<{ section: string; index: number }> = []

  sections.forEach((section, index) => {
    const title = section.match(/^##\s+(.+?)\s*$/m)?.[1]?.trim().toLowerCase()
    if (!title) {
      header.push(section)
      return
    }
    const priority = titlePriority.get(title)
    if (priority == null) {
      remaining.push({ section, index })
      return
    }
    prioritized.push({ section, priority, index })
  })

  prioritized.sort((left, right) => (
    left.priority - right.priority
    || left.index - right.index
  ))

  return [
    ...header,
    ...prioritized.map((entry) => entry.section),
    ...remaining.map((entry) => entry.section),
  ]
}

function truncateText(content: string, maxChars: number): string {
  const suffix = '\n...[truncated]'
  if (maxChars <= suffix.length) {
    return suffix.slice(0, maxChars)
  }
  return `${content.slice(0, maxChars - suffix.length).trimEnd()}${suffix}`
}

function parseMarkdownSections(content: string): FileMemorySection[] {
  const sections: FileMemorySection[] = []
  const headerPattern = /^##\s+(.+?)\s*$/gm
  let match: RegExpExecArray | null

  while ((match = headerPattern.exec(content)) !== null) {
    const title = match[1]?.trim()
    if (!title) {
      continue
    }
    const headerEnd = match.index + match[0].length
    const nextHeaderPattern = /^##\s/mg
    nextHeaderPattern.lastIndex = headerEnd
    const next = nextHeaderPattern.exec(content)
    const end = next?.index ?? content.length
    sections.push({
      title,
      content: normalizeMarkdownSectionBody(content.slice(headerEnd, end)),
    })
  }

  return sections
}

function normalizeMarkdownSectionBody(content: string): string {
  const withoutHeaderGap = content.startsWith('\r\n')
    ? content.slice(2)
    : content.startsWith('\n')
      ? content.slice(1)
      : content
  return withoutHeaderGap.trimEnd()
}

function memoryBulletLines(content: string): Array<{ item: string; line: number }> {
  return content.split('\n').flatMap((text, line) => {
    const trimmed = text.trimStart()
    const item = trimmed.startsWith('- ') ? trimmed.slice(2).trim() : ''
    return item ? [{ item, line }] : []
  })
}

function normalizeBulletItem(content: string): string {
  return content
    .trim()
    .replace(/^-+\s*/, '')
    .replace(/\s+/g, ' ')
    .toLowerCase()
}
