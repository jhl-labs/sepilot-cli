import { randomUUID } from 'node:crypto'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { LiveView, LiveViewStill } from '@sepilotd/core'
import type { RemoteFrame, StillFormat } from '../tools/browser-transport.js'
import type { ComputerBackend } from '../tools/computer/types.js'
import { parseKeyChord } from '../tools/computer/keys.js'
import type { LiveViewControl, LiveViewInput, LiveViewSource } from './live-view-registry.js'

const FRAME_INTERVAL_MS = 1000
const FRAME_MAX_EDGE = 1280

export class ComputerScreenViewSource implements LiveViewSource {
  view: LiveView
  private latest: RemoteFrame | undefined
  private changeListeners = new Set<(view: LiveView) => void>()
  private closedListeners = new Set<(reason: string) => void>()
  private capturing: Promise<RemoteFrame | undefined> | null = null

  readonly control: LiveViewControl = {
    setController: (controller) => this.update({ controller }),
    input: (event) => this.forward(event),
  }

  constructor(
    private readonly backend: ComputerBackend,
    label: string,
    subtitle: string,
    private readonly now: () => number = () => Date.now(),
  ) {
    this.view = {
      id: `view_${randomUUID()}`,
      kind: 'screen',
      title: label,
      subtitle,
      controller: 'agent',
      createdAt: this.now(),
    }
  }

  private async capture(maxEdge: number, format: StillFormat): Promise<RemoteFrame | undefined> {
    const dir = await mkdtemp(join(tmpdir(), 'sepilotd-computer-view-'))
    const path = join(dir, format === 'png' ? 'frame.png' : 'frame.jpg')
    try {
      const captured = await this.backend.capture({ path, maxEdge, format })
      const data = await readFile(path)
      const mime = data[0] === 0xff && data[1] === 0xd8 ? 'image/jpeg' : 'image/png'
      return {
        url: '',
        title: this.view.title,
        image: `data:${mime};base64,${data.toString('base64')}`,
        capturedAt: this.now(),
        width: captured.width,
        height: captured.height,
      }
    } catch {
      return undefined
    } finally {
      await rm(dir, { recursive: true, force: true }).catch(() => undefined)
    }
  }

  subscribe(listener: (frame: RemoteFrame) => void): () => void {
    let stopped = false
    const tick = async (): Promise<void> => {
      if (stopped) return
      this.capturing ??= this.capture(FRAME_MAX_EDGE, 'jpeg').finally(() => {
        this.capturing = null
      })
      const frame = await this.capturing
      if (frame && !stopped) {
        this.latest = frame
        listener(frame)
      }
    }
    void tick()
    const timer = setInterval(() => void tick(), FRAME_INTERVAL_MS)
    return () => {
      stopped = true
      clearInterval(timer)
    }
  }

  latestFrame(): RemoteFrame | undefined {
    return this.latest
  }

  async still(maxWidth: number, format: StillFormat = 'jpeg'): Promise<LiveViewStill | undefined> {
    const frame = (await this.capture(maxWidth, format)) ?? this.latest
    if (!frame) return undefined
    this.latest = frame
    return {
      viewId: this.view.id,
      image: frame.image,
      width: frame.width ?? 0,
      height: frame.height ?? 0,
      capturedAt: frame.capturedAt,
    }
  }

  private async forward(event: LiveViewInput): Promise<void> {
    if (event.type === 'key') {
      const chord = parseKeyChord(event.keys)
      if ('error' in chord) throw new Error(chord.error)
      await this.backend.pressKeys(chord)
      return
    }
    if (event.type === 'text') {
      await this.backend.typeText({ text: event.text, restoreClipboard: true })
      return
    }
    const screen = await this.backend.screenBounds()
    const clamp = (value: number): number => Math.min(1, Math.max(0, value))
    const x = Math.min(screen.x + screen.width - 1, Math.floor(screen.x + clamp(event.x) * screen.width))
    const y = Math.min(screen.y + screen.height - 1, Math.floor(screen.y + clamp(event.y) * screen.height))
    if (event.type === 'click') {
      await this.backend.click({
        x,
        y,
        button: event.button ?? 'left',
        clickCount: Math.min(3, Math.max(1, Math.trunc(event.clickCount ?? 1))),
        modifiers: [],
      })
    } else if (event.type === 'move') {
      await this.backend.moveMouse({ x, y, durationMs: 0, steps: 1 })
    } else {
      await this.backend.scroll({ x, y, deltaY: event.deltaY ?? 0, deltaX: event.deltaX ?? 0 })
    }
  }

  update(patch: Partial<LiveView>): void {
    const changed = (Object.keys(patch) as (keyof LiveView)[]).some((key) => this.view[key] !== patch[key])
    if (!changed) return
    this.view = { ...this.view, ...patch }
    for (const listener of this.changeListeners) listener(this.view)
  }

  close(reason: string): void {
    for (const listener of this.closedListeners) listener(reason)
  }

  onChange(listener: (view: LiveView) => void): () => void {
    this.changeListeners.add(listener)
    return () => this.changeListeners.delete(listener)
  }

  onClosed(listener: (reason: string) => void): () => void {
    this.closedListeners.add(listener)
    return () => this.closedListeners.delete(listener)
  }
}
