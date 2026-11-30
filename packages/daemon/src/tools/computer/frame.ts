import type { ComputerRect } from './types.js'

export interface ComputerFrame {
  observationId: string
  region: ComputerRect
  imageWidth: number
  imageHeight: number
  targets?: ComputerFrameTarget[]
}

export interface ComputerFrameTarget {
  label: string
  rect: ComputerRect
}

export type ComputerCoordinateSpace = 'screenshot' | 'screen'

export type ComputerPointResolution =
  | { ok: true; x: number; y: number; space: ComputerCoordinateSpace }
  | { ok: false; message: string }

const DEFAULT_MAX_IMAGE_EDGE = 1568
const MIN_MAX_IMAGE_EDGE = 640
const MAX_MAX_IMAGE_EDGE = 4096
const MAX_TRACKED_SESSIONS = 256

const frames = new Map<string, ComputerFrame>()

export function setComputerFrame(sessionId: string, frame: ComputerFrame): void {
  frames.delete(sessionId)
  frames.set(sessionId, frame)
  while (frames.size > MAX_TRACKED_SESSIONS) {
    const oldest = frames.keys().next().value
    if (oldest === undefined) break
    frames.delete(oldest)
  }
}

export function getComputerFrame(sessionId: string): ComputerFrame | undefined {
  return frames.get(sessionId)
}

export function clearComputerFrames(): void {
  frames.clear()
}

export function computerMaxImageEdge(env: NodeJS.ProcessEnv = process.env): number {
  const raw = env.SEPILOTD_COMPUTER_MAX_IMAGE_EDGE
  if (raw === undefined || raw.trim() === '') return DEFAULT_MAX_IMAGE_EDGE
  const value = Number(raw)
  if (!Number.isFinite(value)) return DEFAULT_MAX_IMAGE_EDGE
  if (value <= 0) return 0
  return Math.max(MIN_MAX_IMAGE_EDGE, Math.min(MAX_MAX_IMAGE_EDGE, Math.trunc(value)))
}

export function parseCoordinateSpace(value: unknown): ComputerCoordinateSpace {
  return value === 'screen' ? 'screen' : 'screenshot'
}

export function frameToScreen(frame: ComputerFrame, x: number, y: number): { x: number; y: number } {
  const scaleX = frame.region.width / frame.imageWidth
  const scaleY = frame.region.height / frame.imageHeight
  return {
    x: Math.min(frame.region.x + frame.region.width - 1, Math.floor(frame.region.x + (x + 0.5) * scaleX)),
    y: Math.min(frame.region.y + frame.region.height - 1, Math.floor(frame.region.y + (y + 0.5) * scaleY)),
  }
}

export function screenToFrame(frame: ComputerFrame, x: number, y: number): { x: number; y: number } | null {
  const { region } = frame
  if (x < region.x || y < region.y || x >= region.x + region.width || y >= region.y + region.height) return null
  return {
    x: Math.min(frame.imageWidth - 1, Math.floor(((x - region.x) * frame.imageWidth) / region.width)),
    y: Math.min(frame.imageHeight - 1, Math.floor(((y - region.y) * frame.imageHeight) / region.height)),
  }
}

export function resolveComputerPoint(
  sessionId: string | undefined,
  x: number,
  y: number,
  space: ComputerCoordinateSpace,
  label = 'Coordinates',
): ComputerPointResolution {
  if (space === 'screen') return { ok: true, x, y, space }
  const frame = sessionId ? frames.get(sessionId) : undefined
  if (!frame) return { ok: true, x, y, space: 'screen' }
  if (x < 0 || y < 0 || x >= frame.imageWidth || y >= frame.imageHeight) {
    return {
      ok: false,
      message: `${label} (${x}, ${y}) are outside the latest screenshot (${frame.imageWidth}x${frame.imageHeight}). Use pixel coordinates from the most recent computer.observe image, or pass space:"screen" for absolute screen coordinates.`,
    }
  }
  return { ok: true, ...frameToScreen(frame, x, y), space: 'screenshot' }
}

export function resolveComputerRegion(
  sessionId: string | undefined,
  rect: ComputerRect,
  space: ComputerCoordinateSpace,
): ComputerRect {
  const frame = space === 'screenshot' && sessionId ? frames.get(sessionId) : undefined
  if (!frame) return rect
  const scaleX = frame.region.width / frame.imageWidth
  const scaleY = frame.region.height / frame.imageHeight
  return {
    x: Math.round(frame.region.x + rect.x * scaleX),
    y: Math.round(frame.region.y + rect.y * scaleY),
    width: Math.max(1, Math.round(rect.width * scaleX)),
    height: Math.max(1, Math.round(rect.height * scaleY)),
  }
}

const NEAR_MISS_PX = 48
const MAX_NEARBY_TARGETS = 3

export function describePointTarget(
  frame: ComputerFrame | undefined,
  screenX: number,
  screenY: number,
): { target: string } | { target: null; nearbyTargets: string[] } | null {
  const targets = frame?.targets
  if (!frame || !targets?.length) return null
  const contains = (rect: ComputerRect): boolean =>
    screenX >= rect.x && screenX < rect.x + rect.width && screenY >= rect.y && screenY < rect.y + rect.height
  const hits = targets.filter((target) => contains(target.rect))
  if (hits.length > 0) {
    const smallest = hits.reduce((a, b) => (a.rect.width * a.rect.height <= b.rect.width * b.rect.height ? a : b))
    return { target: smallest.label }
  }
  const scale = frame.region.width > 0 ? frame.imageWidth / frame.region.width : 1
  const nearby = targets
    .map((target) => {
      const { rect } = target
      const dx = Math.max(rect.x - screenX, 0, screenX - (rect.x + rect.width - 1))
      const dy = Math.max(rect.y - screenY, 0, screenY - (rect.y + rect.height - 1))
      return { target, distance: Math.round(Math.hypot(dx, dy) * scale) }
    })
    .filter((entry) => entry.distance <= NEAR_MISS_PX)
    .sort((a, b) => a.distance - b.distance)
    .slice(0, MAX_NEARBY_TARGETS)
    .flatMap(({ target, distance }) => {
      const { rect } = target
      const centre = screenToFrame(frame, Math.round(rect.x + rect.width / 2), Math.round(rect.y + rect.height / 2))
      return centre ? [`${target.label} @${centre.x},${centre.y} (${distance} px away)`] : []
    })
  return nearby.length > 0 ? { target: null, nearbyTargets: nearby } : null
}

export function findFrameTarget(
  frame: ComputerFrame | undefined,
  query: string,
): { ok: true; target: ComputerFrameTarget; point: { x: number; y: number } } | { ok: false; message: string } {
  const targets = frame?.targets ?? []
  if (!frame || targets.length === 0) {
    return {
      ok: false,
      message: 'The latest observation lists no controls. Call computer.observe with elements: true, or click by x and y.',
    }
  }
  const nameOf = (label: string): string => {
    const match = /^\S+ "(.*)"$/.exec(label)
    if (!match) return label
    try {
      return JSON.parse(`"${match[1]}"`) as string
    } catch {
      return match[1]!
    }
  }
  const wanted = query.trim().toLowerCase()
  const describe = (target: ComputerFrameTarget): string => {
    const centre = screenToFrame(frame, Math.round(target.rect.x + target.rect.width / 2), Math.round(target.rect.y + target.rect.height / 2))
    return centre ? `${target.label} @${centre.x},${centre.y}` : target.label
  }
  let matches = targets.filter((target) => target.label.toLowerCase() === wanted)
  if (matches.length === 0) matches = targets.filter((target) => nameOf(target.label).toLowerCase() === wanted)
  if (matches.length === 0 && wanted) matches = targets.filter((target) => nameOf(target.label).toLowerCase().includes(wanted))
  if (matches.length === 1) {
    const target = matches[0]!
    const x = Math.round(target.rect.x + target.rect.width / 2)
    const y = Math.round(target.rect.y + target.rect.height / 2)
    return { ok: true, target, point: { x, y } }
  }
  if (matches.length > 1) {
    return {
      ok: false,
      message: `"${query}" fits ${matches.length} listed controls: ${matches.slice(0, 8).map(describe).join('; ')}. Give the listed form, or x and y.`,
    }
  }
  return {
    ok: false,
    message: `No listed control is called "${query}". Listed: ${targets.slice(0, 15).map(describe).join('; ')}${targets.length > 15 ? '; ...' : ''}.`,
  }
}
