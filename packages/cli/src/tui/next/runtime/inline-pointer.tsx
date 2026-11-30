import { Box, type DOMElement, useStdin } from 'ink'
import { createContext, type ReactNode, useContext, useEffect, useRef, useState } from 'react'
import { useMouseEvents } from '../../hooks/useMouseEvents.js'
import { isMouseEventSource, type MouseEvent } from '../../utils/mouse-input.js'
import type { InlineFrameCursor } from './ime-cursor.js'

type Targets = Map<DOMElement, () => void>
export const InlinePointerTargets = createContext<Targets | null>(null)

export function ClickTarget({ children, onClick }: { children: ReactNode; onClick?: () => void }) {
  const targets = useContext(InlinePointerTargets)
  const mounted = useRef<DOMElement | null>(null)
  if (!targets || !onClick) return <>{children}</>
  return <Box ref={node => {
    if (mounted.current) targets.delete(mounted.current)
    mounted.current = node
    if (node) targets.set(node, onClick)
  }}>{children}</Box>
}

interface Bounds { x: number; y: number; width: number; height: number }

function boundsWithin(node: DOMElement, root: DOMElement, viewport: Bounds): Bounds | null {
  const layout = node.yogaNode?.getComputedLayout()
  if (!layout || layout.width <= 0 || layout.height <= 0) return null
  let x = layout.left
  let y = layout.top
  let parent = node.parentNode
  while (parent && parent !== root) {
    if (parent.internal_static) return null
    x += parent.yogaNode?.getComputedLeft() ?? 0
    y += parent.yogaNode?.getComputedTop() ?? 0
    parent = parent.parentNode
  }
  return parent === root ? {
    x: Math.max(0, x), y: Math.max(0, y),
    width: Math.min(viewport.width, x + layout.width) - Math.max(0, x),
    height: Math.min(viewport.height, y + layout.height) - Math.max(0, y),
  } : null
}

const CURSOR_REPLY_TIMEOUT_MS = 200

interface PendingClick {
  event: MouseEvent
  revision: number
  expires: number
}

export function useInlinePointer(cursor: InlineFrameCursor | null | undefined) {
  const { stdin } = useStdin()
  const [targets] = useState<Targets>(() => new Map())
  const root = useRef<DOMElement | null>(null)
  const press = useRef<{ event: MouseEvent; revision: number } | null>(null)
  const pending = useRef<PendingClick | null>(null)

  useMouseEvents(event => {
    if (!cursor || !targets.size) return
    if (event.kind === 'press') {
      press.current = event.button === 0 && !Object.values(event.modifiers).some(Boolean)
        ? { event, revision: cursor.revision() }
        : null
      return
    }
    if (event.kind !== 'release') return
    const down = press.current
    press.current = null
    if (!down || down.revision !== cursor.revision() || (event.button !== 0 && event.button !== 3)) return
    if (down.event.x !== event.x || down.event.y !== event.y) return
    if (Object.values(event.modifiers).some(Boolean)) return
    const now = Date.now()
    if (pending.current && now < pending.current.expires) return
    pending.current = { event, revision: cursor.revision(), expires: now + CURSOR_REPLY_TIMEOUT_MS }
    cursor.requestFrameEnd()
  }, Boolean(cursor), true)

  useEffect(() => {
    if (!cursor || !isMouseEventSource(stdin)) return
    const onPosition = (screenEnd: number) => {
      const click = pending.current
      pending.current = null
      const container = root.current
      const viewport = container?.yogaNode?.getComputedLayout()
      if (!click || !container || !viewport || click.revision !== cursor.revision() || Date.now() >= click.expires) return
      if (screenEnd <= viewport.height) return
      const x = click.event.x - 1
      const y = click.event.y - (screenEnd - viewport.height)
      for (const [node, activate] of targets) {
        const bounds = boundsWithin(node, container, { x: 0, y: 0, width: viewport.width, height: viewport.height })
        if (bounds && x >= bounds.x && x < bounds.x + bounds.width && y >= bounds.y && y < bounds.y + bounds.height) {
          activate()
          break
        }
      }
    }
    stdin.on('cursor-position', onPosition)
    return () => { stdin.off('cursor-position', onPosition) }
  }, [cursor, stdin, targets])

  return { root, targets }
}
