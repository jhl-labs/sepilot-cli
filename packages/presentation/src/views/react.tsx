import { createElement, type KeyboardEvent, type MouseEvent, type ReactNode, type WheelEvent } from 'react'

export interface FrameViewerProps {
  open: boolean
  title: string
  subtitle?: string
  src: string | undefined
  live?: boolean
  onClose: () => void
  actions?: ReactNode
  classNames?: { root?: string; header?: string; body?: string; image?: string; closeButton?: string }
  labels?: { close?: string; waiting?: string }
  interaction?: FrameViewerInteraction
}

export interface FrameViewerInteraction {
  onClick(point: { x: number; y: number; button: 'left' | 'right'; clickCount: number }): void
  onScroll(point: { x: number; y: number; deltaX: number; deltaY: number }): void
  onKey(key: FrameViewerKey): void
}

export type FrameViewerKey = { type: 'text'; text: string } | { type: 'key'; keys: string[] }

const NAMED_KEYS: Record<string, string> = {
  Enter: 'ENTER',
  Escape: 'ESC',
  Tab: 'TAB',
  Backspace: 'BACKSPACE',
  Delete: 'DELETE',
  Insert: 'INSERT',
  Home: 'HOME',
  End: 'END',
  PageUp: 'PAGEUP',
  PageDown: 'PAGEDOWN',
  ArrowUp: 'UP',
  ArrowDown: 'DOWN',
  ArrowLeft: 'LEFT',
  ArrowRight: 'RIGHT',
  ' ': 'SPACE',
}

export function frameViewerKeyFromEvent(event: {
  key: string
  ctrlKey: boolean
  altKey: boolean
  metaKey: boolean
  shiftKey: boolean
}): FrameViewerKey | null {
  const chorded = event.ctrlKey || event.altKey || event.metaKey
  const named = NAMED_KEYS[event.key] ?? (/^F\d{1,2}$/.test(event.key) ? event.key : undefined)
  if (!named && [...event.key].length !== 1) return null
  if (!named && !chorded) return { type: 'text', text: event.key }
  const keys: string[] = []
  if (event.ctrlKey) keys.push('CTRL')
  if (event.altKey) keys.push('ALT')
  if (event.metaKey) keys.push('META')
  if (event.shiftKey && (named !== undefined || chorded)) keys.push('SHIFT')
  keys.push(named ?? event.key.toLowerCase())
  return { type: 'key', keys }
}

function fractionOf(event: MouseEvent<HTMLElement> | WheelEvent<HTMLElement>): { x: number; y: number } | null {
  const rect = event.currentTarget.getBoundingClientRect()
  if (rect.width <= 0 || rect.height <= 0) return null
  const clamp = (value: number): number => Math.min(1, Math.max(0, value))
  return { x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height) }
}

export function FrameViewer(props: FrameViewerProps) {
  if (!props.open) return null
  const labels = { close: 'Close', waiting: 'Waiting for the first frame…', ...props.labels }
  const interaction = props.interaction
  const pointer = (button: 'left' | 'right') => (event: MouseEvent<HTMLElement>) => {
    const point = fractionOf(event)
    if (!point) return
    event.preventDefault()
    interaction?.onClick({ ...point, button, clickCount: Math.min(3, Math.max(1, event.detail || 1)) })
  }
  const imageHandlers = interaction
    ? {
        'data-interactive': 'true',
        draggable: false,
        onClick: pointer('left'),
        onContextMenu: pointer('right'),
        onWheel: (event: WheelEvent<HTMLElement>) => {
          const point = fractionOf(event)
          if (point) interaction.onScroll({ ...point, deltaX: event.deltaX, deltaY: -event.deltaY })
        },
      }
    : {}
  return createElement(
    'div',
    {
      role: 'dialog',
      'aria-modal': true,
      'aria-label': props.title,
      'data-live': props.live ? 'true' : 'false',
      className: props.classNames?.root,
      ...(interaction
        ? {
            tabIndex: 0,
            onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
              const key = frameViewerKeyFromEvent(event)
              if (!key) return
              event.preventDefault()
              interaction.onKey(key)
            },
          }
        : {}),
    },
    createElement(
      'header',
      { className: props.classNames?.header },
      createElement('strong', null, props.title),
      props.subtitle ? createElement('span', null, props.subtitle) : null,
      props.actions ?? null,
      createElement('button', { type: 'button', 'aria-label': labels.close, onClick: props.onClose, className: props.classNames?.closeButton }, '×'),
    ),
    createElement(
      'div',
      { className: props.classNames?.body },
      props.src
        ? createElement('img', { src: props.src, alt: props.title, className: props.classNames?.image, ...imageHandlers })
        : createElement('p', null, labels.waiting),
    ),
  )
}
