import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from 'react'
import { ChevronDown, ChevronUp, GripHorizontal, PanelRight, PictureInPicture2, X } from 'lucide-react'
import { useAppStore, type FloatingWindowId } from '../store'

interface FloatingWindowProps {
  id: FloatingWindowId
  title: string
  subtitle?: string
  icon?: ReactNode
  badge?: ReactNode
  headerExtra?: ReactNode
  minWidth?: number
  minHeight?: number
  maxWidth?: number
  maxHeight?: number
  allowCollapse?: boolean
  allowResize?: boolean
  allowModeToggle?: boolean
  dockedWidthOverride?: number
  onDockedResizeStart?: () => void
  onClose?: () => void
  className?: string
  bodyClassName?: string
  children: ReactNode
}

function getWorkspaceBounds(el: HTMLElement | null) {
  const parent = el?.closest('.workspace-main') as HTMLElement | null
  if (parent) {
    return {
      width: parent.clientWidth,
      height: parent.clientHeight,
    }
  }
  return {
    width: typeof window !== 'undefined' ? window.innerWidth : 1280,
    height: typeof window !== 'undefined' ? window.innerHeight - 64 : 800,
  }
}

export function FloatingWindow({
  id,
  title,
  subtitle,
  icon,
  badge,
  headerExtra,
  minWidth = 220,
  minHeight = 140,
  maxWidth = 860,
  maxHeight = 880,
  allowCollapse = true,
  allowResize = true,
  allowModeToggle = false,
  dockedWidthOverride,
  onDockedResizeStart,
  onClose,
  className = '',
  bodyClassName = '',
  children,
}: FloatingWindowProps) {
  const layout = useAppStore((state) => state.windowLayouts[id])
  const updateWindowLayout = useAppStore((state) => state.updateWindowLayout)
  const bringWindowToFront = useAppStore((state) => state.bringWindowToFront)

  const rootRef = useRef<HTMLElement>(null)
  const [dragging, setDragging] = useState(false)
  const [resizing, setResizing] = useState(false)
  const [viewportTick, setViewportTick] = useState(0)

  const isDocked = allowModeToggle && layout.mode === 'docked'

  useEffect(() => {
    const onResize = () => setViewportTick((tick) => tick + 1)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  // Compute safe clamped geometry inside .workspace-main
  const bounds = getWorkspaceBounds(rootRef.current)
  const safeWidth = Math.min(maxWidth, Math.max(minWidth, layout.width))
  const safeHeight = Math.min(maxHeight, Math.max(minHeight, layout.height))
  const clampedWidth = Math.min(safeWidth, Math.max(minWidth, bounds.width - 16))
  const clampedHeight = Math.min(safeHeight, Math.max(minHeight, bounds.height - 16))
  const maxX = Math.max(8, bounds.width - clampedWidth - 8)
  const maxY = Math.max(8, bounds.height - (layout.collapsed ? 52 : Math.min(clampedHeight, 120)) - 8)
  const clampedX = Math.min(Math.max(8, layout.x), maxX)
  const clampedY = Math.min(Math.max(8, layout.y), maxY)
  void viewportTick

  function handlePointerDownDrag(event: ReactPointerEvent<HTMLDivElement>) {
    if (isDocked || event.button !== 0) return
    const target = event.target as HTMLElement
    if (target.closest('button, a, input, select, textarea, [data-no-drag]')) return

    event.preventDefault()
    bringWindowToFront(id)
    setDragging(true)

    const startX = event.clientX
    const startY = event.clientY
    const originX = clampedX
    const originY = clampedY
    const currentBounds = getWorkspaceBounds(rootRef.current)

    const onMove = (moveEvent: PointerEvent) => {
      const dx = moveEvent.clientX - startX
      const dy = moveEvent.clientY - startY
      const nextMaxX = Math.max(8, currentBounds.width - clampedWidth - 8)
      const nextMaxY = Math.max(8, currentBounds.height - (layout.collapsed ? 52 : 72) - 8)
      const nx = Math.min(Math.max(8, originX + dx), nextMaxX)
      const ny = Math.min(Math.max(8, originY + dy), nextMaxY)
      updateWindowLayout(id, { x: Math.round(nx), y: Math.round(ny) })
    }

    const onUp = () => {
      setDragging(false)
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }

    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  function handlePointerDownResize(
    event: ReactPointerEvent<HTMLDivElement>,
    direction: 'e' | 's' | 'se' | 'w',
  ) {
    if (event.button !== 0) return
    event.preventDefault()
    event.stopPropagation()
    bringWindowToFront(id)
    setResizing(true)
    if (direction === 'w') {
      onDockedResizeStart?.()
      document.body.classList.add('resizing')
    }

    const startX = event.clientX
    const startY = event.clientY
    const originWidth = isDocked ? dockedWidthOverride || layout.width : clampedWidth
    const originHeight = clampedHeight
    const currentBounds = getWorkspaceBounds(rootRef.current)

    const onMove = (moveEvent: PointerEvent) => {
      const dx = moveEvent.clientX - startX
      const dy = moveEvent.clientY - startY
      const patch: { width?: number; height?: number } = {}

      if (direction === 'w') {
        const nextW = Math.min(
          Math.min(maxWidth, currentBounds.width - 24),
          Math.max(minWidth, originWidth - dx),
        )
        patch.width = Math.round(nextW)
      } else if (direction === 'e' || direction === 'se') {
        const availW = Math.max(minWidth, currentBounds.width - clampedX - 8)
        const nextW = Math.min(Math.min(maxWidth, availW), Math.max(minWidth, originWidth + dx))
        patch.width = Math.round(nextW)
      }

      if (direction === 's' || direction === 'se') {
        const availH = Math.max(minHeight, currentBounds.height - clampedY - 8)
        const nextH = Math.min(Math.min(maxHeight, availH), Math.max(minHeight, originHeight + dy))
        patch.height = Math.round(nextH)
      }

      updateWindowLayout(id, patch)
      if (direction === 'w') {
        window.dispatchEvent(new Event('resize'))
      }
    }

    const onUp = () => {
      setResizing(false)
      document.body.classList.remove('resizing')
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }

    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  function handleToggleMode() {
    if (!allowModeToggle) return
    bringWindowToFront(id)
    if (isDocked) {
      const currentBounds = getWorkspaceBounds(rootRef.current)
      const targetW = Math.min(maxWidth, Math.max(minWidth, dockedWidthOverride || layout.width))
      const targetH = Math.min(maxHeight, Math.max(minHeight, Math.min(currentBounds.height - 32, layout.height)))
      const targetX = Math.max(12, currentBounds.width - targetW - 24)
      updateWindowLayout(id, {
        mode: 'floating',
        collapsed: false,
        width: Math.round(targetW),
        height: Math.round(targetH),
        x: Math.round(targetX),
        y: 16,
      })
    } else {
      updateWindowLayout(id, {
        mode: 'docked',
        collapsed: false,
      })
    }
    window.setTimeout(() => window.dispatchEvent(new Event('resize')), 40)
  }

  const style = isDocked
    ? {
        width: dockedWidthOverride || clampedWidth,
        zIndex: layout.zIndex,
      }
    : {
        left: clampedX,
        top: clampedY,
        width: clampedWidth,
        height: layout.collapsed ? 'auto' : clampedHeight,
        zIndex: layout.zIndex,
      }

  return (
    <aside
      ref={rootRef}
      style={style}
      onPointerDownCapture={() => bringWindowToFront(id)}
      className={[
        'floating-window',
        isDocked ? 'is-docked' : 'is-floating',
        layout.collapsed && !isDocked ? 'is-collapsed' : '',
        dragging ? 'is-dragging' : '',
        resizing ? 'is-resizing' : '',
        className,
      ]
        .filter(Boolean)
        .join(' ')}
    >
      {isDocked && allowResize && (
        <div
          className="floating-win-resize-w"
          onPointerDown={(event) => handlePointerDownResize(event, 'w')}
          title="拖拽调整工作台宽度"
        />
      )}

      <header
        className={`floating-win-header ${!isDocked ? 'floating-win-drag-handle' : ''}`}
        onPointerDown={handlePointerDownDrag}
      >
        <div className="floating-win-title-group">
          {!isDocked && (
            <span className="floating-win-grip" aria-hidden="true">
              <GripHorizontal size={13} />
            </span>
          )}
          {icon && <span className="floating-win-icon">{icon}</span>}
          <div className="floating-win-headings">
            <div className="floating-win-title-row">
              <strong>{title}</strong>
              {badge !== undefined && badge !== null && <b className="floating-win-badge">{badge}</b>}
            </div>
            {subtitle && !layout.collapsed && <p className="floating-win-subtitle">{subtitle}</p>}
          </div>
        </div>

        <div className="floating-win-actions" data-no-drag="true">
          {headerExtra}
          {allowModeToggle && (
            <button
              type="button"
              className="floating-win-btn"
              onClick={handleToggleMode}
              title={isDocked ? '切换为自由悬浮窗口' : '停靠至右侧工作台'}
            >
              {isDocked ? <PictureInPicture2 size={14} /> : <PanelRight size={14} />}
            </button>
          )}
          {allowCollapse && !isDocked && (
            <button
              type="button"
              className="floating-win-btn"
              onClick={() => updateWindowLayout(id, { collapsed: !layout.collapsed })}
              title={layout.collapsed ? '展开窗口' : '折叠为胶囊'}
            >
              {layout.collapsed ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
            </button>
          )}
          {onClose && (
            <button type="button" className="floating-win-btn" onClick={onClose} title="关闭">
              <X size={14} />
            </button>
          )}
        </div>
      </header>

      {(!layout.collapsed || isDocked) && (
        <div className={`floating-win-body ${bodyClassName}`}>{children}</div>
      )}

      {!isDocked && !layout.collapsed && allowResize && (
        <>
          <div
            className="floating-win-resize-e"
            onPointerDown={(event) => handlePointerDownResize(event, 'e')}
          />
          <div
            className="floating-win-resize-s"
            onPointerDown={(event) => handlePointerDownResize(event, 's')}
          />
          <div
            className="floating-win-resize-se"
            onPointerDown={(event) => handlePointerDownResize(event, 'se')}
            title="拖拽缩放窗口"
          />
        </>
      )}
    </aside>
  )
}
