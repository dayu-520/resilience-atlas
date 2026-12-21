import { useEffect, useRef, useState } from 'react'
import {
  BookOpen,
  ChevronDown,
  Database,
  Eye,
  EyeOff,
  Layers3,
  LogOut,
  Map as MapIcon,
  MapPin,
  Maximize2,
  Minimize2,
  Moon,
  Palette,
  RotateCcw,
  Settings,
  ShieldCheck,
  Sun,
  User as UserIcon,
  Users,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { api, authToken } from '../lib/api'
import { localRepository } from '../lib/localRepository'
import { useAppStore, type WorkbenchPanel } from '../store'
import type { Dataset } from '../types'
import { DataPanel } from './DataPanel'
import { FloatingWindow } from './FloatingWindow'
import { IdentifyCard } from './IdentifyCard'
import { LayerPanel } from './LayerPanel'
import { LiteraturePanel } from './LiteraturePanel'
import { MapCanvas, type MapCanvasHandle } from './MapCanvas'
import { ReviewCenterPanel } from './ReviewCenterPanel'
import { SettingsPanel } from './SettingsPanel'
import { StylePanel } from './StylePanel'
import { TeamPanel } from './TeamPanel'

interface Props {
  onExit: () => void
}

const panelInfo = {
  layers: { label: '图层', icon: Layers3 },
  data: { label: '数据', icon: Database },
  literature: { label: '文献', icon: BookOpen },
  review: { label: '审核', icon: ShieldCheck },
  style: { label: '制图', icon: Palette },
  team: { label: '管理', icon: Users },
  settings: { label: '设置', icon: Settings },
} as const

export function AppShell({ onExit }: Props) {
  const mapRef = useRef<MapCanvasHandle>(null)
  const user = useAppStore((state) => state.user)
  const workspaces = useAppStore((state) => state.workspaces)
  const workspace = useAppStore((state) => state.workspace)
  const mode = useAppStore((state) => state.mode)
  const layers = useAppStore((state) => state.layers)
  const activePanel = useAppStore((state) => state.activePanel)
  const pendingReviewCount = useAppStore((state) => state.pendingReviewCount)
  const busy = useAppStore((state) => state.busy)
  const notice = useAppStore((state) => state.notice)

  const setWorkspace = useAppStore((state) => state.setWorkspace)
  const setProjects = useAppStore((state) => state.setProjects)
  const setDatasets = useAppStore((state) => state.setDatasets)
  const setDocuments = useAppStore((state) => state.setDocuments)
  const setPendingReviewCount = useAppStore((state) => state.setPendingReviewCount)
  const setPanel = useAppStore((state) => state.setPanel)
  const setActiveLayer = useAppStore((state) => state.setActiveLayer)
  const toggleLayer = useAppStore((state) => state.toggleLayer)
  const notify = useAppStore((state) => state.notify)
  const identify = useAppStore((state) => state.identify)
  const setIdentify = useAppStore((state) => state.setIdentify)
  const windowLayouts = useAppStore((state) => state.windowLayouts)
  const resetWindowLayouts = useAppStore((state) => state.resetWindowLayouts)

  const [wideMode, setWideMode] = useState(false)
  const [online, setOnline] = useState(navigator.onLine)
  const [theme, setTheme] = useState<'light' | 'dark'>(() =>
    typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
  )

  useEffect(() => {
    if (typeof document === 'undefined') return
    const sync = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')
    sync()
    const observer = new MutationObserver(sync)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    return () => observer.disconnect()
  }, [])

  function toggleTheme() {
    const next = theme === 'dark' ? 'light' : 'dark'
    document.documentElement.dataset.theme = next
    localStorage.setItem('resilience_theme', next)
    setTheme(next)
  }

  const isWorkspaceAdmin = mode === 'shared' && workspace?.role === 'owner'
  const effectivePanelWidth = wideMode
    ? Math.min(760, Math.max(580, Math.round(window.innerWidth * 0.48)))
    : windowLayouts.drawer.width

  // Load workspace assets (datasets, projects, documents, and admin review badge)
  useEffect(() => {
    void (async () => {
      try {
        if (mode === 'local') {
          setDatasets(await localRepository.list())
          setProjects([])
          setDocuments([])
          setPendingReviewCount(0)
          return
        }
        if (!workspace) return
        const [datasetsRes, projectsRes, docsRes] = await Promise.all([
          api.datasets(workspace.id),
          api.projects(workspace.id).catch(() => []),
          api.documents(workspace.id).catch(() => []),
        ])
        setDatasets(datasetsRes)
        setProjects(projectsRes)
        setDocuments(docsRes)
        if (workspace.role === 'owner') {
          api
            .applications(workspace.id)
            .then((apps) => setPendingReviewCount(apps.length))
            .catch(() => setPendingReviewCount(0))
        } else {
          setPendingReviewCount(0)
        }
      } catch (error) {
        notify({ type: 'error', message: error instanceof Error ? error.message : '数据加载失败' })
      }
    })()
  }, [mode, notify, setDatasets, setDocuments, setPendingReviewCount, setProjects, workspace])

  useEffect(() => {
    const on = () => setOnline(true)
    const off = () => setOnline(false)
    window.addEventListener('online', on)
    window.addEventListener('offline', off)
    return () => {
      window.removeEventListener('online', on)
      window.removeEventListener('offline', off)
    }
  }, [])

  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => notify(null), 3600)
    return () => clearTimeout(timer)
  }, [notice, notify])

  useEffect(() => {
    const key = (event: KeyboardEvent) => {
      if (!event.ctrlKey || ['INPUT', 'TEXTAREA'].includes((event.target as HTMLElement).tagName)) return
      const value = event.key.toLowerCase()
      if (value === 'l') {
        event.preventDefault()
        setPanel('layers')
      }
      if (value === 'd') {
        event.preventDefault()
        setPanel('data')
      }
      if (value === 'u') {
        event.preventDefault()
        setPanel('data')
        setTimeout(() => document.querySelector<HTMLInputElement>('.upload-zone input')?.click(), 100)
      }
      if (value === 'm') {
        event.preventDefault()
        const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light'
        document.documentElement.dataset.theme = next
        localStorage.setItem('resilience_theme', next)
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [setPanel])


  function exit() {
    authToken.clear()
    onExit()
  }

  const navKeys: Array<Exclude<WorkbenchPanel, null | 'style' | 'review'>> = [
    'layers',
    'data',
    'literature',
    'team',
    'settings',
  ]

  const currentPanel = activePanel ? panelInfo[activePanel] : null
  const panelDescription =
    activePanel === 'style'
      ? '图层符号与渲染属性'
      : activePanel === 'data'
        ? '空间数据资产、数据分组与分析血缘'
        : activePanel === 'literature'
          ? '论文报告管理与可溯源 RAG 问答'
            : activePanel === 'review'
              ? '管理员专属：数据/文献入库审核与成员审批'
              : activePanel === 'layers'
                ? '当前地图中的工作图层'
                : activePanel === 'team'
                  ? '成员管理、内容管理与文献 AI 切片维护'
                  : '工作台偏好设置'

  const roleBadgeLabel =
    mode === 'local'
      ? '本地模式'
      : workspace?.role === 'owner'
        ? '管理员视图'
        : '成员视图'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-brand">
          <span className="brand-mark small">
            <i />
            <i />
            <i />
          </span>
          <div>
            <b>韧性云图</b>
            <span>ATLAS · DATA · LITERATURE</span>
          </div>
        </div>
        <div className="topbar-divider" />
        <button
          className="workspace-switch"
          disabled={!workspaces.length}
          onClick={() => {
            const index = workspaces.findIndex((item) => item.id === workspace?.id)
            if (workspaces.length > 1) setWorkspace(workspaces[(index + 1) % workspaces.length])
          }}
        >
          <span className="workspace-icon">
            <MapIcon />
          </span>
          <span>
            <small>当前工作室</small>
            <b>{workspace?.name || '本地工作台'}</b>
          </span>
          {workspaces.length > 1 && <ChevronDown />}
        </button>
        <span className={`role-view-pill ${mode === 'local' ? 'local' : workspace?.role || 'viewer'}`}>
          {isWorkspaceAdmin ? <ShieldCheck /> : <UserIcon />}
          {roleBadgeLabel}
        </span>
        <div className="topbar-spacer" />
        <span className={`connection ${online ? '' : 'offline'}`}>
          {online ? <Wifi /> : <WifiOff />}
          {mode === 'local' ? '本地模式' : online ? '团队已连接' : '网络已断开'}
        </span>
        <nav className="top-actions">
          {navKeys.map((key) => {
            const Icon = panelInfo[key].icon
            return (
              <button
                key={key}
                className={activePanel === key ? 'active' : ''}
                onClick={() => setPanel(activePanel === key ? null : key)}
                title={panelInfo[key].label}
              >
                <Icon />
                <span>{panelInfo[key].label}</span>
                {key === 'team' && isWorkspaceAdmin && pendingReviewCount > 0 && (
                  <em className="nav-badge">{pendingReviewCount > 99 ? '99+' : pendingReviewCount}</em>
                )}
              </button>
            )
          })}
        </nav>
        <button
          type="button"
          className="topbar-theme-btn"
          title={theme === 'dark' ? '切换陶瓷浅白主题 (Ctrl+M)' : '切换曜石钛黑主题 (Ctrl+M)'}
          onClick={toggleTheme}
        >
          {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
        </button>
        <button
          type="button"
          className="topbar-reset-btn"
          title="复位所有悬浮窗口位置"
          onClick={() => {
            setWideMode(false)
            resetWindowLayouts()
            notify({ type: 'info', message: '已复位所有悬浮窗口布局' })
          }}
        >
          <RotateCcw size={15} />
          <span>复位窗口</span>
        </button>
        <button className="user-menu" title="退出" onClick={exit}>
          <span>{user?.display_name.slice(0, 1).toUpperCase() || '本'}</span>
          <div>
            <b>{user?.display_name || '本地用户'}</b>
            <small>{workspace?.role === 'owner' ? '管理员' : workspace?.role === 'editor' ? '研究员' : workspace?.role || '仅此设备'}</small>
          </div>
          <LogOut />
        </button>
      </header>
      <main className="workspace-main">
        <MapCanvas ref={mapRef} />
        <FloatingWindow
          id="toc"
          title="图层控制"
          icon={<Layers3 size={14} />}
          badge={layers.length}
          minWidth={220}
          minHeight={140}
          maxWidth={420}
          maxHeight={520}
          className="floating-toc-win"
        >
          <div className="floating-toc-body">
            {!layers.length ? (
              <p className="floating-toc-empty">暂无加载图层</p>
            ) : (
              <div className="floating-toc-list">
                {layers.map((item) => (
                  <button
                    key={item.dataset.id}
                    onClick={() => {
                      setActiveLayer(item.dataset.id)
                      setPanel('style')
                    }}
                  >
                    <i
                      className={item.dataset.type}
                      style={{ background: item.dataset.type === 'vector' ? item.style.singleColor : undefined }}
                    />
                    <span>{item.dataset.name}</span>
                    <em
                      onClick={(event) => {
                        event.stopPropagation()
                        toggleLayer(item.dataset.id)
                      }}
                    >
                      {item.visible ? <Eye /> : <EyeOff />}
                    </em>
                  </button>
                ))}
              </div>
            )}
          </div>
        </FloatingWindow>

        {identify && (
          <FloatingWindow
            id="identify"
            title={
              identify.region
                ? `${identify.region.parent ? `${identify.region.parent} · ` : ''}${identify.region.name}`
                : '当前位置 · 空间识别'
            }
            subtitle={`${identify.point.lng.toFixed(4)}, ${identify.point.lat.toFixed(4)}`}
            icon={<MapPin size={14} />}
            badge={identify.datasets.length}
            minWidth={270}
            minHeight={180}
            maxWidth={480}
            maxHeight={560}
            onClose={() => setIdentify(null)}
            className="floating-identify-win"
          >
            <IdentifyCard />
          </FloatingWindow>
        )}

        {/* Full-Viewport Immersive Literature Research Studio Overlay (keeps MapCanvas mounted beneath) */}
        <div
          className="lit-studio-overlay"
          style={{ display: activePanel === 'literature' ? 'flex' : 'none' }}
          aria-hidden={activePanel !== 'literature'}
        >
          <LiteraturePanel onBackToMap={() => setPanel(null)} />
        </div>

        <div style={{ display: activePanel && activePanel !== 'literature' && currentPanel ? 'contents' : 'none' }}>
          <FloatingWindow
            id="drawer"
            title={currentPanel?.label || ''}
            subtitle={panelDescription}
            icon={currentPanel ? <currentPanel.icon size={16} /> : null}
            allowModeToggle
            allowResize
            minWidth={340}
            minHeight={360}
            maxWidth={860}
            maxHeight={920}
            dockedWidthOverride={effectivePanelWidth}
            onDockedResizeStart={() => setWideMode(false)}
            onClose={() => setPanel(null)}
            className="right-panel-win"
            bodyClassName="right-panel-win-body"
            headerExtra={
              windowLayouts.drawer.mode === 'docked' ? (
                <button
                  type="button"
                  className="floating-win-btn"
                  onClick={() => setWideMode((prev) => !prev)}
                  title={wideMode ? '恢复标准宽度' : '加宽面板（适合阅读图表/代码）'}
                >
                  {wideMode ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
                </button>
              ) : null
            }
          >
            {activePanel === 'layers' && (
              <LayerPanel
                onZoom={(dataset: Dataset) => mapRef.current?.zoomToDataset(dataset)}
              />
            )}
            {activePanel === 'data' && <DataPanel />}
            {activePanel === 'style' && <StylePanel />}
            {activePanel === 'review' && isWorkspaceAdmin && (
              <ReviewCenterPanel onZoomDataset={(dataset) => mapRef.current?.zoomToDataset(dataset)} />
            )}
            {activePanel === 'team' && (
              <TeamPanel onZoomDataset={(dataset: Dataset) => mapRef.current?.zoomToDataset(dataset)} />
            )}
            {activePanel === 'settings' && <SettingsPanel />}
          </FloatingWindow>
        </div>
      </main>
      {notice && (
        <div className={`toast ${notice.type}`}>
          <span>{notice.message}</span>
          <button onClick={() => notify(null)}>
            <X />
          </button>
        </div>
      )}
      {busy && (
        <div className="busy-overlay">
          <div className="loader-orbit">
            <i />
            <i />
            <i />
          </div>
          <b>{busy}</b>
          <span>正在解析投影、构建空间索引并生成预览</span>
        </div>
      )}
    </div>
  )
}
