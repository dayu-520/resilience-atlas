import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { AuthScreen } from './components/AuthScreen'
import { api, authToken } from './lib/api'
import { useAppStore } from './store'
import type { User } from './types'

const AppShell = lazy(() => import('./components/AppShell').then(m => ({ default: m.AppShell })))
const PlatformAdminDashboard = lazy(() => import('./components/PlatformAdminDashboard').then(m => ({ default: m.PlatformAdminDashboard })))

export default function App() {
  const [ready, setReady] = useState(false)
  const [localSession, setLocalSession] = useState(false)
  const user = useAppStore((state) => state.user)
  const setUser = useAppStore((state) => state.setUser)
  const setWorkspaces = useAppStore((state) => state.setWorkspaces)
  const setWorkspace = useAppStore((state) => state.setWorkspace)
  const setMode = useAppStore((state) => state.setMode)

  const enter = useCallback(async (userValue: User) => {
    if (userValue.is_admin) {
      setWorkspaces([])
      setWorkspace(null)
    } else {
      const workspaces = await api.workspaces()
      setWorkspaces(workspaces)
      setWorkspace(workspaces[0] || null)
    }
    setUser(userValue)
    setMode('shared')
    setLocalSession(false)
  }, [setMode, setUser, setWorkspace, setWorkspaces])

  useEffect(() => {
    document.documentElement.dataset.theme = localStorage.getItem('resilience_theme') || 'light'
    if (!authToken.get()) { setReady(true); return }
    api.me().then(enter).catch(() => authToken.clear()).finally(() => setReady(true))
  }, [enter])

  const loader = <div className="boot-screen" role="status"><span className="brand-mark"><i /><i /><i /></span><b>韧性云图</b><small>正在加载工作台</small></div>
  if (!ready) return loader
  if (!user && !localSession) return <AuthScreen onAuthenticated={enter} onLocal={() => { authToken.clear(); setMode('local'); setLocalSession(true) }} />
  const exit = () => { authToken.clear(); setUser(null); setWorkspaces([]); setWorkspace(null); setLocalSession(false) }
  return <Suspense fallback={loader}>
    {user?.is_admin ? <PlatformAdminDashboard onExit={exit} /> : <AppShell onExit={exit} />}
  </Suspense>
}
