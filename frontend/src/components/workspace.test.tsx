import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AuthScreen } from './AuthScreen'
import { useAppStore } from '../store'

vi.mock('../store', async importOriginal => {
  const { useAppStore: store } = await importOriginal<typeof import('../store')>()
  const select = <T,>(selector: (state: ReturnType<typeof store.getState>) => T) => selector(store.getState())
  return { useAppStore: Object.assign(select, store) }
})

afterEach(() => {
  vi.unstubAllEnvs()
  useAppStore.setState(useAppStore.getInitialState(), true)
})

describe('工作台入口', () => {
  it('keeps sign-in and local entry accessible', () => {
    vi.stubEnv('VITE_PORTFOLIO_MODE', 'false')
    const html = renderToStaticMarkup(<AuthScreen onAuthenticated={async () => {}} onLocal={() => {}} />)
    expect(html).toContain('进入本地工作台')
    expect(html).toContain('type="password"')
  })

  it('preserves the standalone portfolio without a password form', () => {
    vi.stubEnv('VITE_PORTFOLIO_MODE', 'true')
    const html = renderToStaticMarkup(<AuthScreen onAuthenticated={async () => {}} onLocal={() => {}} />)
    expect(html).toContain('立即进入体验')
    expect(html).not.toContain('type="password"')
  })
})
