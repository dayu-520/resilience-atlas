import { Database, Moon, MousePointer2, Sun } from 'lucide-react'
import { useEffect, useState } from 'react'

export function SettingsPanel() {
  const [theme, setTheme] = useState(
    typeof document !== 'undefined' ? document.documentElement.dataset.theme || 'light' : 'light',
  )

  useEffect(() => {
    if (typeof document === 'undefined') return
    const sync = () => setTheme(document.documentElement.dataset.theme || 'light')
    const observer = new MutationObserver(sync)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    return () => observer.disconnect()
  }, [])

  function change(next: string) {
    document.documentElement.dataset.theme = next
    localStorage.setItem('resilience_theme', next)
    setTheme(next)
  }

  return (
    <div className="panel-body settings-panel">
      <section className="control-section">
        <div className="control-title">
          <b>界面主题</b>
          <span>支持实时切换</span>
        </div>
        <div className="theme-choices">
          <button type="button" className={theme === 'light' ? 'active' : ''} onClick={() => change('light')}>
            <Sun />
            <b>陶瓷浅白</b>
            <span>柔雾瓷白 · 极简玻璃</span>
          </button>
          <button type="button" className={theme === 'dark' ? 'active' : ''} onClick={() => change('dark')}>
            <Moon />
            <b>曜石钛黑</b>
            <span>哑光曜石 · 拉丝钛银</span>
          </button>
        </div>
      </section>
      <section className="control-section">
        <div className="control-title">
          <b>地图交互</b>
        </div>
        <div className="instruction-list">
          <div>
            <MousePointer2 />
            <span>
              <b>双击地图</b>
              <small>识别行政区，并查找该区域内的数据</small>
            </span>
          </div>
          <div>
            <MousePointer2 />
            <span>
              <b>右键地图</b>
              <small>清除行政区高亮与识别结果</small>
            </span>
          </div>
        </div>
      </section>
      <div className="about-card">
        <span className="brand-mark small">
          <i />
          <i />
          <i />
        </span>
        <div>
          <b>韧性云图 2.0</b>
          <span>空间数据共享、科研文献 RAG 与知识图谱工作台</span>
        </div>
        <Database />
      </div>
    </div>
  )
}
