import { useEffect, useRef } from 'react'

// Stylised relief on the welcome screen. Coordinates are illustrative only.
function relief(x: number, z: number) {
  const ridge = (u: number, v: number, spread: number) =>
    Math.exp(-((x - u) ** 2 + (z - v) ** 2) / spread)
  const folds = Math.sin(x * 9 + z * 4) * 0.09 + Math.cos(x * 24 - z * 22) * 0.028
  const peaks = ridge(0.8, 0.3, 0.07) + 0.55 * ridge(0.54, 0.43, 0.034)
    + 0.57 * ridge(0.08, 0.69, 0.06) + 0.72 * ridge(1, 0.92, 0.07)
  return peaks * (0.9 + folds + Math.sin(x * 53 + z * 21 + folds * 15) * 0.021)
}

export function Terrain() {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const el = canvas.current
    if (!el) return
    const paint = () => {
      const ctx = el.getContext('2d')
      if (!ctx) return
      const w = el.clientWidth, h = el.clientHeight
      const scale = Math.min(window.devicePixelRatio || 1, 2)
      el.width = w * scale
      el.height = h * scale
      ctx.scale(scale, scale)
      const light = ctx.createLinearGradient(0, h * 0.42, 0, h)
      light.addColorStop(0, '#bcf9dc')
      light.addColorStop(0.44, '#5ac9b0')
      light.addColorStop(1, '#235b5b')
      for (let row = 0; row <= 145; row++) {
        const z = row / 145
        ctx.beginPath()
        for (let col = 0; col <= 320; col++) {
          const x = col / 320
          const y = 0.69 + z * 0.45 - relief(x, z) * 0.39 - 0.1 * x
          ctx.lineTo(w * x, h * y)
        }
        ctx.lineTo(w, h)
        ctx.lineTo(0, h)
        ctx.fillStyle = '#0a3136'
        ctx.fill()
        ctx.strokeStyle = light
        ctx.globalAlpha = row % 8 === 0 ? 0.89 : 0.48
        ctx.lineWidth = row % 8 === 0 ? 1.35 : 0.8
        ctx.stroke()
        ctx.globalAlpha = 1
      }
      for (const [x, z, label] of [[0.79, 0.29, 'A'], [0.53, 0.48, 'B'], [0.24, 0.71, 'C']] as const) {
        const px = x * w, py = (0.69 + z * 0.45 - relief(x, z) * 0.39 - 0.1 * x) * h
        ctx.strokeStyle = '#f5c379'
        ctx.fillStyle = '#f5c379'
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(px, py - 42)
        ctx.lineTo(px, py)
        ctx.stroke()
        ctx.beginPath()
        ctx.arc(px, py, 4, 0, 2 * Math.PI)
        ctx.fill()
        ctx.beginPath()
        ctx.arc(px, py, 9, 0, 2 * Math.PI)
        ctx.stroke()
        ctx.font = '12px monospace'
        ctx.fillText(label, px - 3, py - 50)
      }
    }
    const observer = new ResizeObserver(paint)
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return <canvas className="atlas-relief" ref={canvas} aria-hidden="true" />
}
