import { useEffect, useRef } from 'react'

interface SpherePoint {
  x: number
  y: number
  z: number
  size: number
  phase: number
  speed: number
  accent: boolean
  hubIndex: number
}

interface GeodeticArc {
  from: number
  to: number
  lift: number
  phase: number
  speed: number
  tone: 'gold' | 'accent'
}

interface AmbientDust {
  x: number
  y: number
  vx: number
  vy: number
  radius: number
  alpha: number
  phase: number
  gold: boolean
}

interface Palette {
  auroraInner: string
  auroraMid: string
  auroraEdge: string
  ringStroke: string
  graticuleStroke: string
  dotPrimary: [number, number, number]
  dotAccent: [number, number, number]
  hubGlow: string
  arcGold: string
  arcAccent: string
  pulseGold: string
  pulseAccent: string
  dustGold: [number, number, number]
  dustAccent: [number, number, number]
}

const LIGHT_PALETTE: Palette = {
  auroraInner: 'rgba(255, 255, 255, 0.72)',
  auroraMid: 'rgba(182, 190, 206, 0.24)',
  auroraEdge: 'rgba(232, 234, 238, 0)',
  ringStroke: 'rgba(50, 52, 56, 0.12)',
  graticuleStroke: 'rgba(84, 92, 108, 0.09)',
  dotPrimary: [62, 66, 74],
  dotAccent: [138, 125, 106],
  hubGlow: 'rgba(50, 52, 56, 0.28)',
  arcGold: 'rgba(128, 115, 96, 0.34)',
  arcAccent: 'rgba(72, 78, 90, 0.24)',
  pulseGold: '#323438',
  pulseAccent: '#7d7364',
  dustGold: [96, 102, 114],
  dustAccent: [148, 138, 122],
}

const DARK_PALETTE: Palette = {
  auroraInner: 'rgba(236, 238, 242, 0.085)',
  auroraMid: 'rgba(164, 174, 192, 0.055)',
  auroraEdge: 'rgba(12, 13, 16, 0)',
  ringStroke: 'rgba(236, 238, 242, 0.14)',
  graticuleStroke: 'rgba(180, 188, 202, 0.09)',
  dotPrimary: [224, 228, 235],
  dotAccent: [199, 184, 160],
  hubGlow: 'rgba(236, 238, 242, 0.38)',
  arcGold: 'rgba(212, 198, 174, 0.32)',
  arcAccent: 'rgba(192, 200, 214, 0.24)',
  pulseGold: '#eceef2',
  pulseAccent: '#d6c7ae',
  dustGold: [208, 214, 224],
  dustAccent: [184, 172, 152],
}

function readIsDark(): boolean {
  if (typeof document === 'undefined') return false
  return document.documentElement.dataset.theme === 'dark'
}

export function ParticleCanvas() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || typeof window === 'undefined') return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let isDark = readIsDark()
    const observer = new MutationObserver(() => {
      isDark = readIsDark()
    })
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    })

    // Generate Fibonacci sphere points
    const POINT_COUNT = 420
    const goldenAngle = Math.PI * (3 - Math.sqrt(5))
    const points: SpherePoint[] = []
    const hubIndices: number[] = []

    for (let i = 0; i < POINT_COUNT; i += 1) {
      const y = 1 - (i / (POINT_COUNT - 1)) * 2
      const r = Math.sqrt(Math.max(0, 1 - y * y))
      const theta = goldenAngle * i
      const x = Math.cos(theta) * r
      const z = Math.sin(theta) * r
      const isHub = i % 29 === 7 && Math.abs(y) < 0.82
      let hubIndex = -1
      if (isHub && hubIndices.length < 14) {
        hubIndex = hubIndices.length
        hubIndices.push(i)
      }
      points.push({
        x,
        y,
        z,
        size: isHub ? 2.8 : 1.05 + ((i * 17) % 10) * 0.11,
        phase: (i * 0.73) % (Math.PI * 2),
        speed: 0.9 + ((i * 13) % 7) * 0.18,
        accent: i % 5 === 0 || (isHub && hubIndex % 2 === 1),
        hubIndex,
      })
    }

    // Build curved geodetic arcs between hubs
    const arcs: GeodeticArc[] = []
    for (let i = 0; i < hubIndices.length; i += 1) {
      const nextA = (i + 3) % hubIndices.length
      const nextB = (i + 5) % hubIndices.length
      arcs.push({
        from: hubIndices[i],
        to: hubIndices[nextA],
        lift: 1.24 + (i % 3) * 0.08,
        phase: (i * 0.19) % 1,
        speed: 0.13 + (i % 4) * 0.025,
        tone: i % 2 === 0 ? 'gold' : 'accent',
      })
      if (i % 3 === 0) {
        arcs.push({
          from: hubIndices[i],
          to: hubIndices[nextB],
          lift: 1.32,
          phase: (i * 0.37 + 0.5) % 1,
          speed: 0.11,
          tone: 'accent',
        })
      }
    }

    // Ambient floating micro-particles
    const dust: AmbientDust[] = Array.from({ length: 64 }, (_, i) => ({
      x: ((i * 73.13) % 100) / 100,
      y: ((i * 41.77) % 100) / 100,
      vx: (((i * 19) % 11) - 5) * 0.000042,
      vy: -0.00004 - ((i * 7) % 5) * 0.000018,
      radius: 0.9 + (i % 4) * 0.55,
      alpha: 0.18 + (i % 5) * 0.1,
      phase: (i * 1.1) % (Math.PI * 2),
      gold: i % 3 !== 0,
    }))

    let width = 0
    let height = 0
    let dpr = 1

    const resize = () => {
      const rect = canvas.getBoundingClientRect()
      width = Math.max(1, rect.width)
      height = Math.max(1, rect.height)
      dpr = Math.min(window.devicePixelRatio || 1, 2)
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }

    resize()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(resize) : null
    ro?.observe(canvas)
    window.addEventListener('resize', resize)

    // Smooth mouse-reactive tilt
    let pointerX = 0
    let pointerY = 0
    let smoothX = 0
    let smoothY = 0

    const onPointerMove = (e: PointerEvent) => {
      pointerX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2
      pointerY = (e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2
    }
    const onPointerLeave = () => {
      pointerX = 0
      pointerY = 0
    }
    window.addEventListener('pointermove', onPointerMove, { passive: true })
    window.addEventListener('pointerleave', onPointerLeave, { passive: true })

    let rafId = 0
    let lastTime = performance.now()
    let rotY = 0.4

    const project = (
      px: number,
      py: number,
      pz: number,
      cosY: number,
      sinY: number,
      cosX: number,
      sinX: number,
      cx: number,
      cy: number,
      globeRadius: number,
    ) => {
      const x1 = px * cosY - pz * sinY
      const z1 = px * sinY + pz * cosY
      const y2 = py * cosX - z1 * sinX
      const z2 = py * sinX + z1 * cosX
      const fov = 3.1
      const scale = fov / (fov - z2)
      return {
        sx: cx + x1 * globeRadius * scale,
        sy: cy + y2 * globeRadius * scale,
        z: z2,
        scale,
      }
    }

    const render = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000)
      lastTime = now
      const t = now * 0.001

      smoothX += (pointerX - smoothX) * Math.min(1, dt * 3.4)
      smoothY += (pointerY - smoothY) * Math.min(1, dt * 3.4)
      rotY += dt * 0.14

      const yaw = rotY + smoothX * 0.42
      const pitch = 0.24 + smoothY * 0.26
      const cosY = Math.cos(yaw)
      const sinY = Math.sin(yaw)
      const cosX = Math.cos(pitch)
      const sinX = Math.sin(pitch)

      const palette = isDark ? DARK_PALETTE : LIGHT_PALETTE

      ctx.clearRect(0, 0, width, height)

      // Position globe heroically on the left-center on wide screens, centered on narrow screens
      const isWide = width >= 920
      const cx = isWide ? width * 0.34 : width * 0.5
      const cy = isWide ? height * 0.52 : height * 0.34
      const globeRadius = Math.min(width * (isWide ? 0.26 : 0.38), height * 0.39, 320)

      // 1. Soft radial aurora backdrop glow
      const aurora = ctx.createRadialGradient(cx, cy, globeRadius * 0.08, cx, cy, globeRadius * 1.95)
      aurora.addColorStop(0, palette.auroraInner)
      aurora.addColorStop(0.52, palette.auroraMid)
      aurora.addColorStop(1, palette.auroraEdge)
      ctx.fillStyle = aurora
      ctx.fillRect(0, 0, width, height)

      // 2. Drifting ambient micro-particles
      for (const d of dust) {
        d.x = (d.x + d.vx * (dt * 60) + 1) % 1
        d.y = (d.y + d.vy * (dt * 60) + 1) % 1
        const px = d.x * width + smoothX * 14 * d.radius
        const py = d.y * height + smoothY * 10 * d.radius
        const twinkle = 0.55 + 0.45 * Math.sin(t * 1.6 + d.phase)
        const [r, g, b] = d.gold ? palette.dustGold : palette.dustAccent
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${(d.alpha * twinkle).toFixed(3)})`
        ctx.beginPath()
        ctx.arc(px, py, d.radius, 0, Math.PI * 2)
        ctx.fill()
      }

      // 3. Subtle latitude/longitude constellation rings
      ctx.save()
      ctx.lineWidth = 1
      ctx.strokeStyle = palette.graticuleStroke
      const latitudes = [-0.45, 0, 0.45]
      for (const lat of latitudes) {
        const ringR = Math.sqrt(1 - lat * lat)
        ctx.beginPath()
        const steps = 64
        for (let s = 0; s <= steps; s += 1) {
          const a = (s / steps) * Math.PI * 2
          const p = project(
            Math.cos(a) * ringR,
            lat,
            Math.sin(a) * ringR,
            cosY,
            sinY,
            cosX,
            sinX,
            cx,
            cy,
            globeRadius,
          )
          if (s === 0) ctx.moveTo(p.sx, p.sy)
          else ctx.lineTo(p.sx, p.sy)
        }
        ctx.stroke()
      }

      // Outer tilted orbital ring
      ctx.strokeStyle = palette.ringStroke
      ctx.lineWidth = 1.1
      ctx.beginPath()
      const orbitSteps = 96
      const tilt = 0.42
      const cosT = Math.cos(tilt)
      const sinT = Math.sin(tilt)
      for (let s = 0; s <= orbitSteps; s += 1) {
        const a = (s / orbitSteps) * Math.PI * 2 + t * 0.08
        const ox = Math.cos(a) * 1.28
        const oy = Math.sin(a) * sinT * 1.28
        const oz = Math.sin(a) * cosT * 1.28
        const p = project(ox, oy, oz, cosY, sinY, cosX, sinX, cx, cy, globeRadius)
        if (s === 0) ctx.moveTo(p.sx, p.sy)
        else ctx.lineTo(p.sx, p.sy)
      }
      ctx.stroke()
      ctx.restore()

      // 4. Project all sphere points
      const projected = points.map((pt, index) => {
        const p = project(pt.x, pt.y, pt.z, cosY, sinY, cosX, sinX, cx, cy, globeRadius)
        return { ...p, pt, index }
      })

      // 5. Geodetic arcs between spatial hubs + traveling luminous pulses
      for (const arc of arcs) {
        const a = points[arc.from]
        const b = points[arc.to]
        const pa = projected[arc.from]
        const pb = projected[arc.to]
        if (pa.z < -0.55 && pb.z < -0.55) continue

        // Midpoint lifted radially above sphere
        const mx = (a.x + b.x) * 0.5
        const my = (a.y + b.y) * 0.5
        const mz = (a.z + b.z) * 0.5
        const mLen = Math.hypot(mx, my, mz) || 1
        const ctrl = project(
          (mx / mLen) * arc.lift,
          (my / mLen) * arc.lift,
          (mz / mLen) * arc.lift,
          cosY,
          sinY,
          cosX,
          sinX,
          cx,
          cy,
          globeRadius,
        )

        const vis = Math.max(0.15, Math.min(1, ((pa.z + pb.z) * 0.5 + 0.85) / 1.5))
        ctx.save()
        ctx.globalAlpha = vis
        ctx.strokeStyle = arc.tone === 'gold' ? palette.arcGold : palette.arcAccent
        ctx.lineWidth = 1.15
        ctx.beginPath()
        ctx.moveTo(pa.sx, pa.sy)
        ctx.quadraticCurveTo(ctrl.sx, ctrl.sy, pb.sx, pb.sy)
        ctx.stroke()

        // Traveling telemetry pulse along the quadratic Bezier curve
        const u = (t * arc.speed + arc.phase) % 1
        const inv = 1 - u
        const bx = inv * inv * pa.sx + 2 * inv * u * ctrl.sx + u * u * pb.sx
        const by = inv * inv * pa.sy + 2 * inv * u * ctrl.sy + u * u * pb.sy
        const pulseColor = arc.tone === 'gold' ? palette.pulseGold : palette.pulseAccent
        ctx.fillStyle = pulseColor
        ctx.shadowColor = pulseColor
        ctx.shadowBlur = isDark ? 10 : 6
        ctx.beginPath()
        ctx.arc(bx, by, 2.2, 0, Math.PI * 2)
        ctx.fill()
        ctx.restore()
      }

      // 6. Depth-sorted sphere particles
      const sorted = [...projected].sort((a, b) => a.z - b.z)
      for (const item of sorted) {
        const depth = (item.z + 1) * 0.5 // 0 (back) -> 1 (front)
        const twinkle = 0.72 + 0.28 * Math.sin(t * item.pt.speed + item.pt.phase)
        const alpha = (0.14 + depth * 0.82) * twinkle
        const radius = item.pt.size * (0.58 + depth * 0.62)
        const [r, g, b] = item.pt.accent ? palette.dotAccent : palette.dotPrimary

        if (item.pt.hubIndex >= 0 && depth > 0.35) {
          // Outer luminous halo for hub nodes
          const halo = ctx.createRadialGradient(item.sx, item.sy, 0, item.sx, item.sy, radius * 4.4)
          halo.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${(alpha * 0.58).toFixed(3)})`)
          halo.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`)
          ctx.fillStyle = halo
          ctx.beginPath()
          ctx.arc(item.sx, item.sy, radius * 4.4, 0, Math.PI * 2)
          ctx.fill()

          // Crisp core ring
          ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${(alpha * 0.85).toFixed(3)})`
          ctx.lineWidth = 1
          ctx.beginPath()
          ctx.arc(item.sx, item.sy, radius * 1.65, 0, Math.PI * 2)
          ctx.stroke()
        }

        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`
        ctx.beginPath()
        ctx.arc(item.sx, item.sy, radius, 0, Math.PI * 2)
        ctx.fill()
      }

      rafId = window.requestAnimationFrame(render)
    }

    rafId = window.requestAnimationFrame(render)

    return () => {
      window.cancelAnimationFrame(rafId)
      observer.disconnect()
      ro?.disconnect()
      window.removeEventListener('resize', resize)
      window.removeEventListener('pointermove', onPointerMove)
      window.removeEventListener('pointerleave', onPointerLeave)
    }
  }, [])

  return <canvas ref={canvasRef} className="particle-globe-canvas" aria-hidden="true" />
}
