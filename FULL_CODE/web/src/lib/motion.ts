// Spring physics from the d3motion-pro skill (scripts/d3motion-core.js), as React hooks.
import { useEffect, useRef, useState } from "react"

export const SPRINGS = {
  follow: { stiffness: 900, damping: 50 },
  settle: { stiffness: 280, damping: 22 },
  soft: { stiffness: 260, damping: 24 },
  fade: { stiffness: 420, damping: 32 },
  // Critically damped (damping = 2·√stiffness): a number never passes its true value on the way there.
  count: { stiffness: 170, damping: 26.1 },
} as const

type Preset = keyof typeof SPRINGS

export function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches
}

/** A value that springs toward `target`. Starts at `from` on first render (0 = count up on arrival). */
export function useSpring(target: number, preset: Preset = "soft", from = 0): number {
  const [value, setValue] = useState(prefersReducedMotion() ? target : from)
  const state = useRef({ x: prefersReducedMotion() ? target : from, v: 0 })

  useEffect(() => {
    if (prefersReducedMotion()) {
      state.current = { x: target, v: 0 }
      return
    }
    const { stiffness, damping } = SPRINGS[preset]
    let frame = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.064, (now - last) / 1000)
      last = now
      const s = state.current
      const steps = Math.max(1, Math.ceil(dt / (1 / 120)))
      const h = dt / steps
      for (let i = 0; i < steps; i++) {
        const force = -stiffness * (s.x - target) - damping * s.v
        s.v += force * h
        s.x += s.v * h
      }
      const settled = Math.abs(s.x - target) < 0.01 && Math.abs(s.v) < 0.01
      if (settled) s.x = target
      setValue(s.x)
      if (!settled) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [target, preset])

  return prefersReducedMotion() ? target : value
}
