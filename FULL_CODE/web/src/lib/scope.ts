import { createContext, useContext } from "react"
import { useQuery } from "@tanstack/react-query"
import { get, type Meta } from "@/lib/api"

type Scope = {
  meta: Meta | undefined
  loading: boolean
  week: string | undefined
  region: string
  setWeek: (w: string) => void
  setRegion: (r: string) => void
  weekLabel: string
  regionLabel: string
}

export const ScopeContext = createContext<Scope | null>(null)
export function useScope() {
  const s = useContext(ScopeContext)
  if (!s) throw new Error("useScope outside ScopeProvider")
  return s
}

/** A query that reloads whenever the week or region changes. */
export function useScoped<T>(key: string, path: string, extra: Record<string, unknown> = {}, enabled = true) {
  const { week, region } = useScope()
  return useQuery({
    queryKey: [key, week, region, extra],
    queryFn: () => get<T>(path, { week, region, ...(extra as Record<string, string>) }),
    enabled: enabled && !!week,
    placeholderData: (prev) => prev,
  })
}
