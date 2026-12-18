// The two choices that apply to every page: which region and which week.
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react"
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

const ScopeContext = createContext<Scope | null>(null)
const ALL = "All regions"

export function ScopeProvider({ children }: { children: ReactNode }) {
  const metaQuery = useQuery({ queryKey: ["meta"], queryFn: () => get<Meta>("/meta") })
  const meta = metaQuery.data
  const [week, setWeekState] = useState<string | undefined>(() => localStorage.getItem("zenvo.week") ?? undefined)
  const [region, setRegionState] = useState<string>(() => localStorage.getItem("zenvo.region") ?? ALL)

  // Forget a week or region that the open dataset does not have.
  useEffect(() => {
    if (!meta?.weeks?.length) return
    if (!week || !meta.weeks.some((w) => w.value === week)) setWeekState(meta.weeks[0].value)
    if (meta.regions && !meta.regions.some((r) => r.value === region)) setRegionState(ALL)
  }, [meta, week, region])

  const value = useMemo<Scope>(() => {
    const setWeek = (w: string) => {
      localStorage.setItem("zenvo.week", w)
      setWeekState(w)
    }
    const setRegion = (r: string) => {
      localStorage.setItem("zenvo.region", r)
      setRegionState(r)
    }
    const validWeek = meta?.weeks?.some((w) => w.value === week) ? week : meta?.weeks?.[0]?.value
    return {
      meta,
      loading: metaQuery.isLoading,
      week: validWeek,
      region,
      setWeek,
      setRegion,
      weekLabel: meta?.weeks?.find((w) => w.value === validWeek)?.label ?? "",
      regionLabel: meta?.regions?.find((r) => r.value === region)?.label ?? "Every region",
    }
  }, [meta, metaQuery.isLoading, week, region])

  return <ScopeContext.Provider value={value}>{children}</ScopeContext.Provider>
}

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
