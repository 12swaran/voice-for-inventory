import { ScopeContext } from "@/lib/scope"
// The two choices that apply to every page: which region and which week.
import { useMemo, useState, type ReactNode } from "react"
import { useQuery } from "@tanstack/react-query"
import { get, type Meta } from "@/lib/api"

const ALL = "All regions"

export function ScopeProvider({ children }: { children: ReactNode }) {
  const metaQuery = useQuery({ queryKey: ["meta"], queryFn: () => get<Meta>("/meta") })
  const meta = metaQuery.data
  const [week, setWeekState] = useState<string | undefined>(() => localStorage.getItem("zenvo.week") ?? undefined)
  const [region, setRegionState] = useState<string>(() => localStorage.getItem("zenvo.region") ?? ALL)

  const value = useMemo(() => {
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
      region: meta?.regions?.some((r) => r.value === region) ? region : ALL,
      setWeek,
      setRegion,
      weekLabel: meta?.weeks?.find((w) => w.value === validWeek)?.label ?? "",
      regionLabel: meta?.regions?.find((r) => r.value === region)?.label ?? "Every region",
    }
  }, [meta, metaQuery.isLoading, week, region])

  return <ScopeContext.Provider value={value}>{children}</ScopeContext.Provider>
}
