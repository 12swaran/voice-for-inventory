import { useEffect, useState } from "react"
import type { MessageFilters } from "@/hooks/use-messages"

export type Filters = {
  q: string
  when: "week" | "all" | "range"
  start: string
  end: string
  store: string
  team: string
  review: string
  actionable: string
  issue: string[]
  severity: string[]
  channel: string[]
  lang: string[]
}

const NO_FILTERS: Filters = {
  q: "", when: "week", start: "", end: "", store: "", team: "", review: "", actionable: "",
  issue: [], severity: [], channel: [], lang: [],
}

/** What the server needs, with empty choices left out. */
function toParams(f: Filters, preset: string): MessageFilters {
  return {
    preset, q: f.q.trim() || undefined, when: f.when, start: f.when === "range" ? f.start : undefined, end: f.when === "range" ? f.end : undefined,
    store: f.store || undefined, team: f.team || undefined, review: f.review || undefined, actionable: f.actionable || undefined,
    issue: f.issue.length ? f.issue : undefined, severity: f.severity.length ? f.severity : undefined,
    channel: f.channel.length ? f.channel : undefined, lang: f.lang.length ? f.lang : undefined,
  }
}

function useDebounced<T>(value: T, ms = 300): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms)
    return () => clearTimeout(t)
  }, [value, ms])
  return v
}

/** Holds the filter choices and gives back the debounced server parameters. */
export function useFilters(preset: string, initial: Partial<Filters> = {}) {
  const [filters, setFilters] = useState<Filters>({ ...NO_FILTERS, ...initial })
  const debounced = useDebounced(filters, 250)
  return { filters, setFilters, params: toParams(debounced, preset), reset: () => setFilters({ ...NO_FILTERS, when: initial.when ?? "week", review: initial.review ?? "" }) }
}
