import { useEffect, useState, type ReactNode } from "react"
import { ChevronDown, Search, SlidersHorizontal, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Field, useMessages, type MessageFilters } from "@/components/message-list"
import type { Option } from "@/lib/api"
import { cn } from "@/lib/utils"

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

export const NO_FILTERS: Filters = {
  q: "", when: "week", start: "", end: "", store: "", team: "", review: "", actionable: "",
  issue: [], severity: [], channel: [], lang: [],
}

/** What the server needs, with empty choices left out. */
export function toParams(f: Filters, preset: string): MessageFilters {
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

function MultiPick({ label, options, value, onChange }: { label: string; options: Option[]; value: string[]; onChange: (v: string[]) => void }) {
  const shown = value.length === 0 ? "Any" : value.length === 1 ? options.find((o) => o.value === value[0])?.label ?? value[0] : `${value.length} chosen`
  return (
    <Field label={label}>
      <Popover>
        <PopoverTrigger render={<Button variant="outline" className="w-full justify-between font-normal" />}>
          <span className={cn("truncate", !value.length && "text-muted-foreground")}>{shown}</span>
          <ChevronDown className="opacity-50" />
        </PopoverTrigger>
        <PopoverContent className="max-h-72 w-64 overflow-auto p-1.5" align="start">
          {options.map((o) => {
            const on = value.includes(o.value)
            return (
              <label key={o.value} className="flex cursor-pointer items-center gap-2.5 rounded-md px-2 py-1.5 text-sm hover:bg-muted">
                <Checkbox checked={on} onCheckedChange={() => onChange(on ? value.filter((x) => x !== o.value) : [...value, o.value])} />
                {o.label}
              </label>
            )
          })}
          {!options.length && <p className="px-2 py-1.5 text-sm text-muted-foreground">Nothing to choose</p>}
        </PopoverContent>
      </Popover>
    </Field>
  )
}

function Pick({ label, options, value, onChange, any = "Any" }: { label: string; options: Option[]; value: string; onChange: (v: string) => void; any?: string }) {
  const items = [{ value: "", label: any }, ...options]
  return (
    <Field label={label}>
      <Select value={value} onValueChange={(v) => onChange(v ?? "")} items={items}>
        <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
        <SelectContent>{items.map((o) => <SelectItem key={o.value || "any"} value={o.value}>{o.label}</SelectItem>)}</SelectContent>
      </Select>
    </Field>
  )
}

const WHEN = [
  { value: "week", label: "This week" },
  { value: "all", label: "All weeks" },
  { value: "range", label: "Pick dates" },
]

export function FilterBar({ preset, state, showTeam = false, extra }: {
  preset: string
  state: ReturnType<typeof useFilters>
  showTeam?: boolean
  extra?: ReactNode
}) {
  const { filters: f, setFilters, params, reset } = state
  const set = <K extends keyof Filters>(k: K, v: Filters[K]) => setFilters((old) => ({ ...old, [k]: v }))
  const opts = useMessages(params, 1).data?.options
  const on = [f.store, f.team, f.review && f.review !== (preset === "review" ? "any" : ""), f.actionable].filter(Boolean).length
    + [f.issue, f.severity, f.channel, f.lang].filter((x) => x.length).length
  const [open, setOpen] = useState(false)

  return (
    <div className="space-y-3 rounded-xl border bg-card p-3 sm:p-4">
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative min-w-56 flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input value={f.q} onChange={(e) => set("q", e.target.value)} placeholder="Type a word, a store name or a reference" className="h-9 pl-9" aria-label="Search" />
        </div>
        <ToggleGroup value={[f.when]} onValueChange={(v) => v[0] && set("when", v[0] as Filters["when"])} variant="outline" spacing={0} aria-label="How far back">
          {WHEN.map((w) => <ToggleGroupItem key={w.value} value={w.value} className="h-9 px-3">{w.label}</ToggleGroupItem>)}
        </ToggleGroup>
        <Button variant="ghost" size="sm" className="h-9" onClick={reset}><X />Clear</Button>
      </div>
      {f.when === "range" && (
        <div className="flex flex-wrap items-end gap-3">
          <Field label="From"><Input type="date" value={f.start} min={opts?.first_day} max={opts?.last_day} onChange={(e) => set("start", e.target.value)} className="h-9 w-44" /></Field>
          <Field label="To"><Input type="date" value={f.end} min={opts?.first_day} max={opts?.last_day} onChange={(e) => set("end", e.target.value)} className="h-9 w-44" /></Field>
          {(!f.start || !f.end) && <p className="pb-2 text-sm text-muted-foreground">Pick a start and an end date.</p>}
        </div>
      )}
      <Collapsible open={open} onOpenChange={setOpen}>
        <CollapsibleTrigger render={<Button variant="ghost" size="sm" className="-ml-2 text-muted-foreground" />}>
          <SlidersHorizontal />{on ? `More filters (${on} on)` : "More filters"}
          <ChevronDown className={cn("transition-transform", open && "rotate-180")} />
        </CollapsibleTrigger>
        <CollapsibleContent className="panel-height">
          <div className="grid gap-3 pt-3 sm:grid-cols-2 lg:grid-cols-4">
            <Pick label="Store" any="All stores" options={opts?.stores ?? []} value={f.store} onChange={(v) => set("store", v)} />
            {showTeam && <Pick label="Team" any="Every team" options={(opts?.teams ?? []).map((t) => ({ value: t, label: t }))} value={f.team} onChange={(v) => set("team", v)} />}
            <Pick label="Why it needs checking" any="Everything" options={(opts?.reviews ?? []).filter((r) => r.value !== "all")} value={f.review} onChange={(v) => set("review", v)} />
            <Pick label="Clear action to take?" any="Either" options={[{ value: "yes", label: "Yes" }, { value: "no", label: "No" }]} value={f.actionable} onChange={(v) => set("actionable", v)} />
            <MultiPick label="Problem type" options={(opts?.problems ?? []).map((p) => ({ value: p, label: p }))} value={f.issue} onChange={(v) => set("issue", v)} />
            <MultiPick label="How urgent" options={opts?.severities ?? []} value={f.severity} onChange={(v) => set("severity", v)} />
            <MultiPick label="Where it came from" options={opts?.channels ?? []} value={f.channel} onChange={(v) => set("channel", v)} />
            <MultiPick label="Language" options={opts?.languages ?? []} value={f.lang} onChange={(v) => set("lang", v)} />
          </div>
        </CollapsibleContent>
      </Collapsible>
      {extra}
    </div>
  )
}
