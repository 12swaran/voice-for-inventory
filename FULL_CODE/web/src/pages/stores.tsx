import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Check, ChevronDown, ChevronsUpDown, Search, Siren, Store } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Command, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { TrendChart, UrgencyMix } from "@/components/charts"
import { useFilters } from "@/hooks/use-filters"
import { FilterBar } from "@/components/filters"
import { MessageList } from "@/components/message-list"
import { plural } from "@/lib/format"
import { Change, Empty, ErrorNote, Loading, PageHeader, Rank, Section, Stat, UrgencyBadge } from "@/components/shared"
import { useView } from "@/hooks/use-view"
import { ViewTabs } from "@/components/views"
import { get, type Problem, type Severity } from "@/lib/api"
import { useScope, useScoped } from "@/lib/scope"
import { cn } from "@/lib/utils"
import { ReplayFrame } from "@/pages/warnings"

type StoreRow = { id: string; name: string; city: string | null; region: string | null; had_warning: boolean; messages: number; serious: number }
type StoreAnswer = {
  id: string; name: string; region: string | null; facts: string[]; region_label: string
  kpis: { messages: number; serious: number; complaint_share: number; warnings: number; first_warning: string | null }
  problems: Problem[]
  comparison: { label: string; store: number | null; region: number }[]
}

const VIEWS = [
  { value: "store", label: "One store", icon: Store },
  { value: "search", label: "Search all messages", icon: Search },
]

function StorePicker({ stores, value, onChange }: { stores: StoreRow[]; value: string | undefined; onChange: (id: string) => void }) {
  const [open, setOpen] = useState(false)
  const current = stores.find((s) => s.id === value)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger render={<Button variant="outline" size="lg" className="w-full justify-between font-normal sm:w-96" aria-label="Which store?" />}>
        <span className="flex min-w-0 items-center gap-2"><Store className="text-muted-foreground" /><span className="truncate">{current?.name ?? "Choose a store"}</span></span>
        <ChevronsUpDown className="opacity-50" />
      </PopoverTrigger>
      <PopoverContent className="w-(--anchor-width) min-w-80 p-0" align="start">
        <Command>
          <CommandInput placeholder="Type a store or city name" />
          <CommandList>
            <CommandEmpty>No store with that name.</CommandEmpty>
            <CommandGroup>
              {stores.map((s) => (
                <CommandItem key={s.id} value={`${s.name} ${s.city ?? ""} ${s.id}`} onSelect={() => { onChange(s.id); setOpen(false) }}>
                  <Check className={cn("size-4", s.id === value ? "opacity-100" : "opacity-0")} />
                  <span className="flex-1 truncate">{s.name}<span className="ml-1.5 text-xs text-muted-foreground">{s.city}</span></span>
                  {s.had_warning && <Siren className="size-3.5 text-soon" aria-label="Has had a warning" />}
                  <span className="num text-xs text-muted-foreground">{s.messages}</span>
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  )
}

function OneStore() {
  const { week, region } = useScope()
  const list = useScoped<{ stores: StoreRow[] }>("stores", "/stores")
  const [picked, setPicked] = useState<string | undefined>(() => localStorage.getItem("zenvo.store") ?? undefined)
  const stores = list.data?.stores ?? []
  const id = stores.some((s) => s.id === picked) ? picked : stores.slice().sort((a, b) => b.serious - a.serious || b.messages - a.messages)[0]?.id
  const store = useQuery({
    queryKey: ["store", id, week, region],
    queryFn: () => get<StoreAnswer>("/store", { id, week, region }),
    enabled: !!id && !!week,
    placeholderData: (p) => p,
  })
  const choose = (s: string) => { localStorage.setItem("zenvo.store", s); setPicked(s) }

  if (list.isError) return <ErrorNote error={list.error} />
  if (!list.data) return <Loading rows={4} />
  if (!stores.length) return <Empty icon={<Store className="size-6" />} title="No store is named in this region">Choose another region at the top of the page.</Empty>
  const s = store.data
  return (
    <>
      <StorePicker stores={stores} value={id} onChange={choose} />
      {store.isError && <ErrorNote error={store.error} />}
      {!s ? <Loading rows={4} /> : (
        <>
          <div>
            <h2 className="text-2xl font-bold">{s.name}</h2>
            <p className="text-muted-foreground">{s.facts.join(", ")}</p>
          </div>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Messages this week" value={s.kpis.messages} />
            <Stat label="Urgent or serious" value={s.kpis.serious} tone="urgent" />
            <Stat label="Share that are complaints" value={s.kpis.complaint_share} format={(n) => `${Math.round(n)}%`} />
            <Stat label="Warnings so far" value={s.kpis.warnings} tone="soon" note={s.kpis.first_warning ? `First in the week of ${s.kpis.first_warning}.` : "No warning up to this week."} />
          </div>
          <Section title="Problems this week">
            {s.problems.length === 0 ? <Empty title="No complaints for this store this week" /> : (
              <>
              <UrgencyMix className="mb-5" counts={s.problems.reduce((a, p) => ({ ...a, [p.severity]: (a[p.severity] ?? 0) + p.complaints }), {} as Partial<Record<Severity, number>>)} />
              <ol className="divide-y">
                {s.problems.map((p) => (
                  <li key={p.problem_id} className="flex flex-wrap items-start gap-x-4 gap-y-2 py-3 first:pt-0 last:pb-0">
                    <Rank n={p.rank} />
                    <div className="min-w-0 flex-1 basis-56"><p className="font-semibold">{p.problem}</p><p className="text-sm text-muted-foreground">{p.team}: {p.step}</p></div>
                    <div className="flex flex-col items-end gap-1"><UrgencyBadge severity={p.severity} /><span className="num text-sm">{plural(p.complaints, "complaint")}</span><Change text={p.change} direction={p.direction} /></div>
                  </li>
                ))}
              </ol>
              </>
            )}
          </Section>
          <Section title="Messages this week">
            <MessageList filters={{ store: s.id, when: "week" }} empty="No messages for this store this week." />
          </Section>
          <Collapsible className="group/r rounded-xl border bg-card">
            <CollapsibleTrigger className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium">
              Watch this store week by week
              <ChevronDown className="ml-auto size-4 text-muted-foreground transition-transform group-data-[open]/r:rotate-180" />
            </CollapsibleTrigger>
            <CollapsibleContent className="panel-height">
              <div className="space-y-5 border-t p-4">
                <ReplayFrame store={s.id} />
                <div>
                  <p className="mb-2 font-semibold">How often messages are complaints, compared with the region</p>
                  <TrendChart data={s.comparison} series={[{ key: "store", label: s.name, color: "var(--chart-1)" }, { key: "region", label: s.region_label, color: "var(--chart-5)" }]} />
                </div>
              </div>
            </CollapsibleContent>
          </Collapsible>
        </>
      )}
    </>
  )
}

function SearchAll({ params }: { params: URLSearchParams }) {
  const state = useFilters("all", {
    when: (params.get("when") as "week" | "all" | "range") ?? (params.get("severity") ? "week" : "all"),
    severity: params.getAll("severity"), q: params.get("q") ?? "",
  })
  return (
    <>
      <FilterBar preset="all" state={state} showTeam />
      <MessageList filters={state.params} empty="No matches. Try fewer words, choose All weeks or clear the filters. The region chosen at the top still applies." />
    </>
  )
}

export default function StoresPage() {
  const [view, setView, params] = useView(VIEWS)
  const { regionLabel, weekLabel } = useScope()
  return (
    <>
      <PageHeader title="Find a store" description={`Pick one store to see its complaints, or search every customer message. ${regionLabel}, ${weekLabel}.`} />
      <ViewTabs views={VIEWS} value={view} onChange={setView} />
      {view === "store" ? <OneStore /> : <SearchAll params={params} />}
    </>
  )
}
