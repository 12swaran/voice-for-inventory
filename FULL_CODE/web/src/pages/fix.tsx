import { useState } from "react"
import { ChevronDown, ChevronLeft, ChevronRight, Download, Languages, ListChecks, Siren, UserRoundCheck, Users } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { useFilters } from "@/hooks/use-filters"
import { FilterBar } from "@/components/filters"
import { UrgencyBars } from "@/components/charts"
import { type MessagesAnswer } from "@/hooks/use-messages"
import { MessageList } from "@/components/message-list"
import { plural, when } from "@/lib/format"
import { Empty, ErrorNote, Loading, PageHeader, Rank, Section, Stat, UrgencyBadge } from "@/components/shared"
import { useView } from "@/hooks/use-view"
import { ViewTabs } from "@/components/views"
import { downloadText, type Severity, type Warning } from "@/lib/api"
import { useScope, useScoped } from "@/lib/scope"

type Group = {
  rank: number; problem: string; problem_id: string; store: string | null; store_id: string | null; region: string | null
  team: string; step: string; severity: Severity; urgency: string; reports: number; escalated: boolean; first_seen: string
  channels: string[]; ids: string[]
}
type FixAnswer = { warnings: Warning[]; teams: string[]; items: Group[]; counts: { problems: number; fix_today: number; need_manager: number } }

const VIEWS = [
  { value: "grouped", label: "Grouped by problem", icon: ListChecks },
  { value: "all", label: "Every complaint", icon: Users },
  { value: "check", label: "Needs a person to check", icon: UserRoundCheck },
]

export function WarningCallout({ warnings }: { warnings: Warning[] }) {
  if (!warnings.length) return null
  return (
    <div className="rounded-xl border border-soon/30 bg-soon-soft/60 p-4">
      <p className="flex items-center gap-2 font-semibold text-soon"><Siren className="size-4" />{warnings.length === 1 ? "A warning needs someone in charge" : `${warnings.length} warnings need someone in charge`}</p>
      <p className="mt-0.5 text-sm text-muted-foreground">A store is suddenly getting many more complaints about one thing than usual.</p>
      <ul className="mt-3 grid gap-2 sm:grid-cols-2">
        {warnings.map((w) => (
          <li key={w.key} className="rounded-lg bg-card px-3 py-2.5 text-sm">
            <p className="font-semibold">{w.problem}</p>
            <p className="text-muted-foreground">{w.store} · <span className="num font-medium text-foreground">{w.observed}</span> complaints, about <span className="num">{w.expected}</span> is normal · {w.team}</p>
          </li>
        ))}
      </ul>
    </div>
  )
}

function GroupRow({ g }: { g: Group }) {
  const [open, setOpen] = useState(false)
  return (
    <Collapsible open={open} onOpenChange={setOpen} className="group/row border-b last:border-b-0">
      <CollapsibleTrigger className="flex w-full flex-wrap items-start gap-x-4 gap-y-2 py-3.5 text-left">
        <Rank n={g.rank} />
        <div className="min-w-0 flex-1 basis-60 space-y-0.5">
          <p className="font-semibold leading-snug">{g.problem}</p>
          <p className="text-sm text-muted-foreground">{g.store ?? "No store named"} · <span className="font-medium text-foreground/75">{g.team}:</span> {g.step}</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex flex-col items-end gap-1">
            <UrgencyBadge severity={g.severity} />
            <span className="num text-sm">{plural(g.reports, "message")}</span>
          </div>
          <ChevronDown className="size-4 text-muted-foreground transition-transform group-data-[open]/row:rotate-180" />
        </div>
      </CollapsibleTrigger>
      <CollapsibleContent className="panel-height">
        <div className="space-y-3 pb-4 sm:pl-12">
          <p className="text-sm text-muted-foreground">First message {when(g.first_seen)}, from {g.channels.join(", ")}.{g.escalated ? " A manager should step in." : ""}</p>
          {open && <MessageList filters={{ ids: g.ids.join(",") }} empty="The messages are not available." pageSize={5} />}
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}

function Grouped() {
  const [team, setTeam] = useState("")
  const [page, setPage] = useState(1)
  const q = useScoped<FixAnswer>("fix", "/fix", { team: team || undefined })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={5} />
  const d = q.data
  const per = 10
  const pages = Math.max(1, Math.ceil(d.items.length / per))
  const p = Math.min(page, pages)
  const shown = d.items.slice((p - 1) * per, p * per)
  const teams = [{ value: "", label: "Every team" }, ...d.teams.map((t) => ({ value: t, label: t }))]
  const byTeam = teamLoad(d.items)
  return (
    <>
      <WarningCallout warnings={d.warnings} />
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Problems to fix" value={d.counts.problems} note="One problem at one store counts once, however many messages it has." />
        <Stat label="Problems to fix today" value={d.counts.fix_today} tone="urgent" note="Someone could get hurt or sick. Counted per store, so it can be lower than the number of urgent messages." />
        <Stat label="Problems that need a manager" value={d.counts.need_manager} tone="soon" note="Clear and serious, so a manager should step in." />
      </div>
      {byTeam.length > 0 && (
        <Section title="Work for each team" description="Messages behind these problems, by the team that fixes them and how urgent they are.">
          <UrgencyBars data={byTeam} category="team" />
        </Section>
      )}
      <Section title="Most urgent first" description="Each row is one problem at one store. Click a row to read the messages."
        action={
          <div className="flex items-center gap-2">
            <Select value={team} onValueChange={(v) => { setTeam(v ?? ""); setPage(1) }} items={teams}>
              <SelectTrigger className="h-8 min-w-36" aria-label="Which team?"><SelectValue /></SelectTrigger>
              <SelectContent>{teams.map((t) => <SelectItem key={t.value || "all"} value={t.value}>{t.label}</SelectItem>)}</SelectContent>
            </Select>
            <Button variant="outline" size="sm" onClick={() => downloadText(toCsv(d.items), "problems.csv")}><Download />Download</Button>
          </div>
        }>
        {d.items.length === 0 ? (
          <Empty title="Nothing needs fixing here">Try another week or region at the top of the page.</Empty>
        ) : (
          <>
            <div>{shown.map((g) => <GroupRow key={`${g.rank}-${g.problem_id}-${g.store_id}`} g={g} />)}</div>
            {pages > 1 && (
              <div className="flex items-center justify-end gap-1 pt-3">
                <Button variant="outline" size="sm" disabled={p <= 1} onClick={() => setPage(p - 1)}><ChevronLeft />Back</Button>
                <span className="num px-2 text-sm text-muted-foreground">Page {p} of {pages}</span>
                <Button variant="outline" size="sm" disabled={p >= pages} onClick={() => setPage(p + 1)}>Next<ChevronRight /></Button>
              </div>
            )}
          </>
        )}
      </Section>
    </>
  )
}

/** Messages per team, split by urgency, busiest team first. */
function teamLoad(items: Group[]) {
  const rows = new Map<string, Record<string, string | number>>()
  for (const g of items) {
    const r = rows.get(g.team) ?? { team: g.team, critical: 0, high: 0, medium: 0, low: 0 }
    r[g.severity] = Number(r[g.severity]) + g.reports
    rows.set(g.team, r)
  }
  const total = (r: Record<string, string | number>) => ["critical", "high", "medium", "low"].reduce((a, k) => a + Number(r[k]), 0)
  return [...rows.values()].sort((a, b) => total(b) - total(a))
}

function toCsv(items: Group[]) {
  const head = ["rank", "problem", "store", "team", "what_to_do", "urgency", "messages", "first_seen", "where_from"]
  // Quote every cell, and stop a cell that starts with = + - @ from running as a spreadsheet formula.
  const esc = (v: unknown) => {
    const t = String(v ?? "")
    return `"${(/^[=+\-@\t\r]/.test(t) ? `'${t}` : t).replace(/"/g, '""')}"`
  }
  return [head.join(","), ...items.map((g) => [g.rank, g.problem, g.store, g.team, g.step, g.urgency, g.reports, g.first_seen, g.channels.join("; ")].map(esc).join(","))].join("\n")
}

function AllComplaints() {
  const state = useFilters("complaints")
  return (
    <>
      <FilterBar preset="complaints" state={state} showTeam />
      <MessageList filters={state.params} empty="No complaints match. Try clearing the filters."
        summary={(d: MessagesAnswer) => (
          <div className="grid gap-4 sm:grid-cols-3">
            <Stat label="Complaints" value={d.total} note="Messages with a clear action to take, plus every serious one." />
            <Stat label="Need a manager" value={Number(d.counts.need_manager ?? 0)} tone="soon" note="Clear and serious: fix today or within a day." />
            <Stat label="Serious but unclear" value={Number(d.counts.serious_unclear ?? 0)} note="Serious, but it is not clear what to do. Someone should read them." />
          </div>
        )} />
    </>
  )
}

function NeedsCheck() {
  const state = useFilters("review", { review: "any" })
  return (
    <>
      <p className="text-sm text-muted-foreground">The system was not sure about these. Read each one and correct it if the system got it wrong.</p>
      <FilterBar preset="review" state={state} />
      <MessageList filters={state.params} allowCorrection empty="Nothing to check. Try clearing the filters."
        summary={(d: MessagesAnswer) => {
          const langs = (d.counts.not_english as { language: string; count: number }[] | undefined) ?? []
          const n = langs.reduce((a, b) => a + b.count, 0)
          return (
            <div className="space-y-3">
              <div className="grid gap-4 sm:grid-cols-3">
                <Stat label="To check" value={d.total} />
                <Stat label="Not sure of the problem" value={Number(d.counts.unsure_problem ?? 0)} />
                <Stat label="Not sure which store" value={Number(d.counts.unsure_store ?? 0)} />
              </div>
              {n > 0 && (
                <p className="flex items-start gap-2 rounded-xl border border-soon/30 bg-soon-soft px-4 py-3 text-sm">
                  <Languages className="mt-0.5 size-4 shrink-0 text-soon" />
                  <span><b>{plural(n, "serious message is", "serious messages are")} not in English</b> ({langs.map((l) => `${l.language} ${l.count}`).join(", ")}).
                    The system is weaker in Tamil and Marathi, so please read the original words.</span>
                </p>
              )}
            </div>
          )
        }} />
    </>
  )
}

export default function FixPage() {
  const [view, setView] = useView(VIEWS)
  const { regionLabel, weekLabel } = useScope()
  return (
    <>
      <PageHeader title="What to fix" description={`Every problem customers reported, the team that should fix it and what they should do. ${regionLabel}, ${weekLabel}.`} />
      <ViewTabs views={VIEWS} value={view} onChange={setView} />
      {view === "grouped" && <Grouped />}
      {view === "all" && <AllComplaints />}
      {view === "check" && <NeedsCheck />}
    </>
  )
}
