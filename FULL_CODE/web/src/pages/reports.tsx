import { useState } from "react"
import { Link } from "react-router"
import { BarChart3, ChevronDown, Download, Eye, FileArchive, FileText, Ghost, Mail, MessageCircle, ScanSearch, TriangleAlert } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { TrendChart, UrgencyBars, WeekBars } from "@/components/charts"
import { plural, when } from "@/lib/format"
import { Change, Empty, ErrorNote, Loading, PageHeader, Rank, Section, Stat, UrgencyBadge } from "@/components/shared"
import { useView } from "@/hooks/use-view"
import { ViewTabs } from "@/components/views"
import { GhostDemo, GhostPanel } from "@/components/ghost"
import { EmailTeams } from "@/components/team-email"
import { Dispatch } from "@/components/dispatch"
import { href, type Option, type Problem, type WeekPoint } from "@/lib/api"
import { useScope, useScoped } from "@/lib/scope"

type Metric = { label: string; help: string; value: number; change: number | null }
type Action = Problem & { where: string; follow_up: string; verification: string; previous: number | null }
type ReportAnswer = {
  week: string; actions: Action[]
  scope: string; scope_label: string; choices: Option[]; summary: string
  first: (Problem & { history: WeekPoint[]; incidents: number }) | null
  ranked: Problem[]; all_problems: Problem[]; urgent: number
  files: { kind: string; label: string; available: boolean }[]; zip: boolean
  metrics: Metric[]; weekly: { label: string; messages: number; actionable: number }[]
  teams: Record<string, string | number>[]
}
type CompareAnswer = {
  metrics: Metric[]; total: number; unknown: number
  trend: { label: string; messages: number; actionable: number; serious: number; selected: boolean }[]
  by_region: Record<string, string | number>[]
  regions: { region: string; messages: number; complaints: number; share: number; serious: number; warnings: number }[]
}

const VIEWS = [
  { value: "brief", label: "This week's report", icon: FileText },
  { value: "ghost", label: "Ghost Manager", icon: Ghost },
  { value: "compare", label: "Compare regions", icon: BarChart3 },
  { value: "email", label: "Email the teams", icon: Mail },
  { value: "whatsapp", label: "Send on WhatsApp", icon: MessageCircle },
]

function Metrics({ items }: { items: Metric[] }) {
  return (
    <div className="grid gap-4 sm:grid-cols-3 lg:grid-cols-6">
      {items.map((m) => (
        <Stat key={m.label} label={m.label} value={m.value} tone={m.label === "Fix today" ? "urgent" : undefined}
          note={m.change === null ? m.help : `${m.change === 0 ? "Same as" : `${m.change > 0 ? "+" : ""}${m.change.toLocaleString()} compared with`} last week`} />
      ))}
    </div>
  )
}

function downloadPlan(d: ReportAnswer, week: string) {
  const lines = [`Ghost Manager · ${d.scope_label} · Week of ${week}`, "Suggested actions", ""]
  d.actions.forEach((p, i) => {
    lines.push(`${i+1}. ${p.problem} · ${p.team} · ${p.urgency}`, p.step, p.where,
      `${plural(p.complaints, "mention")} · ${p.change}`, p.follow_up,
      `Check the result · ${p.verification}`, `Evidence · ${p.quote?.id}`, "")
  })
  const a = document.createElement("a")
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" }))
  a.download = `actions-${week}-${d.scope}.txt`
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

function Brief() {
  const { week, region } = useScope()
  const [scope, setScope] = useState<string | undefined>()
  const q = useScoped<ReportAnswer>("reports", "/reports", { scope })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={5} />
  const d = q.data
  const fileHref = (kind: string) => href("/reports/file", { week, region, scope: d.scope, kind })
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-3">
        {d.choices.length > 1 ? (
          <Select value={d.scope} onValueChange={(v) => v && setScope(v)} items={d.choices}>
            <SelectTrigger className="h-10 min-w-64" aria-label="Which report?"><SelectValue /></SelectTrigger>
            <SelectContent>{d.choices.map((c) => <SelectItem key={c.value} value={c.value}>{c.label}</SelectItem>)}</SelectContent>
          </Select>
        ) : <p className="font-semibold">{d.scope_label}</p>}
        <p className="text-sm text-muted-foreground">{d.scope_label}: {d.summary}</p>
      </div>

      {d.actions.length && d.first ? (
        <Card className="gap-0 overflow-hidden py-0">
          <CardContent className="px-5 py-5 sm:px-7">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-primary"><ScanSearch className="size-5" />Ghost Manager · Suggested actions</div>
              <Button size="sm" variant="outline" onClick={() => downloadPlan(d, d.week)}><Download />Save action list</Button>
            </div>
            <div className="mt-5 grid items-center gap-5 md:grid-cols-[1.3fr_1fr]">
              <div className="space-y-2">
                <h2 className="text-2xl font-bold leading-tight">{d.first.problem}</h2>
                <p className="text-sm text-muted-foreground">{plural(d.first.complaints, "mention")} · {plural(d.first.incidents, "possible incident")} · {d.first.stores ? plural(d.first.stores, "store") : "no store named"}</p>
                <p className="font-medium">{d.actions[0].where}</p>
              </div>
              <div><p className="mb-2 text-xs font-medium text-muted-foreground">Mentions by week</p><WeekBars points={d.first.history} /></div>
            </div>
            <div className="mt-5 divide-y border-t" key={d.week + d.scope}>
              {d.actions.map((p, i) => (
                <Collapsible key={p.problem_id} defaultOpen={i === 0} className="group/p">
                  <CollapsibleTrigger className="flex w-full items-start gap-3 py-4 text-left">
                    <Rank n={i + 1} />
                    <span className="min-w-0 flex-1 space-y-1">
                      <span className="flex flex-wrap items-center gap-2 text-sm font-semibold">
                        {p.team}<UrgencyBadge severity={p.severity} />
                        {p.warnings > 0 && <span className="text-xs text-amber-800">{plural(p.warnings,"warning")}</span>}
                      </span>
                      <span className="block font-medium">{p.step}</span>
                      <span className="block text-sm text-muted-foreground">{i > 0 && p.problem + " · "}{plural(p.complaints,"mention")} · {p.change}</span>
                    </span>
                    <ChevronDown className="mt-1 size-4 text-muted-foreground transition-transform group-data-[open]/p:rotate-180" />
                  </CollapsibleTrigger>
                  <CollapsibleContent className="panel-height">
                    <div className="space-y-2 pb-4 text-sm sm:pl-11">
                      {i > 0 && <p className="font-medium">{p.where}</p>}
                      <p>{p.follow_up}</p>
                      <p className="rounded-lg bg-accent px-3 py-2"><b>Check the result</b> · {p.verification}</p>
                      {p.quote && <blockquote className="border-l-2 border-primary/40 pl-3 text-foreground/80">“{p.quote.text}”<footer className="mt-1 text-xs text-muted-foreground">{p.quote.store} · {when(p.quote.when, false)} · {p.quote.id}</footer></blockquote>}
                      {p.stores > 0 && <p className="text-muted-foreground">{plural(p.stores, "store")} · {p.store_names}</p>}
                    </div>
                  </CollapsibleContent>
                </Collapsible>
              ))}
            </div>
          </CardContent>
        </Card>
      ) : <Empty title="No problems to report in this selection" />}

      <Section title="Download this week's report" description="A one-page report for managers, and a list of every case behind it.">
        <div className="flex flex-wrap gap-2">
          {d.files.map((f) => f.available ? (
            <Button key={f.kind} variant={f.kind === "brief_pdf" ? "default" : "outline"} render={<a href={fileHref(f.kind)} download={!f.kind.endsWith("html") || undefined} target={f.kind.endsWith("html") ? "_blank" : undefined} rel="noreferrer" />}>
              <Download />{f.label}
            </Button>
          ) : <span key={f.kind} className="self-center text-sm text-muted-foreground">{f.label} was not made for this dataset.</span>)}
          {d.zip && <Button variant="ghost" render={<a href={href("/reports/zip", { week, region })} download />}><FileArchive />Every region's report (ZIP)</Button>}
        </div>
        {d.files.find((f) => f.kind === "brief_html")?.available && (
          <Collapsible className="group/v mt-4">
            <CollapsibleTrigger render={<Button variant="ghost" size="sm" className="-ml-2" />}><Eye />Preview the report<ChevronDown className="transition-transform group-data-[open]/v:rotate-180" /></CollapsibleTrigger>
            <CollapsibleContent className="panel-height">
              <iframe title="Report preview" src={fileHref("brief_html")} className="mt-3 h-[640px] w-full rounded-lg border bg-white" />
            </CollapsibleContent>
          </Collapsible>
        )}
      </Section>

      <Collapsible className="group/m rounded-xl border bg-card">
        <CollapsibleTrigger className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium">
          More numbers for {d.scope_label}
          <ChevronDown className="ml-auto size-4 text-muted-foreground transition-transform group-data-[open]/m:rotate-180" />
        </CollapsibleTrigger>
        <CollapsibleContent className="panel-height">
          <div className="space-y-6 border-t p-4">
            <Metrics items={d.metrics} />
            <div className="grid gap-6 lg:grid-cols-2">
              <div><p className="mb-2 font-semibold">Messages each week</p>
                <TrendChart data={d.weekly} series={[{ key: "messages", label: "Messages", color: "var(--chart-5)" }, { key: "actionable", label: "Clear action to take", color: "var(--chart-1)" }]} /></div>
              <div><p className="mb-2 font-semibold">Work for each team</p>
                {d.teams.length ? <UrgencyBars data={d.teams} category="team" /> : <Empty title="No work for any team in this selection" />}</div>
            </div>
            <div>
              <p className="mb-2 font-semibold">Every problem this week</p>
              <Table>
                <TableHeader><TableRow><TableHead>Problem</TableHead><TableHead>Who fixes it</TableHead><TableHead>How urgent</TableHead><TableHead className="text-right">Complaints</TableHead><TableHead>Compared with last week</TableHead></TableRow></TableHeader>
                <TableBody>{d.all_problems.map((p) => (
                  <TableRow key={p.problem_id}><TableCell className="font-medium">{p.problem}</TableCell><TableCell>{p.team}</TableCell><TableCell><UrgencyBadge severity={p.severity} /></TableCell>
                    <TableCell className="num text-right">{p.complaints}</TableCell><TableCell><Change text={p.change} direction={p.direction} /></TableCell></TableRow>
                ))}</TableBody>
              </Table>
            </div>
          </div>
        </CollapsibleContent>
      </Collapsible>
      {d.urgent > 0 && (
        <Button variant="outline" render={<Link to="/stores?view=search&severity=critical" />}><TriangleAlert />Read the {plural(d.urgent, "urgent message")}</Button>
      )}
    </>
  )
}

function Compare() {
  const q = useScoped<CompareAnswer>("compare", "/compare")
  const { region } = useScope()
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={4} />
  const d = q.data
  return (
    <>
      <Metrics items={d.metrics} />
      <div className="grid gap-6 lg:grid-cols-2">
        <Section title="Weekly trend" description="The dashed line marks the chosen week.">
          <TrendChart data={d.trend} selected={d.trend.find((t) => t.selected)?.label}
            series={[{ key: "messages", label: "Messages", color: "var(--chart-5)" }, { key: "actionable", label: "Clear action to take", color: "var(--chart-1)" }, { key: "serious", label: "Urgent or serious", color: "var(--urgent)" }]} />
        </Section>
        <Section title="How urgent, by region" description={`The bars add up to all ${d.total.toLocaleString()} messages.${d.unknown ? ` ${d.unknown.toLocaleString()} name no store, so they belong to no region.` : ""}`}>
          {d.by_region.length ? <UrgencyBars data={d.by_region} category="region" /> : <Empty title="No messages in this selection" />}
        </Section>
      </div>
      {region === "All regions" && d.regions.length > 0 && (
        <Section title="Regions side by side">
          <Table>
            <TableHeader><TableRow><TableHead>Region</TableHead><TableHead className="text-right">Messages</TableHead><TableHead className="text-right">Complaints</TableHead><TableHead className="text-right">Share that are complaints</TableHead><TableHead className="text-right">Urgent or serious</TableHead><TableHead className="text-right">Warnings</TableHead></TableRow></TableHeader>
            <TableBody>{d.regions.map((r) => (
              <TableRow key={r.region}><TableCell className="font-semibold">{r.region}</TableCell><TableCell className="num text-right">{r.messages.toLocaleString()}</TableCell><TableCell className="num text-right">{r.complaints.toLocaleString()}</TableCell>
                <TableCell className="num text-right">{r.share}%</TableCell><TableCell className="num text-right">{r.serious}</TableCell><TableCell className="num text-right">{r.warnings}</TableCell></TableRow>
            ))}</TableBody>
          </Table>
        </Section>
      )}
    </>
  )
}

export default function ReportsPage() {
  const [view, setView] = useView(VIEWS)
  const { weekLabel, region } = useScope()
  return (
    <>
      <PageHeader title="Reports" description={`A one-page summary for each region, ready to download and share. Week of ${weekLabel}.`} />
      <ViewTabs views={VIEWS} value={view} onChange={setView} />
      {view === "brief" ? <Brief key={region} /> : view === "ghost" ? (
        <>
          <Section title="Warning investigations" description={`${region} · ${weekLabel}`}>
            <GhostPanel />
          </Section>
          <GhostDemo />
        </>
      ) : view === "compare" ? <Compare /> : view === "email" ? <EmailTeams /> : <Dispatch />}
    </>
  )
}
