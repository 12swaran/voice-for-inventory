import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { ChevronDown, History, Siren } from "lucide-react"
import { Card, CardContent } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { WarningChart } from "@/components/charts"
import { GhostPanel } from "@/components/ghost"
import { MessageStack } from "@/components/message-list"
import { Empty, ErrorNote, Loading, PageHeader, Section } from "@/components/shared"
import { useView, ViewTabs } from "@/components/views"
import { get, href, type Message, type Warning } from "@/lib/api"
import { useScope, useScoped } from "@/lib/scope"

type DetectorValues = {
  history_complaints: number; history_feedback: number; store_feedback: number; observed: number; expected_store_only: number
  chain_factor: number; region_factor: number; expected: number; signals: { name: string; value: number; alarm_at: number; alarm: boolean }[]
  score: number; rank: number | null; channels: number; decision: string
}
type WarningsAnswer = {
  week_label: string; current: (Warning & { math: DetectorValues | null })[]; history: Warning[]; has_trace: boolean
  held_back: { store: string; problem: string; observed: number; expected: number; why: string }[]
}
type Detail = {
  warning: Warning; known_on: string; flat_expected: number | null; evidence: Message[]; evidence_total: number
  series: { label: string; complaints: number; messages: number; expected: number | null; is_warning_week: boolean }[]
}

const VIEWS = [
  { value: "week", label: "Warnings this week", icon: Siren },
  { value: "replay", label: "Replay a store over time", icon: History },
]

function DetectorMath({ m }: { m: DetectorValues | null }) {
  return (
    <details className="text-sm [&_summary]:cursor-pointer">
      <summary className="font-medium text-muted-foreground hover:text-foreground">How the system decided (technical details)</summary>
      {!m ? (
        <p className="mt-2 text-muted-foreground">This dataset was made by an older version. Process it again under Try it, Use different data, to see the detector values.</p>
      ) : (
        <div className="mt-3 space-y-3">
          <ol className="list-decimal space-y-1 pl-5 text-muted-foreground">
            <li><b className="text-foreground">History (up to 12 earlier weeks):</b> {m.history_complaints} complaints of this type among {m.history_feedback} other messages at this store.</li>
            <li><b className="text-foreground">This week:</b> {m.store_feedback} messages at the store, {m.observed} about this problem.</li>
            <li><b className="text-foreground">Expected from the store's own history, blended with the chain average:</b> {m.expected_store_only.toFixed(2)}</li>
            <li><b className="text-foreground">Adjusted for wider trends:</b> ×{Math.max(m.chain_factor, m.region_factor).toFixed(2)} (chain ×{m.chain_factor.toFixed(2)}, region ×{m.region_factor.toFixed(2)}; the larger is used), so <b className="text-foreground">{m.expected.toFixed(2)} expected</b></li>
          </ol>
          <Table>
            <TableHeader><TableRow><TableHead>What it looks for</TableHead><TableHead className="text-right">Value</TableHead><TableHead className="text-right">Alarm at</TableHead><TableHead>Alarm?</TableHead></TableRow></TableHeader>
            <TableBody>
              {m.signals.map((s) => (
                <TableRow key={s.name}><TableCell>{s.name}</TableCell><TableCell className="num text-right">{s.value.toFixed(2)}</TableCell>
                  <TableCell className="num text-right">{s.alarm_at.toFixed(2)}</TableCell><TableCell className={s.alarm ? "font-semibold text-urgent" : ""}>{s.alarm ? "Yes" : "No"}</TableCell></TableRow>
              ))}
            </TableBody>
          </Table>
          <p className="text-muted-foreground"><b className="text-foreground">Ranking score {m.score.toFixed(2)}</b> (the strongest signal divided by its alarm level; 1.00 is the alarm line).
            {m.rank ? ` It ranked ${m.rank} among this week's candidates.` : ""} Reports came through {m.channels} channel(s). <b className="text-foreground">Decision:</b> {m.decision}</p>
          <p className="text-xs text-muted-foreground">The score ranks warnings. It is not a probability that the problem is real.</p>
        </div>
      )}
    </details>
  )
}

function WarningCard({ w }: { w: WarningsAnswer["current"][number] }) {
  return (
    <Card className="relative gap-3 overflow-hidden">
      <div aria-hidden className="absolute inset-y-0 left-0 w-1 bg-soon" />
      <CardContent className="space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-lg font-bold leading-snug">{w.problem}</p>
            <p className="text-sm text-muted-foreground">{w.store}{w.region ? `, ${w.region}` : ""}{w.first_detected ? ` · first noticed in the week of ${new Date(w.first_detected).toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" })}` : ""}</p>
          </div>
          <p className="text-right">
            <span className="num block text-3xl font-bold text-soon">{w.observed}</span>
            <span className="text-xs text-muted-foreground">mentions this week. Normally about <span className="num font-semibold text-foreground">{w.expected}</span></span>
          </p>
        </div>
        <dl className="grid gap-3 sm:grid-cols-2">
          <div className="rounded-lg bg-muted/60 px-3 py-2"><dt className="text-xs font-medium text-muted-foreground">Who fixes it</dt><dd className="font-semibold">{w.team}</dd></div>
          <div className="rounded-lg bg-muted/60 px-3 py-2"><dt className="text-xs font-medium text-muted-foreground">What to do</dt><dd className="font-medium">{w.step}</dd></div>
        </dl>
        <DetectorMath m={w.math} />
      </CardContent>
    </Card>
  )
}

function Inspect({ history, current }: { history: Warning[]; current: Warning[] }) {
  const { week, region } = useScope()
  const [key, setKey] = useState<string>("")
  const chosen = history.some((h) => h.key === key) ? key : (current[0]?.key ?? history[0]?.key)
  const detail = useQuery({
    queryKey: ["warning-detail", week, region, chosen],
    queryFn: () => get<Detail>("/warnings/detail", { week, region, key: chosen }),
    enabled: !!chosen && !!week,
    placeholderData: (p) => p,
  })
  const items = history.map((h) => ({ value: h.key, label: `${h.week_label}: ${h.problem} at ${h.store}` }))
  const isPast = !current.some((c) => c.key === chosen)
  return (
    <Section title={current.length ? "Look into a warning" : "Past warnings"} description="See the weeks before the warning and the messages behind it."
      action={
        <Select value={chosen} onValueChange={(v) => v && setKey(v)} items={items}>
          <SelectTrigger className="h-9 max-w-80 min-w-60" aria-label="Pick a warning"><SelectValue /></SelectTrigger>
          <SelectContent>{items.map((i) => <SelectItem key={i.value} value={i.value}>{i.label}</SelectItem>)}</SelectContent>
        </Select>
      }>
      {detail.isError && <ErrorNote error={detail.error} />}
      {!detail.data ? <Loading rows={2} /> : (
        <div className="space-y-4">
          <p className="text-sm text-muted-foreground">Shows only what was known on <b className="text-foreground">{detail.data.known_on}</b>, the Sunday the warning was raised. Later messages are left out.</p>
          <WarningChart data={detail.data.series} flatExpected={detail.data.flat_expected} />
          <p className="text-xs text-muted-foreground">Bars: complaints each week. Red dashed line: how many would be normal. Amber line: the week of the warning.</p>
          {isPast && <GhostPanel warningKey={chosen} openFirst={false} />}
          <div className="space-y-2.5">
            <p className="font-semibold">The messages behind this warning <span className="font-normal text-muted-foreground">({detail.data.evidence.length} of {detail.data.evidence_total})</span></p>
            <MessageStack items={detail.data.evidence} />
          </div>
        </div>
      )}
    </Section>
  )
}

function ThisWeek() {
  const q = useScoped<WarningsAnswer>("warnings", "/warnings")
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={4} />
  const d = q.data
  return (
    <>
      <h2 className="text-lg font-semibold">Warnings for the week of {d.week_label}</h2>
      {d.current.length === 0 && <Empty icon={<Siren className="size-6" />} title="No warnings this week">Urgent complaints are still listed under What to fix.</Empty>}
      <div className="space-y-4">{d.current.map((w) => <WarningCard key={w.key} w={w} />)}</div>
      <GhostPanel />
      {d.held_back.length > 0 && (
        <Collapsible defaultOpen={d.current.length === 0} className="group/h rounded-xl border bg-card">
          <CollapsibleTrigger className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium">
            Problems that are still high but already had a warning ({d.held_back.length})
            <ChevronDown className="ml-auto size-4 text-muted-foreground transition-transform group-data-[open]/h:rotate-180" />
          </CollapsibleTrigger>
          <CollapsibleContent className="panel-height">
            <div className="border-t px-4 py-3">
              <p className="mb-2 text-sm text-muted-foreground">These are also much higher than normal, but did not get a new warning this week. The reason is shown for each.</p>
              <Table>
                <TableHeader><TableRow><TableHead>Store</TableHead><TableHead>Problem</TableHead><TableHead className="text-right">Complaints</TableHead><TableHead className="text-right">Normally</TableHead><TableHead>Why no new warning</TableHead></TableRow></TableHeader>
                <TableBody>{d.held_back.map((r, i) => (
                  <TableRow key={i}><TableCell>{r.store}</TableCell><TableCell className="font-medium">{r.problem}</TableCell><TableCell className="num text-right">{r.observed}</TableCell>
                    <TableCell className="num text-right">{r.expected}</TableCell><TableCell className="whitespace-normal text-muted-foreground">{r.why}</TableCell></TableRow>
                ))}</TableBody>
              </Table>
            </div>
          </CollapsibleContent>
        </Collapsible>
      )}
      {d.history.length === 0 ? (
        <Empty title="No warnings up to this week in this region" />
      ) : (
        <>
          <Collapsible className="group/a rounded-xl border bg-card">
            <CollapsibleTrigger className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium">
              See all {d.history.length} warnings so far
              <ChevronDown className="ml-auto size-4 text-muted-foreground transition-transform group-data-[open]/a:rotate-180" />
            </CollapsibleTrigger>
            <CollapsibleContent className="panel-height">
              <div className="border-t px-4 py-3">
                <Table>
                  <TableHeader><TableRow><TableHead>Week</TableHead><TableHead>Store</TableHead><TableHead>Problem</TableHead><TableHead className="text-right">Complaints</TableHead><TableHead className="text-right">Normally</TableHead><TableHead>Who fixes it</TableHead></TableRow></TableHeader>
                  <TableBody>{d.history.map((h) => (
                    <TableRow key={h.key}><TableCell className="num">{h.week_label}</TableCell><TableCell>{h.store}</TableCell><TableCell className="font-medium">{h.problem}</TableCell>
                      <TableCell className="num text-right">{h.observed}</TableCell><TableCell className="num text-right">{h.expected}</TableCell><TableCell>{h.team}</TableCell></TableRow>
                  ))}</TableBody>
                </Table>
              </div>
            </CollapsibleContent>
          </Collapsible>
          <Inspect history={d.history} current={d.current} />
        </>
      )}
    </>
  )
}

export function ReplayFrame({ store }: { store?: string }) {
  const { week, region } = useScope()
  const [height, setHeight] = useState(720)
  return (
    <div className="overflow-hidden rounded-xl border bg-white">
      <iframe title="Week by week replay" src={href("/replay.html", { week, region, store })} className="block w-full" style={{ height }}
        onLoad={(e) => {
          const doc = e.currentTarget.contentDocument
          if (doc) setHeight(Math.min(1400, Math.max(420, doc.documentElement.scrollHeight + 8)))
        }} />
    </div>
  )
}

export default function WarningsPage() {
  const [view, setView] = useView(VIEWS)
  const { regionLabel } = useScope()
  return (
    <>
      <PageHeader title="Warnings" description={`A warning means one store suddenly gets many more complaints about the same thing than usual. It needs at least two messages, and there are never more than three in one week, so each one is worth a look. ${regionLabel}.`} />
      <ViewTabs views={VIEWS} value={view} onChange={setView} />
      {view === "week" ? <ThisWeek /> : (
        <>
          <p className="text-sm text-muted-foreground">Follow one store week by week and watch a problem grow. One mention is one message about this problem.</p>
          <ReplayFrame />
        </>
      )}
    </>
  )
}
