import { Link } from "react-router"
import { ArrowRight, BookOpen, ChevronDown, FileText, Search, Siren, TriangleAlert } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { AreaTrend, RankBars, UrgencyMix, WeekBars } from "@/components/charts"
import { WORDS, plural, when } from "@/lib/format"
import { Change, CountUp, Empty, ErrorNote, Loading, Rank, Section, UrgencyBadge } from "@/components/shared"
import type { Problem, Severity, WeekPoint } from "@/lib/api"
import { useScoped } from "@/lib/scope"
import { cn } from "@/lib/utils"

type Home = {
  scope: string; dates: string; status: string; tone: "red" | "amber" | "green"
  total: number; before: number | null; urgent: number; warnings: number; stores: number
  problems: Problem[]; problem_count: number
  first: { problem: string; history: WeekPoint[] } | null
  biggest_change: { text: string; problem: string | null; more: number }
  latest_urgent: { id: string; problem: string; text: string; store: string; when: string }[]
  where: { by: "region" | "store"; rows: { name: string; count: number }[] }
}

type Trend = {
  trend: { label: string; messages: number; selected: boolean }[]
  by_region: Record<string, string | number>[]
}

/** The weeks so far, and how urgent this week's messages were. Shares its data with Reports → Compare regions. */
function Overview() {
  const q = useScoped<Trend>("compare", "/compare")
  if (q.isError) return null
  if (!q.data) return <Loading rows={1} className="[&>*]:h-56" />
  const { trend, by_region } = q.data
  const counts = Object.fromEntries((["critical", "high", "medium", "low"] as Severity[])
    .map((k) => [k, by_region.reduce((a, r) => a + Number(r[k] ?? 0), 0)])) as Record<Severity, number>
  return (
    <div className="grid gap-6 lg:grid-cols-3">
      <Section title="Messages each week" description="Every message from customers and staff. The dashed line is the week you picked." className="lg:col-span-2">
        <AreaTrend data={trend} dataKey="messages" label="Messages" selected={trend.find((t) => t.selected)?.label} />
      </Section>
      <Section title="How urgent this week" description="Every message this week, by how soon it needs someone.">
        <p className="mb-4 text-sm text-muted-foreground">
          <CountUp value={counts.critical + counts.high} className="block text-3xl font-bold tracking-tight text-foreground" />
          need someone within a day
        </p>
        <UrgencyMix counts={counts} />
      </Section>
    </div>
  )
}

const DOT = { red: "bg-urgent text-urgent breathe", amber: "bg-soon text-soon", green: "bg-calm text-calm" }

function Headline({ d }: { d: Home }) {
  const today = d.urgent
  const warn = d.warnings
  return (
    <h1 className="max-w-3xl text-[1.7rem] leading-[1.18] font-bold sm:text-[2.15rem]">
      {today > 0 ? (
        <><CountUp value={today} className="text-urgent" /> {today === 1 ? "message needs" : "messages need"} someone today</>
      ) : (
        <>No critical messages this week</>
      )}
      {warn > 0 ? (
        <>. <CountUp value={warn} className="text-soon" /> {warn === 1 ? "warning needs review" : "warnings need review"}.</>
      ) : (
        <>{today > 0 ? ". No store has a warning." : ", and no store has a warning."}</>
      )}
    </h1>
  )
}

function Hero({ d }: { d: Home }) {
  const diff = d.before === null ? null : d.total - d.before
  return (
    <Card className="relative overflow-hidden py-0">
      <div aria-hidden className={cn("absolute inset-x-0 top-0 h-1", d.tone === "red" ? "bg-urgent" : d.tone === "amber" ? "bg-soon" : "bg-primary")} />
      <CardContent className="space-y-5 px-5 py-6 sm:px-7 sm:py-7">
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm">
          <span className={cn("size-2.5 rounded-full", DOT[d.tone])} aria-hidden />
          <span className="font-semibold">{d.status}</span>
          <span className="text-muted-foreground">· {d.scope} · {d.dates}</span>
        </p>
        <Headline d={d} />
        <p className="text-[1.02rem] text-muted-foreground">
          <CountUp value={d.total} className="font-semibold text-foreground" /> messages came in from customers and staff
          {diff === null ? "." : diff === 0 ? ", the same as last week." : <>, <span className="num">{Math.abs(diff).toLocaleString()}</span> {diff > 0 ? "more" : "fewer"} than last week.</>}
          {" "}<CountUp value={d.stores} className="font-semibold text-foreground" /> stores had at least one complaint.
        </p>
        <div className="flex flex-wrap gap-2">
          <Button size="lg" disabled={!d.urgent} render={d.urgent ? <Link to="/stores?view=search&severity=critical" /> : undefined}
            className={cn(d.urgent && "bg-urgent text-white hover:bg-urgent/90")}>
            <TriangleAlert />{d.urgent ? `Read the ${plural(d.urgent, "urgent message")}` : "No urgent messages"}
          </Button>
          <Button size="lg" variant="outline" render={<Link to="/warnings" />}>
            <Siren />{d.warnings ? `See the ${plural(d.warnings, "warning")}` : "See past warnings"}
          </Button>
          <Button size="lg" variant="ghost" render={<Link to="/stores?view=search" />}><Search />Search messages</Button>
          <Button size="lg" variant="ghost" render={<Link to="/reports" />}><FileText />Weekly report</Button>
        </div>
      </CardContent>
    </Card>
  )
}

function FixFirst({ d }: { d: Home }) {
  return (
    <Section title="Fix these first" description="The problems that matter most this week: how serious, how often and how many stores."
      action={d.problem_count > 0 ? <Button variant="ghost" size="sm" render={<Link to="/fix" />}>All {d.problem_count}<ArrowRight /></Button> : undefined}
      className="lg:col-span-2">
      {d.problems.length === 0 ? (
        <Empty title="Nothing needs fixing here">Try another week or region at the top of the page.</Empty>
      ) : (
        <ol className="divide-y">
          {d.problems.map((p) => (
            <li key={p.problem_id} className="flex flex-wrap items-start gap-x-4 gap-y-2 py-3.5 first:pt-0 last:pb-0">
              <Rank n={p.rank} />
              <div className="min-w-0 flex-1 basis-60 space-y-0.5">
                <p className="font-semibold leading-snug">{p.problem}</p>
                <p className="text-sm text-muted-foreground"><span className="font-medium text-foreground/75">{p.team}:</span> {p.step}</p>
              </div>
              <div className="flex flex-col items-start gap-1 sm:items-end">
                <UrgencyBadge severity={p.severity} />
                <span className="num text-sm">{plural(p.complaints, "complaint")}, {p.stores ? plural(p.stores, "store") : "no store named"}</span>
                <Change text={p.change} direction={p.direction} />
              </div>
            </li>
          ))}
        </ol>
      )}
    </Section>
  )
}

export default function HomePage() {
  const q = useScoped<Home>("home", "/home")
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={5} />
  const d = q.data
  return (
    <>
      <Hero d={d} />
      <Overview />
      <div className="grid gap-6 lg:grid-cols-3">
        <FixFirst d={d} />
        <div className="space-y-6">
          {d.first && (
            <Section title="The top problem, week by week" description={d.first.problem}>
              <WeekBars points={d.first.history} />
            </Section>
          )}
          <Section title="Biggest change since last week">
            <p className="text-[0.95rem] leading-relaxed">{d.biggest_change.text}</p>
          </Section>
        </div>
      </div>
      <div className="grid gap-6 lg:grid-cols-3">
        <Section title="Latest urgent messages" description="Someone could get hurt or sick. Deal with these today." className="lg:col-span-2">
          {d.latest_urgent.length === 0 ? (
            <Empty title="No urgent messages this week" />
          ) : (
            <ul className="space-y-2.5">
              {d.latest_urgent.map((m) => (
                <li key={m.id} className="relative rounded-xl border bg-card py-3 pr-4 pl-5 before:absolute before:inset-y-3 before:left-0 before:w-[3px] before:rounded-full before:bg-urgent">
                  <div className="flex flex-wrap items-baseline justify-between gap-x-3">
                    <p className="font-semibold">{m.problem}</p>
                    <p className="num text-xs text-muted-foreground">{m.store} · {when(m.when)}</p>
                  </div>
                  <p className="mt-1 line-clamp-2 text-sm text-foreground/80">“{m.text}”</p>
                </li>
              ))}
            </ul>
          )}
        </Section>
        <Section title="Where the complaints are" description={d.where.by === "region" ? "Complaints by region this week." : "The stores with the most complaints this week."}>
          {d.where.rows.length ? <RankBars rows={d.where.rows} /> : <Empty title="No complaints this week" />}
        </Section>
      </div>
      <Collapsible className="group/w rounded-xl border bg-card">
        <CollapsibleTrigger className="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium">
          <BookOpen className="size-4 text-muted-foreground" />What do the words on this site mean?
          <ChevronDown className="ml-auto size-4 text-muted-foreground transition-transform group-data-[open]/w:rotate-180" />
        </CollapsibleTrigger>
        <CollapsibleContent className="panel-height">
          <dl className="grid gap-3 border-t px-4 py-4 sm:grid-cols-2">
            {Object.entries(WORDS).map(([w, t]) => (
              <div key={w}><dt className="font-semibold">{w}</dt><dd className="text-sm text-muted-foreground">{t}</dd></div>
            ))}
          </dl>
        </CollapsibleContent>
      </Collapsible>
    </>
  )
}
