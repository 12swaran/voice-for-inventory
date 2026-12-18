import { useState } from "react"
import { useQuery, useQueryClient, useMutation } from "@tanstack/react-query"
import { Check, ChevronDown, Download, Loader2, Play, RotateCcw, RotateCw, ScanSearch } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { WeekBars } from "@/components/charts"
import { when } from "@/lib/format"
import { Details, ErrorNote, Section, Loading } from "@/components/shared"
import { get, href, send } from "@/lib/api"
import { useScope } from "@/lib/scope"
import { cn } from "@/lib/utils"

type Report = {
  issue: string; store: string; store_id: string; issue_id: string; week: string; mentions: number; expected?: number
  history: { week: string; mentions: number | null }[]; hypothesis: string; owner: string; action: string; mode: string
  simulated: boolean; verification: string; reason: string; citations: string[]
  evidence: { id: string; channel: string; date: string; text: string }[]
  steps: { tool: string; finding: string }[]
  comparison: { peer_mentions: number; peer_total: number; stores: number }
}

export type GhostJob = {
  id: string; title: string; demo: boolean; pending: boolean; current: string; activity: { label: string; finding: string }[]
  error: string | null; saved: boolean; demo_count: number; detected: boolean; preview: { id: string; text: string } | null
  report: Report | null; tools: Record<string, string>; can_retry: boolean; warning_key?: string
}

const CHANNEL: Record<string, string> = { in_app: "App", call_centre_ticket: "Customer call", online_review: "Review", staff_shift_note: "Shift note" }

function useGhostJob(initial: GhostJob) {
  return useQuery({
    queryKey: ["ghost-job", initial.id],
    queryFn: () => get<GhostJob>(`/ghost/job/${initial.id}`),
    initialData: initial,
    refetchInterval: (q) => (q.state.data?.pending ? 500 : false),
  })
}

function Steps({ items }: { items: { label: string; finding: string }[] }) {
  return (
    <ol className="space-y-1.5">
      {items.map((s, i) => (
        <li key={i} className="flex items-start gap-2.5 text-sm">
          <span className="mt-0.5 grid size-4 shrink-0 place-items-center rounded-full bg-calm-soft text-calm"><Check className="size-3" /></span>
          <span className="font-medium">{s.label}</span>
          <span className="text-muted-foreground">{s.finding}</span>
        </li>
      ))}
    </ol>
  )
}

export function GhostReport({ r, jobId, tools = {} }: { r: Report; jobId: string; tools?: Record<string, string> }) {
  const findings = Object.fromEntries(r.steps.map((s) => [s.tool, s.finding]))
  const history = [...r.history, { week: r.week, mentions: r.mentions }].map((h) => ({
    label: new Date(h.week).toLocaleDateString("en-GB", { day: "2-digit", month: "short" }), count: h.mentions,
  }))
  const action = r.action.split("; ").map((p) => p.charAt(0).toUpperCase() + p.slice(1)).join(". ").replace(/\.$/, "")
  const ordered = [...r.evidence].sort((a, b) => Number(!r.citations.includes(a.id)) - Number(!r.citations.includes(b.id)))
  return (
    <div className="space-y-4">
      <div className="grid gap-5 md:grid-cols-[1fr_1.1fr]">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-muted-foreground">{r.simulated ? "Practice run · " : ""}Week of {when(r.week, false)} · {r.mode} check</p>
          <p className="text-lg font-bold leading-snug">{r.issue}</p>
          <p className="text-sm text-muted-foreground">{r.store}</p>
          <p className="num pt-1 text-2xl font-bold">{r.mentions} <span className="text-base font-medium text-muted-foreground">mentions{r.expected !== undefined ? `, about ${r.expected.toFixed(1)} is normal` : ""}</span></p>
          <p className="text-sm text-muted-foreground">{findings.customers} · {findings.staff}</p>
        </div>
        <div className="rounded-lg bg-muted/50 p-3">
          <p className="mb-2 text-xs font-medium text-muted-foreground">{findings.history}</p>
          <WeekBars points={history.slice(-8)} className="h-28" />
        </div>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="rounded-lg border border-soon/30 bg-soon-soft/60 p-3">
          <p className="text-xs font-semibold text-soon">Possible cause, not confirmed</p>
          <p className="mt-1 text-sm">{r.hypothesis}</p>
        </div>
        <div className="rounded-lg border border-primary/25 bg-accent p-3">
          <p className="text-xs font-semibold text-accent-foreground">Next step for {r.owner}</p>
          <p className="mt-1 text-sm">{action}.</p>
        </div>
      </div>
      <Details boxed summary={<>The {ordered.length} original messages</>}>
        <ul className="mt-2 space-y-2">
          {ordered.map((e) => (
            <li key={e.id} className="rounded-md bg-muted/50 px-3 py-2 text-sm">
              <p className="text-xs text-muted-foreground">{CHANNEL[e.channel] ?? e.channel} · {when(e.date)}{r.citations.includes(e.id) ? " · Used in the finding" : ""}</p>
              <p className="mt-0.5">{e.text}</p>
            </li>
          ))}
        </ul>
      </Details>
      <Details boxed summary={<>What it checked ({r.steps.length} checks)</>}>
        <div className="mt-2 space-y-2">
          <Steps items={r.steps.map((s) => ({ label: tools[s.tool] ?? s.tool, finding: s.finding }))} />
          <p className="text-xs leading-relaxed text-muted-foreground">
            {r.comparison.stores ? `${r.comparison.peer_mentions} of ${r.comparison.peer_total} messages at other stores of the same kind in the region. ` : ""}
            A dash on the chart means no messages from the store that week. {r.verification} {r.reason}
          </p>
        </div>
      </Details>
      <div className="flex flex-wrap gap-2">
        <Button variant="outline" size="sm" render={<a href={href(`/ghost/job/${jobId}/download`, { kind: "html" })} download />}><Download />Download this check</Button>
        <Button variant="ghost" size="sm" render={<a href={href(`/ghost/job/${jobId}/download`, { kind: "json" })} download />}>JSON</Button>
      </div>
    </div>
  )
}

export function GhostLive({ job }: { job: GhostJob }) {
  if (job.error) return <p className="text-sm text-soon">{job.error}</p>
  if (job.report) return <GhostReport r={job.report} jobId={job.id} tools={job.tools} />
  return (
    <div className="space-y-3">
      <p className="flex items-center gap-2 text-sm font-medium">
        <Loader2 className="size-4 animate-spin text-primary" />
        {job.current ? `${job.current}…` : `${job.activity.length} checks done`}
      </p>
      {job.preview && (
        <div className="rounded-lg border border-soon/30 bg-soon-soft/60 p-3 text-sm">
          <p className="text-xs font-semibold text-soon">Practice shift note · {job.preview.id}</p>
          <p className="mt-1">{job.preview.text}</p>
        </div>
      )}
      <Steps items={job.activity} />
    </div>
  )
}

function GhostCard({ initial, open }: { initial: GhostJob; open: boolean }) {
  const { week, region } = useScope()
  const job = useGhostJob(initial).data
  const client = useQueryClient()
  const retry = useMutation({
    mutationFn: () => send<GhostJob>(`/ghost/job/${job.id}/retry?week=${week}&region=${encodeURIComponent(region)}`),
    onSuccess: (j) => client.setQueryData(["ghost-job", j.id], j),
  })
  return (
    <Collapsible defaultOpen={open} className="group/g rounded-xl border bg-card">
      <CollapsibleTrigger className="flex w-full items-center gap-3 px-4 py-3 text-left">
        <span className={cn("grid size-8 place-items-center rounded-lg", job.pending ? "bg-accent text-primary" : "bg-calm-soft text-calm")}>
          {job.pending ? <Loader2 className="size-4 animate-spin" /> : <ScanSearch className="size-4" />}
        </span>
        <span className="flex-1">
          <span className="block text-sm font-semibold">Ghost Manager looked into {job.title}</span>
          <span className="block text-xs text-muted-foreground">{job.pending ? "Checking the messages now…" : job.error ? "Could not finish" : "Finished. Open to read what it found."}</span>
        </span>
        <ChevronDown className="size-4 text-muted-foreground transition-transform group-data-[open]/g:rotate-180" />
      </CollapsibleTrigger>
      <CollapsibleContent className="panel-height">
        <div className="space-y-3 border-t px-4 py-4">
          {job.can_retry && <Button size="sm" variant="outline" onClick={() => retry.mutate()} disabled={retry.isPending}><RotateCw />Check again with Gemini</Button>}
          <GhostLive job={job} />
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}

/** Ghost Manager's look into this week's warnings (or one past warning). Explains when no warnings match. */
export function GhostPanel({ warningKey, openFirst = true }: { warningKey?: string; openFirst?: boolean }) {
  const { week, region } = useScope()
  const q = useQuery({
    queryKey: ["ghost", week, region, warningKey],
    queryFn: () => get<{ jobs: GhostJob[] }>("/ghost", { week, region, key: warningKey }),
    enabled: !!week,
  })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={2} />
  if (!q.data.jobs.length) return <p className="text-sm text-muted-foreground">No warnings for this week and region. Choose another week to see its investigations.</p>
  return (
    <div className="space-y-2">
      {q.data.jobs.map((j, i) => <GhostCard key={j.id} initial={j} open={openFirst && i === 0} />)}
    </div>
  )
}

function GhostDemoRun({ initial, onReset }: { initial: GhostJob; onReset: () => void }) {
  const job = useGhostJob(initial).data
  return (
    <Section title={job.pending ? "The practice incident is running" : "Ghost Manager's report"} description={job.detected === false && !job.pending ? "The warning finder did not raise a warning for the practice incident." : undefined}
      action={<Button variant="outline" size="sm" onClick={onReset}><RotateCcw />Reset</Button>}>
      <GhostLive job={job} />
    </Section>
  )
}

export function GhostDemo() {
  const client = useQueryClient()
  const info = useQuery({ queryKey: ["ghost-demo"], queryFn: () => get<{ store: string; gemini: boolean }>("/ghost/demo") })
  const [job, setJob] = useState<GhostJob | null>(null)
  const start = useMutation({ mutationFn: () => send<GhostJob>("/ghost/demo"), onSuccess: (j) => { client.setQueryData(["ghost-job", j.id], j); setJob(j) } })
  const reset = () => { if (job) void send(`/ghost/demo/${job.id}`, undefined, "DELETE"); setJob(null) }
  return (
    <div className="space-y-5">
      <Section title="Practice incident" description={`Try a fridge breakdown at ${info.data?.store ?? "a practice store"} on a separate copy of the original data. Six reviews and six shift notes go through the real classifier and warning finder, then Ghost Manager looks into the warning the way it does for real ones.`}>
        <div className="space-y-3">
          <p className="text-sm text-muted-foreground">{info.data?.gemini
            ? "Gemini receives summary counts, topic labels and anonymous references. The original messages stay on this computer."
            : "Offline checks are used. Add GHOST_MANAGER_API_KEY to the private .env file to use Gemini."}</p>
          {!job && <Button size="lg" onClick={() => start.mutate()} disabled={start.isPending}>{start.isPending ? <Loader2 className="animate-spin" /> : <Play />}Start a practice incident</Button>}
          {start.isError && <ErrorNote error={start.error} />}
        </div>
      </Section>
      {job && <GhostDemoRun key={job.id} initial={job} onReset={reset} />}
    </div>
  )
}
