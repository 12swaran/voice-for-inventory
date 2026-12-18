import { useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { CheckCircle2, ClipboardCheck, Copy, Download, Gauge, Ghost, Loader2, MessageSquarePlus, Play, RotateCcw, ScrollText, Terminal, XCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { GhostLive, useGhostJob, type GhostJob } from "@/components/ghost"
import { MessageStack } from "@/components/message-list"
import { ErrorNote, Loading, PageHeader, Section, Stat, plural } from "@/components/shared"
import { useView, ViewTabs } from "@/components/views"
import { downloadText, get, send, type Message } from "@/lib/api"
import { useScope } from "@/lib/scope"
import { ComplaintTester } from "@/pages/try"

const VIEWS = [
  { value: "detector", label: "Run the detector", icon: Play },
  { value: "ghost", label: "Ghost Manager", icon: Ghost },
  { value: "test", label: "Test a complaint", icon: MessageSquarePlus },
  { value: "scores", label: "Scores and precision", icon: Gauge },
  { value: "terminal", label: "Run it yourself", icon: Terminal },
  { value: "method", label: "Method and records", icon: ScrollText },
]

function CopyBlock({ text }: { text: string }) {
  const [done, setDone] = useState(false)
  return (
    <div className="group relative">
      <pre className="overflow-x-auto rounded-lg bg-muted px-4 py-3 pr-12 font-mono text-[0.8rem] leading-relaxed whitespace-pre-wrap break-all">{text}</pre>
      <Button variant="ghost" size="icon-sm" className="absolute top-2 right-2" aria-label="Copy"
        onClick={() => { navigator.clipboard?.writeText(text); setDone(true); setTimeout(() => setDone(false), 1500) }}>
        {done ? <ClipboardCheck /> : <Copy />}
      </Button>
    </div>
  )
}

type DetectorInfo = { first_day: string; last_day: string; default: string; sample: string | null; command: string }
type DetectorRun = {
  ok: boolean; monday: string; sunday: string; command: string; log: string; seconds: number
  matches?: boolean; flags?: { problem: string; store: string; score: number; evidence: Message[] }[]; csv?: string; file_name?: string
}

function Detector() {
  const { week } = useScope()
  const info = useQuery({ queryKey: ["lab-detector", week], queryFn: () => get<DetectorInfo>("/lab/detector", { week }) })
  const [day, setDay] = useState("")
  const run = useMutation({ mutationFn: (d: string) => send<DetectorRun>("/lab/detector", { day: d }) })
  if (info.isError) return <ErrorNote error={info.error} />
  if (!info.data) return <Loading rows={3} />
  const chosen = day || info.data.default
  const r = run.data
  return (
    <div className="space-y-5">
      <Section title="Run the official detector" description="It checks every store in every region for unusual increases, using only messages up to the Sunday of the chosen week. This is the same program the judges run.">
        <form className="flex flex-wrap items-end gap-3" onSubmit={(e) => { e.preventDefault(); run.mutate(chosen) }}>
          <label className="grid gap-1.5 text-sm font-medium">Any day in the week to check
            <Input type="date" value={chosen} min={info.data.first_day} max={info.data.last_day} onChange={(e) => setDay(e.target.value)} className="w-48" />
          </label>
          <Button type="submit" size="lg" disabled={run.isPending}>{run.isPending ? <Loader2 className="animate-spin" /> : <Play />}Run the detector</Button>
          {info.data.sample && <Button type="button" variant="ghost" onClick={() => setDay(info.data.sample!)}>Use a week that has a warning</Button>}
        </form>
      </Section>
      {run.isError && <ErrorNote error={run.error} />}
      {r && (
        <div className="page-in space-y-4">
          {!r.ok ? (
            <p className="flex items-center gap-2 rounded-xl bg-urgent-soft px-4 py-3 text-sm text-urgent"><XCircle className="size-4" />The detector stopped with an error. The log below says why.</p>
          ) : (
            <>
              <p className="text-sm text-muted-foreground">Checked {r.monday} to {r.sunday} in {r.seconds.toFixed(1)} s.</p>
              <div className="grid gap-4 sm:grid-cols-2">
                <Stat label="Warnings found" value={r.flags?.length ?? 0} tone="soon" note="Never more than three in one week." />
                <Card className="gap-1 py-4"><CardContent className="space-y-1">
                  <p className="text-sm text-muted-foreground">Matches what the dashboard shows</p>
                  <p className={r.matches ? "flex items-center gap-2 text-lg font-bold text-calm" : "flex items-center gap-2 text-lg font-bold text-soon"}>
                    {r.matches ? <CheckCircle2 className="size-5" /> : <XCircle className="size-5" />}{r.matches ? "Yes, exactly" : "No, they differ"}</p>
                </CardContent></Card>
              </div>
              {r.flags?.map((f) => (
                <Section key={f.problem + f.store} title={f.problem} description={`${f.store} · ranking score ${f.score.toFixed(2)} (1.00 is the alarm line; not a probability)`}>
                  <MessageStack items={f.evidence} openFirst={false} />
                </Section>
              ))}
              {r.csv && <Button variant="outline" onClick={() => downloadText(r.csv!, r.file_name ?? "flags.csv")}><Download />Download the flags file</Button>}
            </>
          )}
          <details className="text-sm [&_summary]:cursor-pointer">
            <summary className="font-medium text-muted-foreground hover:text-foreground">The command and its output</summary>
            <div className="mt-2 space-y-2"><CopyBlock text={r.command} /><pre className="max-h-64 overflow-auto rounded-lg border px-4 py-3 font-mono text-xs whitespace-pre-wrap">{r.log}</pre></div>
          </details>
        </div>
      )}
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

function GhostDemo() {
  const client = useQueryClient()
  const info = useQuery({ queryKey: ["ghost-demo"], queryFn: () => get<{ store: string; gemini: boolean }>("/ghost/demo") })
  const [job, setJob] = useState<GhostJob | null>(null)
  const start = useMutation({ mutationFn: () => send<GhostJob>("/ghost/demo"), onSuccess: (j) => { client.setQueryData(["ghost-job", j.id], j); setJob(j) } })
  const reset = () => { if (job) void send(`/ghost/demo/${job.id}`, undefined, "DELETE"); setJob(null) }
  return (
    <div className="space-y-5">
      <Section title="Ghost Manager" description={`Try a fridge breakdown at ${info.data?.store ?? "a practice store"} on a separate copy of the original data. Six reviews and six shift notes go through the real classifier and warning finder, then Ghost Manager looks into the warning the way it does for real ones.`}>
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

type Scores = {
  classification: number; serious_caught: { caught: number; of: number; critical_caught: number; critical_of: number }
  precision_statement: string; escalation_rule: string
  methods: { test: string; records: number; marked: number; truly: number; serious_marked: number; serious_truly: number; recall: number }[]
  flag_precision: { value: number; flags: number } | null
  languages: { language: string; records: number; score: number; low: number; high: number; issue_correct: number; serious_caught: number; serious_of: number }[]
  primary_oof: number; primary_in_sample: number | null; classification_oof: number; lead_score: number
  folds: { name: string; score: number }[]
  simulation: { worlds: number; coverage: number; lead: number; false_per_week: number; by_format: { format: string; coverage: number }[] }
  safety: { found: number; serious: number }
}

function ScoresView() {
  const q = useQuery({ queryKey: ["lab-scores"], queryFn: () => get<Scores>("/lab/scores") })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={4} />
  const s = q.data
  const n = (x: number) => x.toFixed(3)
  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Classification score" value={s.classification} format={n} note="Held-out weeks 11–13." />
        <Stat label="Serious messages caught" value={s.serious_caught.caught} format={(x) => `${Math.round(x)} of ${s.serious_caught.of}`} note={`Critical: ${s.serious_caught.critical_caught} of ${s.serious_caught.critical_of}.`} />
        <Stat label="Primary score (out-of-fold)" value={s.primary_oof} format={n} note={s.primary_in_sample ? `In-sample ${n(s.primary_in_sample)}.` : undefined} />
        <Stat label="Warning lead score" value={s.lead_score} format={n} note="How early warnings come, out-of-fold." />
      </div>
      <Section title="How often 'needs a manager' is right" description={s.escalation_rule}>
        <Table>
          <TableHeader><TableRow><TableHead>Test</TableHead><TableHead className="text-right">Messages</TableHead><TableHead className="text-right">Marked for a manager</TableHead>
            <TableHead className="text-right">Truly need action</TableHead><TableHead className="text-right">Serious marked</TableHead><TableHead className="text-right">Of those, truly need action</TableHead><TableHead className="text-right">Serious ones caught</TableHead></TableRow></TableHeader>
          <TableBody>{s.methods.map((m) => (
            <TableRow key={m.test}><TableCell className="font-medium whitespace-normal">{m.test}</TableCell><TableCell className="num text-right">{m.records.toLocaleString()}</TableCell><TableCell className="num text-right">{m.marked}</TableCell>
              <TableCell className="num text-right">{m.truly}%</TableCell><TableCell className="num text-right">{m.serious_marked}</TableCell><TableCell className="num text-right">{m.serious_truly}%</TableCell><TableCell className="num text-right">{m.recall}%</TableCell></TableRow>
          ))}</TableBody>
        </Table>
        <p className="mt-3 text-sm text-muted-foreground">{s.precision_statement}</p>
        {s.flag_precision && <p className="mt-1 text-sm text-muted-foreground">Warnings that matched a real incident: {s.flag_precision.value.toFixed(2)} across {plural(s.flag_precision.flags, "warning")}.</p>}
      </Section>
      <div className="grid gap-6 lg:grid-cols-2">
        <Section title="By language" description="The 95% range shows how much the score could move with different messages.">
          <Table>
            <TableHeader><TableRow><TableHead>Language</TableHead><TableHead className="text-right">Messages</TableHead><TableHead className="text-right">Score</TableHead><TableHead className="text-right">Range</TableHead><TableHead className="text-right">Problem right</TableHead><TableHead className="text-right">Serious caught</TableHead></TableRow></TableHeader>
            <TableBody>{s.languages.map((l) => (
              <TableRow key={l.language}><TableCell className="font-medium">{l.language}</TableCell><TableCell className="num text-right">{l.records}</TableCell><TableCell className="num text-right">{n(l.score)}</TableCell>
                <TableCell className="num text-right">{n(l.low)}–{n(l.high)}</TableCell><TableCell className="num text-right">{l.issue_correct}%</TableCell><TableCell className="num text-right">{l.serious_caught} of {l.serious_of}</TableCell></TableRow>
            ))}</TableBody>
          </Table>
        </Section>
        <Section title="Each held-out fold">
          <div className="space-y-2">
            {s.folds.map((f) => (
              <div key={f.name} className="flex items-center gap-3 text-sm">
                <span className="w-24 shrink-0 capitalize text-muted-foreground">{f.name.replace(/_/g, " ")}</span>
                <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-muted"><div className="grow-x h-full rounded-full bg-primary" style={{ width: `${f.score * 100}%` }} /></div>
                <span className="num w-12 text-right font-medium">{n(f.score)}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-sm text-muted-foreground">Out-of-fold classification score {n(s.classification_oof)}.</p>
        </Section>
      </div>
      <Section title="Practice incidents" description={`${s.simulation.worlds.toLocaleString()} made-up incidents were added to the real data to see how often the warning finder catches them.`}>
        <div className="grid gap-4 sm:grid-cols-3">
          <Stat label="Incidents caught" value={s.simulation.coverage} format={(x) => `${Math.round(x)}%`} />
          <Stat label="Lead score" value={s.simulation.lead} format={n} />
          <Stat label="False warnings per week" value={s.simulation.false_per_week} format={(x) => x.toFixed(1)} note="In weeks with no incident." />
        </div>
        <p className="mt-3 text-sm text-muted-foreground">By store format: {s.simulation.by_format.map((f) => `${f.format} ${f.coverage}%`).join(", ")}. Safety word check: {s.safety.found} messages found, {s.safety.serious} truly serious.</p>
      </Section>
    </div>
  )
}

function Commands() {
  const q = useQuery({ queryKey: ["lab-commands"], queryFn: () => get<{ one_week: string; all_weeks: string; evaluator: string }>("/lab/commands") })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={3} />
  return (
    <div className="space-y-5">
      <Section title="One week" description="Run the official detector for the latest week from the project folder."><CopyBlock text={q.data.one_week} /></Section>
      <Section title="The last 13 weeks" description="One flags file for each week."><CopyBlock text={q.data.all_weeks} /></Section>
      <Section title="Score the predictions" description="Compares the submission with the labelled answers."><CopyBlock text={q.data.evaluator} /></Section>
    </div>
  )
}

type Method = {
  how: { title: string; text: string }[]; priority_formula: string
  dataset: { name: string; key: string; rows: number | null; hash: string; build_seconds: number | null; source: string; artifacts: string }
  corrections: number; correction_rows: Record<string, unknown>[]; audit: Record<string, unknown>[]; files: Record<string, unknown>
}

function RecordTable({ rows }: { rows: Record<string, unknown>[] }) {
  if (!rows.length) return <p className="text-sm text-muted-foreground">Nothing saved yet.</p>
  const cols = Object.keys(rows[0])
  return (
    <div className="max-h-80 overflow-auto rounded-lg border">
      <Table>
        <TableHeader><TableRow>{cols.map((c) => <TableHead key={c}>{c.replace(/_/g, " ")}</TableHead>)}</TableRow></TableHeader>
        <TableBody>{rows.map((r, i) => <TableRow key={i}>{cols.map((c) => <TableCell key={c} className="max-w-64 truncate">{String(r[c] ?? "")}</TableCell>)}</TableRow>)}</TableBody>
      </Table>
    </div>
  )
}

function MethodView() {
  const q = useQuery({ queryKey: ["lab-method"], queryFn: () => get<Method>("/lab/method") })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={3} />
  const d = q.data
  return (
    <div className="space-y-5">
      <Section title="How it works">
        <dl className="space-y-3 text-sm">
          {d.how.map((h) => <div key={h.title}><dt className="font-semibold">{h.title}</dt><dd className="text-muted-foreground">{h.text}</dd></div>)}
        </dl>
        <p className="mt-4 mb-1.5 text-sm font-semibold">The priority formula</p>
        <CopyBlock text={d.priority_formula} />
      </Section>
      <Section title="The data in use">
        <dl className="grid gap-3 text-sm sm:grid-cols-2">
          {[["Name", d.dataset.name], ["Messages", d.dataset.rows?.toLocaleString() ?? "?"], ["Fingerprint", d.dataset.hash], ["Built in", d.dataset.build_seconds ? `${d.dataset.build_seconds.toFixed(1)} s` : "?"], ["Source folder", d.dataset.source], ["Results folder", d.dataset.artifacts]].map(([k, v]) => (
            <div key={k} className="rounded-lg bg-muted/60 px-3 py-2"><dt className="text-xs text-muted-foreground">{k}</dt><dd className="font-medium break-all">{v}</dd></div>
          ))}
        </dl>
      </Section>
      <Section title={`Corrections saved on this computer (${d.corrections})`} description="A person's correction always wins over the model."><RecordTable rows={d.correction_rows} /></Section>
      <Section title="Activity log" description="The last 50 saved actions."><RecordTable rows={d.audit} /></Section>
      <Section title="Build records" description="The files written when the data was processed.">
        <div className="space-y-2">
          {Object.entries(d.files).map(([name, body]) => (
            <details key={name} className="rounded-lg border px-3 py-2 text-sm [&_summary]:cursor-pointer">
              <summary className="font-medium">{name}</summary>
              <pre className="mt-2 max-h-72 overflow-auto font-mono text-xs">{JSON.stringify(body, null, 2)}</pre>
            </details>
          ))}
        </div>
      </Section>
    </div>
  )
}

export default function JudgesPage() {
  const [view, setView] = useView(VIEWS)
  return (
    <>
      <PageHeader title="For judges" description="Run the official detector, try Ghost Manager on a practice incident, and see the scores and how they were measured." />
      <ViewTabs views={VIEWS} value={view} onChange={setView} />
      {view === "detector" && <Detector />}
      {view === "ghost" && <GhostDemo />}
      {view === "test" && <ComplaintTester />}
      {view === "scores" && <ScoresView />}
      {view === "terminal" && <Commands />}
      {view === "method" && <MethodView />}
    </>
  )
}
