import { useRef, useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { CheckCircle2, Database, FileSpreadsheet, FolderOpen, Loader2, MessageSquarePlus, TriangleAlert, Undo2, Upload, XCircle } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { Progress } from "@/components/ui/progress"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Field } from "@/components/message-list"
import { ErrorNote, PageHeader, Section, Stat, UrgencyBadge, Details } from "@/components/shared"
import { useView } from "@/hooks/use-view"
import { ViewTabs } from "@/components/views"
import { downloadText, get, send, upload, type Option, type Severity } from "@/lib/api"
import { cn } from "@/lib/utils"

type Result = {
  problem: string; severity: Severity; urgency: string; team: string; actionable: boolean; store: string | null; check: boolean
  check_reason: string; next_step: string; why_severity: string; why_actionable: string; words: string[]
  candidates: { code: string; problem: string; score: number }[]; margin: number; review_below: number; language: string
}

const VIEWS = [
  { value: "one", label: "Test a complaint", icon: MessageSquarePlus },
  { value: "file", label: "Check a whole file", icon: FileSpreadsheet },
  { value: "data", label: "Use different data", icon: Database },
]

export function ComplaintTester() {
  const opts = useQuery({ queryKey: ["try-options"], queryFn: () => get<{ channels: Option[]; stores: Option[] }>("/try/options") })
  const [text, setText] = useState("")
  const [channel, setChannel] = useState("")
  const [store, setStore] = useState("")
  const [rating, setRating] = useState("")
  const run = useMutation({
    mutationFn: () => send<Result>("/try/classify", { text, channel: channel || null, store_id: store || null, rating: rating ? Number(rating) : null }),
  })
  const channels = [{ value: "", label: "Not given" }, ...(opts.data?.channels ?? [])]
  const stores = [{ value: "", label: "Not given (look for it in the text)" }, ...(opts.data?.stores ?? [])]
  const ratings = [{ value: "", label: "Not given" }, ...[1, 2, 3, 4, 5].map((n) => ({ value: String(n), label: `${n} of 5` }))]
  const r = run.data
  return (
    <div className="space-y-5">
      <Section title="Type a complaint" description="English, Hinglish, Tamil or Marathi in English letters. The saved model reads it exactly like a real message.">
        <form className="space-y-4" onSubmit={(e) => { e.preventDefault(); run.mutate() }}>
          <Textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} placeholder="Example: freezer band hai, ice cream melt ho gaya" aria-label="Complaint" className="text-[0.95rem]" />
          <div className="grid gap-3 sm:grid-cols-3">
            <Field label="Where it came from"><Select value={channel} onValueChange={(v) => setChannel(v ?? "")} items={channels}><SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>{channels.map((c) => <SelectItem key={c.value || "none"} value={c.value}>{c.label}</SelectItem>)}</SelectContent></Select></Field>
            <Field label="Store"><Select value={store} onValueChange={(v) => setStore(v ?? "")} items={stores}><SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent className="max-h-72">{stores.map((c) => <SelectItem key={c.value || "none"} value={c.value}>{c.label}</SelectItem>)}</SelectContent></Select></Field>
            <Field label="Star rating"><Select value={rating} onValueChange={(v) => setRating(v ?? "")} items={ratings}><SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
              <SelectContent>{ratings.map((c) => <SelectItem key={c.value || "none"} value={c.value}>{c.label}</SelectItem>)}</SelectContent></Select></Field>
          </div>
          <Button type="submit" size="lg" disabled={!text.trim() || run.isPending}>{run.isPending ? <Loader2 className="animate-spin" /> : null}Read this complaint</Button>
        </form>
      </Section>
      {run.isError && <ErrorNote error={run.error} />}
      {r && (
        <Card className="page-in">
          <CardContent className="space-y-4">
            <div className="flex flex-wrap items-center gap-3"><h3 className="text-xl font-bold">{r.problem}</h3><UrgencyBadge severity={r.severity} /></div>
            <dl className="grid gap-3 sm:grid-cols-4">
              {[["Who fixes it", r.team], ["Clear action to take", r.actionable ? "Yes" : "No"], ["Store", r.store ?? "Not found"], ["A person should check", r.check ? "Yes" : "No"]].map(([k, v]) => (
                <div key={k} className="rounded-lg bg-muted/60 px-3 py-2"><dt className="text-xs font-medium text-muted-foreground">{k}</dt><dd className="font-semibold">{v}</dd></div>
              ))}
            </dl>
            {r.severity === "critical" && (
              <p className="flex items-start gap-2 rounded-lg bg-urgent-soft px-3 py-2 text-sm text-urgent"><TriangleAlert className="mt-0.5 size-4 shrink-0" />
                <span><b>Deal with this today.</b> One urgent complaint needs a person to check it, even though one complaint alone never raises a warning.</span></p>
            )}
            <p><b>Next step:</b> {r.next_step}</p>
            <p className="text-sm"><b>Why this urgency:</b> {r.why_severity}</p>
            <p className="text-sm"><b>Why {r.actionable ? "there is" : "there is no"} clear action:</b> {r.why_actionable}</p>
            {r.check_reason && <p className="rounded-lg bg-soon-soft px-3 py-2 text-sm text-soon"><b>Check this one:</b> {r.check_reason}.</p>}
            <Details summary="How the model decided (technical details)">
              <div className="mt-3 space-y-2">
                <p>Words that pushed it towards this problem: {r.words.join(", ") || "none; it relied on spelling patterns and context"}</p>
                <Table>
                  <TableHeader><TableRow><TableHead>Code</TableHead><TableHead>Closest problems</TableHead><TableHead className="text-right">Model score</TableHead></TableRow></TableHeader>
                  <TableBody>{r.candidates.map((c) => <TableRow key={c.code}><TableCell className="num">{c.code}</TableCell><TableCell>{c.problem}</TableCell><TableCell className="num text-right">{c.score.toFixed(3)}</TableCell></TableRow>)}</TableBody>
                </Table>
                <p className="text-xs text-muted-foreground">Gap between the two best: {r.margin.toFixed(2)} (below {r.review_below.toFixed(2)} asks for a person to check). Scores are not probabilities. Estimated language: {r.language}.</p>
              </div>
            </Details>
          </CardContent>
        </Card>
      )}
    </div>
  )
}

type FileResult = {
  counts: { total: number; actionable: number; serious: number; check: number }
  rows: { text: string; problem: string; severity: Severity; actionable: boolean; store: string | null; team: string; check_reason: string; next_step: string }[]
  csv: string
}

function DropZone({ accept, label, onFile, busy }: { accept: string; label: string; onFile: (f: File) => void; busy?: boolean }) {
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  return (
    <button type="button" onClick={() => input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) onFile(f) }}
      className={cn("flex w-full flex-col items-center gap-2 rounded-xl border-2 border-dashed px-6 py-10 text-center transition", over ? "border-primary bg-accent" : "hover:border-primary/40 hover:bg-muted/40")}>
      {busy ? <Loader2 className="size-6 animate-spin text-primary" /> : <Upload className="size-6 text-muted-foreground" />}
      <span className="font-semibold">{busy ? "Working…" : label}</span>
      <span className="text-sm text-muted-foreground">Drop it here or click to choose</span>
      <input ref={input} type="file" accept={accept} className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = "" }} />
    </button>
  )
}

function FileChecker() {
  const run = useMutation({ mutationFn: (f: File) => upload<FileResult>("/try/file", f) })
  const d = run.data
  return (
    <div className="space-y-5">
      <Section title="Check a whole file" description="Upload a CSV with a text column. feedback_id, channel, created_at, store_id and rating are optional. The results are shown here only and are not added to the dashboard.">
        <DropZone accept=".csv" label="Choose a CSV file" onFile={(f) => run.mutate(f)} busy={run.isPending} />
      </Section>
      {run.isError && <ErrorNote error={run.error} />}
      {d && (
        <>
          <div className="grid gap-4 sm:grid-cols-4">
            <Stat label="Read" value={d.counts.total} /><Stat label="Clear action to take" value={d.counts.actionable} />
            <Stat label="Urgent or serious" value={d.counts.serious} tone="urgent" /><Stat label="A person should check" value={d.counts.check} tone="soon" />
          </div>
          <Section title="Results" action={<Button variant="outline" size="sm" onClick={() => downloadText(d.csv, "classified_feedback.csv")}>Download all (CSV)</Button>}
            description={d.counts.total > d.rows.length ? `Showing the first ${d.rows.length} of ${d.counts.total.toLocaleString()}. The download has all of them.` : undefined}>
            <div className="max-h-[560px] overflow-auto">
              <Table>
                <TableHeader><TableRow><TableHead>Message</TableHead><TableHead>Problem</TableHead><TableHead>How urgent</TableHead><TableHead>Store</TableHead><TableHead>Who fixes it</TableHead><TableHead>Check because</TableHead></TableRow></TableHeader>
                <TableBody>{d.rows.map((r, i) => (
                  <TableRow key={i}><TableCell className="max-w-80 whitespace-normal">{r.text}</TableCell><TableCell className="whitespace-normal">{r.problem}</TableCell>
                    <TableCell><UrgencyBadge severity={r.severity} /></TableCell><TableCell>{r.store ?? "Not found"}</TableCell><TableCell>{r.team}</TableCell>
                    <TableCell className="whitespace-normal text-muted-foreground">{r.check_reason}</TableCell></TableRow>
                ))}</TableBody>
              </Table>
            </div>
          </Section>
        </>
      )}
    </div>
  )
}

type Validation = {
  ok: boolean; hash: string | null; errors: string[]; warnings: string[]
  summary: Record<string, string | number | null>; files: Record<string, unknown>[]; preview: Record<string, unknown>[]
}
type Checked = { dir: string; name: string; validation: Validation }
type DatasetsAnswer = {
  active: { dataset_key: string; dataset_name: string; source_dir: string; build_seconds: number | null; dataset_hash: string }
  processed: { key: string; name: string; rows: number | null; created_at: string | null }[]
  original_dir: string; required: string[]; can_reset: boolean; can_rebuild: boolean
}
type Job = { fraction: number; message: string; done: boolean; error: string | null }

function SimpleTable({ rows }: { rows: Record<string, unknown>[] }) {
  if (!rows.length) return null
  const cols = Object.keys(rows[0])
  return (
    <div className="max-h-72 overflow-auto rounded-lg border">
      <Table>
        <TableHeader><TableRow>{cols.map((c) => <TableHead key={c}>{c}</TableHead>)}</TableRow></TableHeader>
        <TableBody>{rows.map((r, i) => <TableRow key={i}>{cols.map((c) => <TableCell key={c} className="max-w-72 truncate">{String(r[c] ?? "")}</TableCell>)}</TableRow>)}</TableBody>
      </Table>
    </div>
  )
}

export function JobProgress({ id, onDone }: { id: string; onDone: (ok: boolean) => void }) {
  const q = useQuery({
    queryKey: ["job", id],
    queryFn: () => get<Job>(`/jobs/${id}`),
    refetchInterval: (s) => (s.state.data?.done ? false : 600),
  })
  const [reported, setReported] = useState(false)
  const job = q.data
  if (job?.done && !reported) {
    setReported(true)
    queueMicrotask(() => onDone(!job.error))
  }
  if (!job) return <Progress value={0} />
  return (
    <div className="space-y-2">
      <Progress value={Math.round(job.fraction * 100)} />
      <p className={cn("text-sm", job.error ? "text-urgent" : "text-muted-foreground")}>{job.error ?? job.message}</p>
    </div>
  )
}

export function DatasetManager({ firstRun = false }: { firstRun?: boolean }) {
  const client = useQueryClient()
  const ds = useQuery({ queryKey: ["datasets"], queryFn: () => get<DatasetsAnswer>("/datasets") })
  const [source, setSource] = useState<"original" | "folder" | "zip">("folder")
  const [path, setPath] = useState("")
  const [name, setName] = useState("")
  const [checked, setChecked] = useState<Checked | null>(null)
  const [job, setJob] = useState<string | null>(null)
  const check = useMutation({ mutationFn: () => send<Checked>("/datasets/check", { path }), onSuccess: setChecked })
  const zip = useMutation({ mutationFn: (f: File) => upload<Checked>("/datasets/upload", f), onSuccess: setChecked })
  const process = useMutation({
    mutationFn: () => send<{ job: string }>("/datasets/process", { dir: checked?.dir, name: name || checked?.name || "", original: source === "original" }),
    onSuccess: (r) => setJob(r.job),
  })
  const refresh = () => {
    client.removeQueries({ type: "inactive" })
    return client.invalidateQueries()
  }
  const open = useMutation({ mutationFn: (key: string) => send("/datasets/open", { key }), onSuccess: refresh })
  const reset = useMutation({ mutationFn: () => send("/datasets/reset"), onSuccess: refresh })
  const v = checked?.validation
  const canProcess = source === "original" || !!v?.ok

  return (
    <div className="space-y-5">
      <p className="text-sm text-muted-foreground">Switching data uses the saved model and keeps your original data and submission files as they are.</p>
      {!firstRun && ds.data && (
        <Card><CardContent className="flex flex-wrap items-center justify-between gap-3">
          <div><p className="text-xs font-medium text-muted-foreground">Open now</p><p className="font-semibold">{ds.data.active.dataset_name}</p>
            <p className="text-xs break-all text-muted-foreground">{ds.data.active.source_dir}{ds.data.active.build_seconds ? ` · made in ${ds.data.active.build_seconds.toFixed(1)} s` : ""}</p></div>
          {ds.data.can_reset && ds.data.active.dataset_key !== "original" && <Button variant="outline" onClick={() => reset.mutate()}><Undo2 />Back to the original data</Button>}
        </CardContent></Card>
      )}
      {!!ds.data?.processed.length && (
        <Section title="Data you processed before">
          <ul className="divide-y">
            {ds.data.processed.map((p) => (
              <li key={p.key} className="flex flex-wrap items-center justify-between gap-2 py-2.5">
                <span><span className="font-medium">{p.name}</span> <span className="text-sm text-muted-foreground">· {p.rows?.toLocaleString() ?? "?"} messages · {p.created_at?.slice(0, 10)}</span></span>
                <Button size="sm" variant="outline" onClick={() => open.mutate(p.key)} disabled={open.isPending}>Open</Button>
              </li>
            ))}
          </ul>
        </Section>
      )}
      <Section title="Load new data" description={`A folder or ZIP with the ${ds.data?.required.length ?? 5} required files: ${ds.data?.required.join(", ") ?? ""}.`}>
        <div className="space-y-4">
          <ToggleGroup value={[source]} onValueChange={(x) => { if (x[0]) { setSource(x[0] as typeof source); setChecked(null) } }} variant="outline" spacing={0}>
            <ToggleGroupItem value="folder" className="px-3"><FolderOpen />A folder on this computer</ToggleGroupItem>
            <ToggleGroupItem value="zip" className="px-3"><Upload />A ZIP file</ToggleGroupItem>
            {ds.data?.can_rebuild && <ToggleGroupItem value="original" className="px-3"><Database />Rebuild from data/</ToggleGroupItem>}
          </ToggleGroup>
          {source === "folder" && (
            <form className="flex flex-wrap items-end gap-2" onSubmit={(e) => { e.preventDefault(); check.mutate() }}>
              <div className="min-w-0 basis-64 grow"><Field label="Folder path"><Input value={path} onChange={(e) => { setPath(e.target.value); setChecked(null) }} placeholder="/path/to/dataset_folder" /></Field></div>
              <Button type="submit" variant="outline" disabled={!path.trim() || check.isPending}>{check.isPending && <Loader2 className="animate-spin" />}Check the files</Button>
            </form>
          )}
          {source === "zip" && <DropZone accept=".zip" label="Choose a dataset ZIP" onFile={(f) => zip.mutate(f)} busy={zip.isPending} />}
          {source === "original" && <p className="text-sm text-muted-foreground">Process the original files again from <code className="text-xs">{ds.data?.original_dir}</code>.</p>}
          {(check.isError || zip.isError) && <ErrorNote error={check.error ?? zip.error} />}
          {v && (
            <div className="space-y-3">
              {v.ok ? <p className="flex items-center gap-2 text-sm font-medium text-calm"><CheckCircle2 className="size-4" />The files look right and are ready to process.</p>
                : v.errors.map((e) => <p key={e} className="flex items-start gap-2 text-sm text-urgent"><XCircle className="mt-0.5 size-4 shrink-0" />{e}</p>)}
              {v.warnings.map((w) => <p key={w} className="flex items-start gap-2 text-sm text-soon"><TriangleAlert className="mt-0.5 size-4 shrink-0" />{w}</p>)}
              {Object.keys(v.summary).length > 0 && (
                <div className="grid gap-3 sm:grid-cols-5">
                  {[["Messages", v.summary.rows], ["Stores", v.summary.stores], ["Weeks", v.summary.weeks], ["Labelled rows", v.summary.label_rows], ["Dates", `${v.summary.date_min ?? "?"} to ${v.summary.date_max ?? "?"}`]].map(([k, val]) => (
                    <div key={String(k)} className="rounded-lg bg-muted/60 px-3 py-2"><p className="text-xs text-muted-foreground">{k}</p><p className="num font-semibold">{typeof val === "number" ? val.toLocaleString() : String(val ?? "–")}</p></div>
                  ))}
                </div>
              )}
              <SimpleTable rows={v.files} />
              {v.preview.length > 0 && <><p className="text-sm font-medium">The first five messages</p><SimpleTable rows={v.preview} /></>}
            </div>
          )}
          {(source === "original" || v) && (
            <div className="flex flex-wrap items-end gap-2 border-t pt-4">
              <div className="min-w-60 flex-1"><Field label="Name for this data (optional)"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder={checked?.name ?? "Original competition dataset"} /></Field></div>
              <Button size="lg" disabled={!canProcess || !!job} onClick={() => process.mutate()}>Process and open it</Button>
            </div>
          )}
          {process.isError && <ErrorNote error={process.error} />}
          {job && <JobProgress id={job} onDone={(ok) => { if (ok) refresh(); setTimeout(() => setJob(null), ok ? 1200 : 6000) }} />}
        </div>
      </Section>
    </div>
  )
}

export default function TryPage() {
  const [view, setView] = useView(VIEWS)
  return (
    <>
      <PageHeader title="Try it" description="Type a complaint and see how the system reads it, check a whole file, or load different data." />
      <ViewTabs views={VIEWS} value={view} onChange={setView} />
      {view === "one" && <ComplaintTester />}
      {view === "file" && <FileChecker />}
      {view === "data" && <DatasetManager />}
    </>
  )
}
