import { useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { ChevronDown, ChevronLeft, ChevronRight, Download, MessageSquareText, PencilLine, Star } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Empty, ErrorNote, Loading, Tag, UrgencyBadge, plural, when } from "@/components/shared"
import { get, href, send, type Message, type Option } from "@/lib/api"
import { useScope } from "@/lib/scope"
import { cn } from "@/lib/utils"

function said(reasons: string[]) {
  if (reasons.length <= 1) return reasons[0] ?? ""
  return `${reasons.slice(0, -1).join(", ")} and ${reasons[reasons.length - 1]}`
}

export function MessageItem({ m, defaultOpen = false, onCorrect }: { m: Message; defaultOpen?: boolean; onCorrect?: (m: Message) => void }) {
  const t = m.technical
  return (
    <Collapsible defaultOpen={defaultOpen}
      className={cn("group/msg relative rounded-xl border bg-card transition-colors hover:border-foreground/15 data-[open]:border-foreground/15",
        "before:absolute before:inset-y-3 before:left-0 before:w-[3px] before:rounded-full",
        m.severity === "critical" && "before:bg-urgent", m.severity === "high" && "before:bg-soon")}>
      <CollapsibleTrigger className="flex w-full items-start gap-3 rounded-xl px-4 py-3.5 text-left outline-none focus-visible:ring-3 focus-visible:ring-ring/40">
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <UrgencyBadge severity={m.severity} />
            <span className="font-semibold">{m.problem}</span>
            {m.check_reasons.length > 0 && <Tag tone="check">Check this</Tag>}
            {m.corrected && <Tag tone="done">Corrected</Tag>}
          </div>
          <p className="line-clamp-2 text-[0.95rem] leading-relaxed text-foreground/85 group-data-[open]/msg:line-clamp-none">{m.text}</p>
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
            <span className="font-medium text-foreground/70">{m.store ?? "Store not named"}</span>
            <span className="num">{when(m.when)}</span>
            <span>{m.channel}</span>
            <span>{m.language}</span>
            {m.rating !== null && <span className="inline-flex items-center gap-0.5"><Star className="size-3" aria-hidden />Rated {m.rating} of 5</span>}
          </div>
        </div>
        <ChevronDown className="mt-1 size-4 shrink-0 text-muted-foreground transition-transform duration-200 group-data-[open]/msg:rotate-180" aria-hidden />
      </CollapsibleTrigger>
      <CollapsibleContent className="panel-height">
        <div className="space-y-3 border-t px-4 py-3.5">
          <dl className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-lg bg-muted/60 px-3 py-2">
              <dt className="text-xs font-medium text-muted-foreground">Who fixes it</dt>
              <dd className="font-semibold">{m.team}</dd>
            </div>
            <div className="rounded-lg bg-muted/60 px-3 py-2">
              <dt className="text-xs font-medium text-muted-foreground">What to do</dt>
              <dd className="font-medium">{m.step}</dd>
            </div>
          </dl>
          {m.check_reasons.length > 0 && (
            <p className="rounded-lg bg-soon-soft px-3 py-2 text-sm text-soon">A person should check this one, because {said(m.check_reasons)}.</p>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <details className="text-xs text-muted-foreground [&_summary]:cursor-pointer">
              <summary className="font-medium hover:text-foreground">Technical details</summary>
              <ul className="mt-2 list-disc space-y-1 pl-5">
                <li>Reference <code>{m.id}</code>, problem code <code>{m.problem_id}</code></li>
                <li>How sure the system is about the problem type: {t.margin?.toFixed(2) ?? "unknown"} (below {t.review_below.toFixed(2)} counts as unsure)</li>
                <li>Company minimum urgency for this problem: {t.company_minimum}</li>
                <li>Clear action to take: {m.actionable ? "yes" : "no"}. {t.escalation}</li>
                <li>Store <code>{t.raw_store}</code> in the data, matched {t.store_match}{t.evidence_ok ? "" : "; cannot support an official warning"}</li>
                {t.correction && <li>Corrected by {t.correction.reviewer ?? "a person"} to <code>{t.correction.problem_id}</code>, {t.correction.severity}. Reason: {t.correction.reason || "none given"}. The official result is unchanged.</li>}
              </ul>
            </details>
            {onCorrect && (
              <Button variant="outline" size="sm" onClick={() => onCorrect(m)}><PencilLine />Correct this message</Button>
            )}
          </div>
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}

export function MessageStack({ items, onCorrect, openFirst = true }: { items: Message[]; onCorrect?: (m: Message) => void; openFirst?: boolean }) {
  return (
    <div className="space-y-2.5">
      {items.map((m, i) => <MessageItem key={m.id} m={m} defaultOpen={openFirst && i === 0} onCorrect={onCorrect} />)}
    </div>
  )
}

export type MessagesAnswer = {
  total: number
  page: number
  pages: number
  counts: Record<string, unknown>
  items: Message[]
  options: {
    stores: Option[]; teams: string[]; problems: string[]; severities: Option[]; channels: Option[]; languages: Option[]
    reviews: Option[]; first_day: string; last_day: string
  }
}

export type MessageFilters = Record<string, string | string[] | undefined>

export function useMessages(filters: MessageFilters, page: number, pageSize = 10) {
  const { week, region } = useScope()
  return useQuery({
    queryKey: ["messages", week, region, filters, page, pageSize],
    queryFn: () => get<MessagesAnswer>("/messages", { week, region, ...filters, page, page_size: pageSize }),
    enabled: !!week,
    placeholderData: (prev) => prev,
  })
}

/** A paged inbox of messages, most urgent first. */
export function MessageList({ filters, empty, allowCorrection = false, pageSize = 10, summary }: {
  filters: MessageFilters
  empty: string
  allowCorrection?: boolean
  pageSize?: number
  summary?: (a: MessagesAnswer) => React.ReactNode
}) {
  const { week, region } = useScope()
  const [page, setPage] = useState(1)
  const key = JSON.stringify(filters)
  const [lastKey, setLastKey] = useState(key)
  if (key !== lastKey) {
    setLastKey(key)
    setPage(1)
  }
  const q = useMessages(filters, page, pageSize)
  const [correcting, setCorrecting] = useState<Message | null>(null)

  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={4} />
  const d = q.data
  if (!d.total) return <>{summary?.(d)}<Empty icon={<MessageSquareText className="size-6" />} title="No messages here">{empty}</Empty></>

  return (
    <div className={cn("space-y-3 transition-opacity", q.isFetching && "opacity-60")}>
      {summary?.(d)}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm"><span className="font-semibold">{plural(d.total, "message")}</span>
          <span className="text-muted-foreground">{d.total > 1 ? ", most urgent first. Click one to open it." : ". Click it to open it."}</span></p>
        <Button variant="outline" size="sm" render={<a href={href("/messages.csv", { week, region, ...filters })} download />}>
          <Download />Download
        </Button>
      </div>
      <MessageStack items={d.items} onCorrect={allowCorrection ? setCorrecting : undefined} openFirst={page === 1} />
      {d.pages > 1 && (
        <div className="flex items-center justify-between gap-2 pt-1">
          <p className="num text-xs text-muted-foreground">
            Showing {((d.page - 1) * pageSize + 1).toLocaleString()} to {Math.min(d.page * pageSize, d.total).toLocaleString()} of {d.total.toLocaleString()}
          </p>
          <div className="flex items-center gap-1">
            <Button variant="outline" size="sm" disabled={d.page <= 1} onClick={() => setPage(d.page - 1)}><ChevronLeft />Back</Button>
            <span className="num px-2 text-sm text-muted-foreground">Page {d.page} of {d.pages}</span>
            <Button variant="outline" size="sm" disabled={d.page >= d.pages} onClick={() => setPage(d.page + 1)}>Next<ChevronRight /></Button>
          </div>
        </div>
      )}
      {allowCorrection && <CorrectionDialog message={correcting} onClose={() => setCorrecting(null)} />}
    </div>
  )
}

type Taxonomy = { problems: Option[]; severities: Option[] }

export function CorrectionDialog({ message, onClose }: { message: Message | null; onClose: () => void }) {
  const tax = useQuery({ queryKey: ["taxonomy"], queryFn: () => get<Taxonomy>("/taxonomy"), enabled: !!message })
  const client = useQueryClient()
  const c = message?.technical.correction
  const [form, setForm] = useState<{ problem_id: string; severity: string; actionable: string; store_id: string; reason: string; reviewer: string } | null>(null)
  const [forId, setForId] = useState<string | null>(null)
  if (message && forId !== message.id) {
    setForId(message.id)
    setForm({
      problem_id: c?.problem_id ?? message.problem_id, severity: c?.severity ?? message.severity,
      actionable: String(c?.actionable ?? (message.actionable ? 1 : 0)), store_id: c?.store_id ?? message.store_id ?? "",
      reason: c?.reason ?? "", reviewer: c?.reviewer ?? localStorage.getItem("zenvo.reviewer") ?? "",
    })
  }
  const done = () => {
    client.invalidateQueries({ queryKey: ["messages"] })
    client.invalidateQueries({ queryKey: ["meta"] })
    onClose()
  }
  const save = useMutation({
    mutationFn: () => {
      localStorage.setItem("zenvo.reviewer", form!.reviewer)
      return send("/corrections", { feedback_id: message!.id, ...form, actionable: Number(form!.actionable), reviewer: form!.reviewer || "Reviewer" })
    },
    onSuccess: done,
  })
  const clear = useMutation({ mutationFn: () => send(`/corrections/${encodeURIComponent(message!.id)}?reviewer=${encodeURIComponent(form?.reviewer || "Reviewer")}`, undefined, "DELETE"), onSuccess: done })
  const set = (k: string) => (v: string | null) => setForm((f) => (f ? { ...f, [k]: v ?? "" } : f))

  return (
    <Dialog open={!!message} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Correct this message</DialogTitle>
          <DialogDescription>Your correction is kept separately on this computer. It never changes the official results or the model.</DialogDescription>
        </DialogHeader>
        {message && form && (
          <div className="space-y-4">
            <p className="line-clamp-3 rounded-lg bg-muted px-3 py-2 text-sm">“{message.text}”</p>
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="Problem type">
                <Select value={form.problem_id} onValueChange={set("problem_id")} items={tax.data?.problems ?? []}>
                  <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent>{tax.data?.problems.map((p) => <SelectItem key={p.value} value={p.value}>{p.label}</SelectItem>)}</SelectContent>
                </Select>
              </Field>
              <Field label="How urgent">
                <Select value={form.severity} onValueChange={set("severity")} items={tax.data?.severities ?? []}>
                  <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent>{tax.data?.severities.map((p) => <SelectItem key={p.value} value={p.value}>{p.label}</SelectItem>)}</SelectContent>
                </Select>
              </Field>
              <Field label="Clear action to take?">
                <Select value={form.actionable} onValueChange={set("actionable")} items={[{ value: "1", label: "Yes" }, { value: "0", label: "No" }]}>
                  <SelectTrigger className="w-full"><SelectValue /></SelectTrigger>
                  <SelectContent><SelectItem value="1">Yes</SelectItem><SelectItem value="0">No</SelectItem></SelectContent>
                </Select>
              </Field>
              <Field label="Store ID (optional)"><Input value={form.store_id} onChange={(e) => set("store_id")(e.target.value)} /></Field>
            </div>
            <Field label="Why is it wrong?">
              <Input value={form.reason} onChange={(e) => set("reason")(e.target.value)} placeholder="For example: a child fell, so it is urgent" />
            </Field>
            <Field label="Your name"><Input value={form.reviewer} onChange={(e) => set("reviewer")(e.target.value)} placeholder="Reviewer" /></Field>
            {(save.isError || clear.isError) && <ErrorNote error={save.error ?? clear.error} />}
          </div>
        )}
        <DialogFooter>
          {c && <Button variant="ghost" onClick={() => clear.mutate()} disabled={clear.isPending}>Remove my correction</Button>}
          <Button onClick={() => save.mutate()} disabled={save.isPending}>{save.isPending ? "Saving…" : "Save correction"}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

export function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <div className="space-y-1.5">
      <Label className="text-sm font-medium">{label}</Label>
      {children}
      {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
    </div>
  )
}
