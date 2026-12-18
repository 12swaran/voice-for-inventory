// Reports → Send on WhatsApp (SAFFRON Dispatch): pick a store and a team, read the exact message, send it to the
// manager's WhatsApp, then follow what they answer. The browser never chooses a phone number and never sees a token:
// the server sends only to the number set in FULL_CODE/.env.
import { useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { CheckCheck, CheckCircle2, Circle, Clock, Eye, HandHelping, Loader2, MessageCircle, Send, ShieldCheck, TriangleAlert } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { plural, when } from "@/lib/format"
import { Empty, ErrorNote, Loading, Section, Tag, UrgencyBadge } from "@/components/shared"
import { get, send, type Severity } from "@/lib/api"
import { useScope } from "@/lib/scope"
import { cn } from "@/lib/utils"

type Status = {
  enabled: boolean; configured: boolean; missing: string[]; demo_mode: boolean; recipient: string
  ai_enabled: boolean; scheduler_enabled: boolean
  window: { open: boolean; last_inbound_at: string | null; closes_at: string | null }
  opted_out: boolean; last_message_at: string | null; last_webhook_at: string | null
  voice: { ready: boolean }
}
type Options = { stores: { id: string; name: string; region: string | null; messages: number }[]; departments: string[]; week_label: string }
type Item = { no: number; problem: string; severity: Severity; urgency: string; complaints: number; stores: number; step: string }
type Preview = { body: string; buttons: string[]; briefing: { items: Item[]; stats: { feedback: number } } }
type Tracked = {
  id: string; created_at: string; week: string; store_name: string; department: string; status: string
  acknowledged_at: string | null; closed: number; stale: boolean
  items: { item_no: number; problem: string; status: string; note: string | null; updated_at: string | null }[]
  messages: { kind: string; status: string; error: string | null; updated_at: string }[]
  help: { id: number; item_no: number | null; text: string; status: string; created_at: string }[]
}
type Activity = { at: string; kind: string; detail: string }

const ALL = "All stores"
const ALL_TEAMS = "All teams"
const ITEM_WORDS: Record<string, { label: string; tone: "neutral" | "check" | "done" }> = {
  pending: { label: "Not started", tone: "neutral" },
  in_progress: { label: "In progress", tone: "neutral" },
  reported_fixed: { label: "Says fixed, check it", tone: "check" },
  verified_resolved: { label: "Checked and resolved", tone: "done" },
}
const DELIVERY: Record<string, string> = {
  accepted: "Accepted by WhatsApp", sent: "Sent", delivered: "Delivered", read: "Read",
  failed: "Not delivered", uncertain: "Not known if it went",
}

function Check({ ok, children }: { ok: boolean; children: React.ReactNode }) {
  return (
    <li className="flex items-start gap-2 text-sm">
      {ok ? <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-calm" /> : <Circle className="mt-0.5 size-4 shrink-0 text-muted-foreground" />}
      <span className={ok ? "" : "text-muted-foreground"}>{children}</span>
    </li>
  )
}

function Setup({ s }: { s: Status }) {
  const qc = useQueryClient()
  const [confirm, setConfirm] = useState(false)
  const test = useMutation({
    mutationFn: () => send<{ wamid: string }>("/dispatch/test"),
    onSettled: () => qc.invalidateQueries({ queryKey: ["dispatch-briefings"] }),
  })
  const ready = s.enabled && s.configured
  return (
    <Section title="Connection"
      description={!s.demo_mode ? `Messages go only to the ${s.recipient} set on this computer.`
        : s.recipient === "not set" ? "Demo mode: every message will go to one phone number you set on this computer, and to nobody else."
        : `Demo mode: every message goes only to ${s.recipient}, the number set on this computer.`}
      action={s.demo_mode ? <Tag tone="done"><ShieldCheck className="size-3" /> Demo mode</Tag> : <Tag tone="check">Live numbers</Tag>}>
      <ul className="grid gap-2 sm:grid-cols-2">
        <Check ok={s.configured}>{s.configured ? "Meta details are saved on this computer" : "Meta details are missing"}</Check>
        <Check ok={s.enabled}>{s.enabled ? "Sending is turned on" : "Sending is turned off"}</Check>
        <Check ok={s.window.open}>
          {s.window.open && s.window.closes_at ? `The manager wrote in, so messages can be sent until ${when(s.window.closes_at)}`
            : "Waiting for the manager to send “Hi SAFFRON” (WhatsApp only allows replies within 24 hours of their last message)"}
        </Check>
        <Check ok={!!s.last_webhook_at}>{s.last_webhook_at ? `Replies are arriving (last ${when(s.last_webhook_at)})` : "No replies received yet"}</Check>
        <Check ok={s.voice.ready}>{s.voice.ready ? "Voice notes can be read" : "Voice notes are not set up (typed replies still work)"}</Check>
        <Check ok={s.ai_enabled}>{s.ai_enabled ? "Free-form replies are read with AI, then confirmed by the manager" : "Free-form AI reading is off (commands and buttons work)"}</Check>
      </ul>
      {s.opted_out && <p className="mt-3 text-sm text-soon">The manager sent STOP. Nothing will be sent until they send START.</p>}
      {!s.configured && (
        <div className="mt-4 space-y-1 text-sm">
          <p className="text-muted-foreground">Add {s.missing.length === 1 ? "this line" : "these lines"} to <code>FULL_CODE/.env</code> (never paste them anywhere else), then reload:</p>
          <pre className="rounded-md bg-muted px-3 py-2 text-xs">{[...s.missing, ...(s.enabled ? [] : ["WHATSAPP_ENABLED"])].map((m) => `${m}=${m === "WHATSAPP_ENABLED" ? "true" : "..."}`).join("\n")}</pre>
          <p className="text-muted-foreground">Step-by-step help is in <code>FULL_CODE/docs/WHATSAPP_SETUP.md</code>.</p>
        </div>
      )}
      {ready && (
        <div className="mt-4 flex flex-wrap items-center gap-3 border-t pt-4">
          <Button variant="outline" onClick={() => setConfirm(true)} disabled={test.isPending}>
            {test.isPending ? <Loader2 className="animate-spin" /> : <MessageCircle />} Send a test message
          </Button>
          {test.isSuccess && <span className="text-sm text-calm">WhatsApp accepted it. Check the phone.</span>}
          {test.isError && <span className="text-sm text-urgent">{(test.error as Error).message}</span>}
        </div>
      )}
      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Send a test message to {s.recipient}?</DialogTitle>
            <DialogDescription>It is Meta's ready-made “Hello World” message. It works even before the manager has written in.</DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setConfirm(false)}>Cancel</Button>
            <Button onClick={() => { setConfirm(false); test.mutate() }}><Send /> Send test</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Section>
  )
}

/** WhatsApp formatting: *bold* becomes bold, nothing else is interpreted. */
function Rich({ text }: { text: string }) {
  return <>{text.split(/(\*[^*\n]+\*)/g).map((part, i) => part.startsWith("*") && part.endsWith("*") && part.length > 2
    ? <strong key={i}>{part.slice(1, -1)}</strong> : <span key={i}>{part}</span>)}</>
}

function Bubble({ p }: { p: Preview }) {
  return (
    <div className="mx-auto w-full max-w-sm rounded-2xl bg-[#e7ddd3] p-3 dark:bg-[#0b141a]">
      <div className="overflow-hidden rounded-xl bg-white text-[13px] leading-snug text-[#111] shadow-sm dark:bg-[#202c33] dark:text-[#e9edef]">
        <div className="px-3 pt-2.5 font-semibold">SAFFRON | Weekly briefing</div>
        <div className="whitespace-pre-wrap px-3 py-2"><Rich text={p.body} /></div>
        <div className="px-3 pb-2 text-[11px] text-[#667781] dark:text-[#8696a0]">Steps are suggestions, not rules</div>
        {p.buttons.map((b) => (
          <div key={b} className="border-t border-black/10 py-2 text-center font-medium text-[#027eb5] dark:border-white/10 dark:text-[#53bdeb]">{b}</div>
        ))}
      </div>
    </div>
  )
}

function Compose({ s }: { s: Status }) {
  const qc = useQueryClient()
  const { week, region } = useScope()
  const [store, setStore] = useState<string>(ALL)
  const [team, setTeam] = useState<string>(ALL_TEAMS)
  const [confirm, setConfirm] = useState(false)
  const opts = useQuery({ queryKey: ["dispatch-options", week, region], queryFn: () => get<Options>("/dispatch/options", { week, region }), enabled: !!week })
  const selection = { week, region, store_id: store === ALL ? null : store, department: team }
  const preview = useQuery({
    queryKey: ["dispatch-preview", selection],
    queryFn: () => send<Preview>("/dispatch/preview", selection),
    enabled: !!week && !!opts.data,
  })
  const go = useMutation({
    mutationFn: () => send<{ briefing_id: string }>("/dispatch/send", selection),
    onSettled: () => { qc.invalidateQueries({ queryKey: ["dispatch-briefings"] }); qc.invalidateQueries({ queryKey: ["dispatch-status"] }) },
  })
  if (opts.isError) return <ErrorNote error={opts.error} />
  if (!opts.data) return <Loading rows={3} />
  const o = opts.data
  const storeItems = [{ value: ALL, label: "All stores" }, ...o.stores.map((x) => ({ value: x.id, label: `${x.name}${x.messages ? ` (${x.messages})` : ""}` }))]
  const teamItems = [ALL_TEAMS, ...o.departments].map((t) => ({ value: t, label: t }))
  const canSend = s.enabled && s.configured && s.window.open && !s.opted_out
  const blocked = !s.configured ? "Finish the connection first." : !s.enabled ? "Sending is turned off." : s.opted_out ? "The manager sent STOP."
    : !s.window.open ? "Ask the manager to send “Hi SAFFRON” first." : ""
  const storeName = storeItems.find((x) => x.value === store)?.label.replace(/ \(\d+\)$/, "")
  return (
    <Section title={`Send this week's briefing, ${o.week_label}`}
      description="The numbers are the same ones this website shows for that store and team. The manager can answer with the buttons or by typing.">
      <div className="grid gap-6 lg:grid-cols-[1fr_minmax(0,24rem)]">
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="space-y-1.5 text-sm font-medium">Store
              <Select value={store} onValueChange={(v) => v && setStore(v)} items={storeItems}>
                <SelectTrigger className="h-10 w-full" aria-label="Store"><SelectValue /></SelectTrigger>
                <SelectContent>{storeItems.map((x) => <SelectItem key={x.value} value={x.value}>{x.label}</SelectItem>)}</SelectContent>
              </Select>
            </label>
            <label className="space-y-1.5 text-sm font-medium">Team
              <Select value={team} onValueChange={(v) => v && setTeam(v)} items={teamItems}>
                <SelectTrigger className="h-10 w-full" aria-label="Team"><SelectValue /></SelectTrigger>
                <SelectContent>{teamItems.map((x) => <SelectItem key={x.value} value={x.value}>{x.label}</SelectItem>)}</SelectContent>
              </Select>
            </label>
          </div>
          {preview.isError && <ErrorNote error={preview.error} />}
          {preview.data && (preview.data.briefing.items.length ? (
            <ol className="space-y-2">
              {preview.data.briefing.items.map((it) => (
                <li key={it.no} className="rounded-lg border px-3 py-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="num text-sm text-muted-foreground">{it.no}.</span>
                    <span className="font-semibold">{it.problem}</span>
                    <UrgencyBadge severity={it.severity} />
                  </div>
                  <p className="mt-1 text-sm text-muted-foreground"><span className="num">{plural(it.complaints, "message")}</span> · Suggested: {it.step}</p>
                </li>
              ))}
            </ol>
          ) : <Empty title="Nothing to send for this choice">No message this week needs this team at this store. The manager would get a short “all clear”.</Empty>)}
          <div className="flex flex-wrap items-center gap-3 border-t pt-4">
            <Button onClick={() => setConfirm(true)} disabled={!canSend || go.isPending || !preview.data}>
              {go.isPending ? <Loader2 className="animate-spin" /> : <Send />} {go.isPending ? "Sending..." : "Send on WhatsApp"}
            </Button>
            {blocked && <span className="text-sm text-muted-foreground">{blocked}</span>}
            {go.isSuccess && <span className="flex items-center gap-1.5 text-sm text-calm"><CheckCircle2 className="size-4" /> WhatsApp accepted it. Delivery shows below.</span>}
            {go.isError && <span className="text-sm text-urgent">{(go.error as Error).message}</span>}
          </div>
        </div>
        <div className="space-y-2">
          <p className="flex items-center gap-1.5 text-sm font-medium text-muted-foreground"><Eye className="size-4" /> What the manager will see</p>
          {preview.data ? <Bubble p={preview.data} /> : <Loading rows={3} />}
        </div>
      </div>
      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Send the briefing to {s.recipient}?</DialogTitle>
            <DialogDescription>{storeName} · {team}. It goes straight to WhatsApp and cannot be taken back. An older briefing for the same store and team stops taking answers.</DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setConfirm(false)}>Cancel</Button>
            <Button onClick={() => { setConfirm(false); go.mutate() }}><Send /> Send</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Section>
  )
}

function delivery(t: Tracked) {
  const main = [...t.messages].reverse().find((m) => m.kind === "briefing") ?? t.messages[t.messages.length - 1]
  return main ? { label: DELIVERY[main.status] ?? main.status, status: main.status, error: main.error } : null
}

function Tracker() {
  const qc = useQueryClient()
  const q = useQuery({
    queryKey: ["dispatch-briefings"],
    queryFn: () => get<{ briefings: Tracked[]; activity: Activity[] }>("/dispatch/briefings"),
    refetchInterval: 5000,                 // replies arrive through the webhook; show them without a reload
  })
  const verify = useMutation({
    mutationFn: ({ id, no }: { id: string; no: number }) => send(`/dispatch/briefings/${id}/items/${no}/verify`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["dispatch-briefings"] }),
  })
  const done = useMutation({
    mutationFn: (id: number) => send(`/dispatch/help/${id}/done`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["dispatch-briefings"] }),
  })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={3} />
  const { briefings, activity } = q.data
  return (
    <Section title="What the managers answered" description="Updates every few seconds. A fix the manager reports stays “check it” until someone here marks it checked.">
      {briefings.length === 0 ? <Empty title="No briefings sent yet" icon={<MessageCircle className="size-6" />}>Send one above and the manager's answers will show here.</Empty> : (
        <ul className="space-y-4">
          {briefings.map((b) => {
            const d = delivery(b)
            const open = b.help.filter((h) => h.status === "open")
            return (
              <li key={b.id} className={cn("rounded-xl border p-4", b.closed ? "opacity-70" : "")}>
                <div className="flex flex-wrap items-center gap-2">
                  <p className="font-semibold">{b.store_name} · {b.department}</p>
                  {d && <Tag tone={d.status === "read" || d.status === "delivered" ? "done" : d.status === "failed" || d.status === "uncertain" ? "check" : "neutral"}>
                    {d.status === "read" ? <CheckCheck className="size-3" /> : <Clock className="size-3" />} {d.label}</Tag>}
                  {b.acknowledged_at ? <Tag tone="done"><CheckCircle2 className="size-3" /> Acknowledged {when(b.acknowledged_at)}</Tag> : <Tag>Not acknowledged yet</Tag>}
                  {b.closed ? <Tag>Replaced by a newer briefing</Tag> : b.stale ? <Tag tone="check">Made from older data</Tag> : null}
                  <span className="ml-auto text-xs text-muted-foreground">Sent {when(b.created_at)}</span>
                </div>
                {d?.error && <p className="mt-1 text-sm text-urgent">{d.error}</p>}
                {b.items.length > 0 && (
                  <ul className="mt-3 divide-y">
                    {b.items.map((it) => {
                      const w = ITEM_WORDS[it.status] ?? ITEM_WORDS.pending
                      return (
                        <li key={it.item_no} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2 text-sm">
                          <span className="num text-muted-foreground">{it.item_no}.</span>
                          <span className="min-w-48 flex-1">{it.problem}{it.note && <span className="block text-muted-foreground">“{it.note}”</span>}</span>
                          <Tag tone={w.tone}>{w.label}</Tag>
                          {it.status === "reported_fixed" && (
                            <Button size="sm" variant="outline" disabled={verify.isPending} onClick={() => verify.mutate({ id: b.id, no: it.item_no })}>
                              <ShieldCheck /> Mark checked
                            </Button>
                          )}
                        </li>
                      )
                    })}
                  </ul>
                )}
                {open.length > 0 && (
                  <div className="mt-3 space-y-2">
                    {open.map((h) => (
                      <div key={h.id} className="flex flex-wrap items-start gap-3 rounded-lg bg-soon-soft px-3 py-2 text-sm">
                        <HandHelping className="mt-0.5 size-4 shrink-0 text-soon" />
                        <p className="min-w-48 flex-1"><span className="font-semibold">Needs help{h.item_no ? ` with problem ${h.item_no}` : ""}:</span> {h.text}</p>
                        <Button size="sm" variant="outline" onClick={() => done.mutate(h.id)}>Done</Button>
                      </div>
                    ))}
                  </div>
                )}
              </li>
            )
          })}
        </ul>
      )}
      {activity.length > 0 && (
        <Collapsible className="mt-4 border-t pt-3">
          <CollapsibleTrigger render={<Button variant="ghost" size="sm" />}>Show every step ({activity.length})</CollapsibleTrigger>
          <CollapsibleContent className="panel-height">
            <ul className="mt-2 space-y-1 text-sm">
              {activity.map((a, i) => (
                <li key={i} className="flex gap-3"><span className="num w-28 shrink-0 text-muted-foreground">{when(a.at)}</span><span>{a.detail || a.kind.replaceAll("_", " ")}</span></li>
              ))}
            </ul>
          </CollapsibleContent>
        </Collapsible>
      )}
    </Section>
  )
}

export function Dispatch() {
  const s = useQuery({ queryKey: ["dispatch-status"], queryFn: () => get<Status>("/dispatch/status"), refetchInterval: 15000 })
  if (s.isError) return <ErrorNote error={s.error} />
  if (!s.data) return <Loading rows={4} />
  return (
    <>
      {!s.data.demo_mode && (
        <div role="alert" className="flex items-start gap-3 rounded-xl border border-soon/30 bg-soon-soft px-4 py-3 text-sm">
          <TriangleAlert className="mt-0.5 size-4 shrink-0 text-soon" />
          <p>Demo mode is off. Messages go to the numbers listed in WHATSAPP_ALLOWED_NUMBERS.</p>
        </div>
      )}
      <Setup s={s.data} />
      <Compose s={s.data} />
      <Tracker />
    </>
  )
}
