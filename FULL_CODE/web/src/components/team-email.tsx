// Reports → Email the teams: each team gets its own problems for the week, with a team-only PDF attached.
// The Python server prepares every email; this file sends them with EmailJS, one at a time, after the user confirms.
import { useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import emailjs from "@emailjs/browser"
import { CheckCircle2, Eye, FileText, Loader2, Mail, Send, TriangleAlert } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { plural, when } from "@/lib/format"
import { ErrorNote, Loading, Section, Tag } from "@/components/shared"
import { get, href, send } from "@/lib/api"
import { useScoped } from "@/lib/scope"
import { cn } from "@/lib/utils"

type Config = { ready: boolean; missing: string[]; public_key: string; service_id: string; template_id: string }
type Contact = { team: string; name: string; emails: string[] }
type TeamEmail = {
  team: string; to_name: string; emails: string[]; has_contact: boolean
  counts: { messages: number; to_act: number; fix_today: number; within_day: number }
  problems: { problem: string; urgency: string; complaints: number }[]
  warnings: number; subject: string; summary: string; message_html: string
  file_name: string; pdf_bytes: number; fits: boolean; has_news: boolean
  last_sent: { at: string; to: string[] } | null
}
type Preview = { week: string; week_label: string; teams: TeamEmail[] }
type Status = { state: "sending" | "sent" | "failed"; error?: string }

const pause = (ms: number) => new Promise((r) => setTimeout(r, ms))

function asDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error("The report could not be read."))
    reader.readAsDataURL(blob)
  })
}

function emailError(e: unknown): string {
  if (e && typeof e === "object" && "text" in e && (e as { text: unknown }).text) return `EmailJS said: ${String((e as { text: unknown }).text)}`
  if (e instanceof Error) return e.message
  return "The email could not be sent."
}

async function sendOne(t: TeamEmail, cfg: Config, week: string) {
  const res = await fetch(href("/email/team.pdf", { week, team: t.team }))
  if (!res.ok) throw new Error("The report for this team could not be made.")
  const report = await asDataUrl(await res.blob())
  await emailjs.send(cfg.service_id, cfg.template_id, {
    to_email: t.emails.join(", "), to_name: t.to_name, subject: t.subject, summary: t.summary,
    week_label: week, message_html: t.message_html, report, file_name: t.file_name,
  }, { publicKey: cfg.public_key })
}

function NotSetUp({ missing }: { missing: string[] }) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl border border-soon/30 bg-soon-soft px-4 py-3 text-sm">
      <TriangleAlert className="mt-0.5 size-4 shrink-0 text-soon" />
      <div className="space-y-1">
        <p className="font-semibold">Email is not set up on this computer yet.</p>
        <p className="text-muted-foreground">Add {missing.length === 1 ? "this line" : "these lines"} to <code>FULL_CODE/.env</code> with the values from your EmailJS account, then reload this page:</p>
        <pre className="rounded-md bg-muted px-3 py-2 text-xs">{missing.map((m) => `${m}=...`).join("\n")}</pre>
      </div>
    </div>
  )
}

function PreviewDialog({ t, week, onClose }: { t: TeamEmail | null; week: string; onClose: () => void }) {
  return (
    <Dialog open={!!t} onOpenChange={(open) => !open && onClose()}>
      {t && (
        <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-2xl">
          <DialogHeader>
            <DialogTitle>{t.subject}</DialogTitle>
            <DialogDescription>
              To {t.has_contact ? t.emails.join(", ") : "nobody yet: add an email address below"}
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-3 text-sm">
            <p className="text-muted-foreground">Hi {t.to_name},</p>
            {/* No scripts can run in it; same-origin only so it can grow to fit, and it never takes focus, so Escape still closes. */}
            <iframe title={`Email to ${t.team}`} sandbox="allow-same-origin" tabIndex={-1}
              srcDoc={`<body style="font-family:system-ui,sans-serif;font-size:14px;margin:0;padding:12px 16px;color:#111">${t.message_html}</body>`}
              onLoad={(e) => { const doc = e.currentTarget.contentDocument; if (doc) e.currentTarget.style.height = `${doc.documentElement.scrollHeight + 2}px` }}
              className="h-80 w-full rounded-lg border bg-white" />
            <a className="inline-flex items-center gap-2 font-medium text-primary underline-offset-4 hover:underline" target="_blank" rel="noreferrer"
              href={href("/email/team.pdf", { week, team: t.team })}>
              <FileText className="size-4" /> Attached: {t.file_name} ({Math.round(t.pdf_bytes / 1024)} KB)
            </a>
          </div>
        </DialogContent>
      )}
    </Dialog>
  )
}

function Contacts() {
  const q = useQuery({ queryKey: ["contacts"], queryFn: () => get<{ contacts: Contact[] }>("/contacts") })
  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data) return <Loading rows={2} />
  return <ContactsForm key={JSON.stringify(q.data.contacts)} contacts={q.data.contacts} />
}

function ContactsForm({ contacts }: { contacts: Contact[] }) {
  const qc = useQueryClient()
  const [rows, setRows] = useState(() => Object.fromEntries(contacts.map((c) => [c.team, { name: c.name, emails: c.emails.join(", ") }])))
  const [saved, setSaved] = useState(false)
  const save = useMutation({
    mutationFn: () => send<{ contacts: Contact[] }>("/contacts", {
      contacts: Object.entries(rows).map(([team, r]) => ({ team, name: r.name, emails: r.emails.split(/[,;\s]+/).filter(Boolean) })),
    }, "PUT"),
    onSuccess: () => { setSaved(true); qc.invalidateQueries({ queryKey: ["email-preview"] }) },
  })
  const edit = (team: string, key: "name" | "emails", value: string) => {
    setSaved(false)
    setRows((r) => ({ ...r, [team]: { ...r[team], [key]: value } }))
  }
  return (
    <Section title="Who gets each team's email"
      description="Saved on this computer only. Separate several addresses with commas. To try it first, put your own address on every team.">
      <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); save.mutate() }}>
        <div className="hidden grid-cols-[10rem_12rem_1fr] gap-3 px-1 text-xs font-medium text-muted-foreground sm:grid">
          <span>Team</span><span>Say hello to</span><span>Email addresses</span>
        </div>
        {contacts.map((c) => (
          <div key={c.team} className="grid gap-2 rounded-lg border p-3 sm:grid-cols-[10rem_12rem_1fr] sm:items-center sm:gap-3 sm:border-0 sm:p-1">
            <span className="font-semibold">{c.team}</span>
            <Input aria-label={`Name to greet for ${c.team}`} value={rows[c.team]?.name ?? ""} onChange={(e) => edit(c.team, "name", e.target.value)} />
            <Input aria-label={`Email addresses for ${c.team}`} type="text" inputMode="email" autoComplete="off" placeholder="name@company.com"
              value={rows[c.team]?.emails ?? ""} onChange={(e) => edit(c.team, "emails", e.target.value)} />
          </div>
        ))}
        {save.isError && <ErrorNote error={save.error} />}
        <div className="flex items-center gap-3">
          <Button type="submit" disabled={save.isPending}>{save.isPending ? "Saving..." : "Save addresses"}</Button>
          {saved && <span className="flex items-center gap-1.5 text-sm text-calm"><CheckCircle2 className="size-4" /> Saved</span>}
        </div>
      </form>
    </Section>
  )
}

export function EmailTeams() {
  const qc = useQueryClient()
  const cfg = useQuery({ queryKey: ["email-config"], queryFn: () => get<Config>("/email/config") })
  const q = useScoped<Preview>("email-preview", "/email/preview", { region: undefined })
  const [overrides, setPicked] = useState<Record<string, boolean>>({})       // keyed "week|team"; untouched rows use the default
  const [status, setStatus] = useState<Record<string, Status>>({})
  const [previewing, setPreviewing] = useState<TeamEmail | null>(null)
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)

  if (q.isError) return <ErrorNote error={q.error} />
  if (!q.data || !cfg.data) return <Loading rows={4} />
  const d = q.data
  const config = cfg.data
  const key = (t: TeamEmail) => `${d.week}|${t.team}`
  const canSend = (t: TeamEmail) => t.has_contact && t.fits
  // Ticked unless changed by hand: teams with something new and an address that were not sent this week yet.
  const isPicked = (t: TeamEmail) => overrides[key(t)] ?? (t.has_news && !t.last_sent)
  const chosen = d.teams.filter((t) => isPicked(t) && canSend(t))

  async function sendAll() {
    setConfirming(false)
    setBusy(true)
    for (const [i, t] of chosen.entries()) {
      if (i) await pause(1100)                 // EmailJS allows about one email a second
      setStatus((s) => ({ ...s, [key(t)]: { state: "sending" } }))
      try {
        await sendOne(t, config, d.week)
        setStatus((s) => ({ ...s, [key(t)]: { state: "sent" } }))
        setPicked((p) => ({ ...p, [key(t)]: false }))
        await send("/email/sent", { week: d.week, team: t.team, to: t.emails, ok: true }).catch(() => undefined)
      } catch (e) {
        const error = emailError(e)
        setStatus((s) => ({ ...s, [key(t)]: { state: "failed", error } }))
        await send("/email/sent", { week: d.week, team: t.team, to: t.emails, ok: false, error: error.slice(0, 500) }).catch(() => undefined)
      }
    }
    setBusy(false)
    qc.invalidateQueries({ queryKey: ["email-preview"] })
  }

  return (
    <>
      {!config.ready && <NotSetUp missing={config.missing} />}
      <Section title={`This week's emails, ${d.week_label}`}
        description="Each team gets the problems it handles in every region, whichever region is picked above, with its own one-page report attached. Read one before sending with Preview.">
        <ul className="divide-y">
          {d.teams.map((t) => {
            const st = status[key(t)]
            return (
              <li key={t.team} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-3">
                <Checkbox aria-label={`Send to ${t.team}`} checked={isPicked(t) && canSend(t)} disabled={!canSend(t) || busy}
                  onCheckedChange={(v) => setPicked((p) => ({ ...p, [key(t)]: !!v }))} />
                <div className="min-w-48 flex-1 space-y-0.5">
                  <p className="font-semibold">{t.team}</p>
                  <p className={cn("text-sm", t.has_contact ? "text-muted-foreground" : "text-soon")}>
                    {t.has_contact ? t.emails.join(", ") : "Add an email address below to send"}
                  </p>
                </div>
                <div className="min-w-44 text-sm max-sm:w-full max-sm:pl-8">
                  {t.has_news ? (
                    <>
                      <p className="num">{plural(t.counts.to_act, "message")} to look at</p>
                      <p className={cn("num text-xs", t.counts.fix_today ? "font-semibold text-urgent" : "text-muted-foreground")}>
                        {t.counts.fix_today ? `${t.counts.fix_today} to fix today` : `${t.counts.within_day} within a day`}
                      </p>
                    </>
                  ) : <p className="text-muted-foreground">Nothing for this team this week</p>}
                </div>
                <div className="flex min-w-40 flex-wrap items-center gap-2 sm:justify-end max-sm:w-full max-sm:pl-8">
                  {st?.state === "sending" && <Tag><Loader2 className="size-3 animate-spin" /> Sending</Tag>}
                  {st?.state === "sent" && <Tag tone="done"><CheckCircle2 className="size-3" /> Sent</Tag>}
                  {st?.state === "failed" && <Tag tone="check"><TriangleAlert className="size-3" /> Not sent</Tag>}
                  {!st && t.last_sent && <Tag tone="done"><Mail className="size-3" /> Sent {when(t.last_sent.at)}</Tag>}
                  {!t.fits && <Tag tone="check">Too large to send</Tag>}
                  <Button variant="outline" size="sm" onClick={() => setPreviewing(t)}><Eye /> Preview</Button>
                </div>
                {st?.state === "failed" && <p className="w-full pl-8 text-sm text-urgent">{st.error}</p>}
              </li>
            )
          })}
        </ul>
        <div className="mt-4 flex flex-wrap items-center justify-end gap-3 border-t pt-4">
          <p className="text-sm text-muted-foreground">
            {chosen.length ? `${plural(chosen.length, "team")} ticked.` : "Tick the teams to send to."}
          </p>
          <Button onClick={() => setConfirming(true)} disabled={!config.ready || busy || chosen.length === 0}>
            {busy ? <Loader2 className="animate-spin" /> : <Send />}
            {busy ? "Sending..." : chosen.length ? `Send ${plural(chosen.length, "email")}` : "Send emails"}
          </Button>
        </div>
      </Section>
      <Contacts />
      <PreviewDialog t={previewing} week={d.week} onClose={() => setPreviewing(null)} />
      <Dialog open={confirming} onOpenChange={setConfirming}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Send {plural(chosen.length, "email")} now?</DialogTitle>
            <DialogDescription>They go out from your EmailJS account straight away and cannot be taken back.</DialogDescription>
          </DialogHeader>
          <ul className="space-y-2 text-sm">
            {chosen.map((t) => (
              <li key={t.team} className="rounded-lg border px-3 py-2">
                <p className="font-semibold">{t.team}</p>
                <p className="text-muted-foreground">{t.emails.join(", ")}</p>
              </li>
            ))}
          </ul>
          <DialogFooter>
            <Button variant="outline" onClick={() => setConfirming(false)}>Cancel</Button>
            <Button onClick={sendAll}><Send /> Send {plural(chosen.length, "email")}</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
