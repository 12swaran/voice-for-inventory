import { useEffect, useRef, useState } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import Markdown from "react-markdown"
import { ArrowUp, CloudOff, Loader2, MessageCircle, RefreshCw, Sparkles, Volume2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Textarea } from "@/components/ui/textarea"
import { MessageStack } from "@/components/message-list"
import { plural } from "@/lib/format"
import { PageHeader } from "@/components/shared"
import { get, send, type Message } from "@/lib/api"
import { useScope } from "@/lib/scope"
import { cn } from "@/lib/utils"

type Info = { ready: boolean; privacy: string; examples: string[]; not_set_up: string | null }
type Reply = { text?: string; note?: string; saved?: boolean; evidence?: Message[]; evidence_total?: number; error?: string; error_text?: string }
type Turn = { role: "user"; text: string } | ({ role: "assistant" } & Reply)

function speechText(t: string) {
  return t.replace(/[*_`#>]+/g, "").replace(/^\s*[-•]\s+/gm, "")
}

function ReadAloud({ text }: { text: string }) {
  const [speaking, setSpeaking] = useState(false)
  if (typeof window === "undefined" || !window.speechSynthesis) return null
  const toggle = () => {
    const s = window.speechSynthesis
    if (s.speaking) { s.cancel(); setSpeaking(false); return }
    const u = new SpeechSynthesisUtterance(speechText(text))
    const voices = s.getVoices()
    const v = voices.find((x) => x.localService && x.lang === "en-IN") ?? voices.find((x) => x.localService && x.lang.startsWith("en"))
    if (v) u.voice = v
    u.onend = () => setSpeaking(false)
    s.speak(u)
    setSpeaking(true)
  }
  return <Button variant="ghost" size="sm" onClick={toggle} className="-ml-2 text-muted-foreground"><Volume2 />{speaking ? "Stop reading" : "Read aloud"}</Button>
}

function Answer({ turn }: { turn: Extract<Turn, { role: "assistant" }> }) {
  if (turn.error) {
    return (
      <div className="flex items-start gap-3 rounded-xl border border-soon/30 bg-soon-soft px-4 py-3 text-sm">
        <CloudOff className="mt-0.5 size-4 shrink-0 text-soon" /><p>{turn.error_text}</p>
      </div>
    )
  }
  const ev = turn.evidence ?? []
  return (
    <div className="space-y-3">
      <div className="prose-zenvo text-[0.97rem] leading-relaxed [&_li]:my-0.5 [&_ol]:list-decimal [&_ol]:pl-5 [&_p]:my-2 [&_strong]:font-semibold [&_ul]:list-disc [&_ul]:pl-5">
        <Markdown>{turn.text ?? ""}</Markdown>
      </div>
      <div className="flex flex-wrap items-center gap-x-3">
        <ReadAloud text={turn.text ?? ""} />
        {(turn.note || turn.saved) && <p className="text-xs text-muted-foreground">{turn.note || "Same question as before, so the saved answer is shown."}</p>}
      </div>
      {ev.length > 0 && (
        <div className="space-y-2">
          <p className="text-xs font-medium text-muted-foreground">The answer comes from {plural(turn.evidence_total ?? ev.length, "customer message")}. The most urgent:</p>
          <MessageStack items={ev.slice(0, 3)} openFirst={false} />
          {ev.length > 3 && (
            <Collapsible className="group/e">
              <CollapsibleTrigger render={<Button variant="ghost" size="sm" className="-ml-2" />}>See all {ev.length} messages</CollapsibleTrigger>
              <CollapsibleContent className="panel-height"><div className="pt-2"><MessageStack items={ev.slice(3)} openFirst={false} /></div></CollapsibleContent>
            </Collapsible>
          )}
        </div>
      )}
    </div>
  )
}

export default function AskPage() {
  const { week, region, regionLabel, weekLabel } = useScope()
  const info = useQuery({ queryKey: ["ask-info"], queryFn: () => get<Info>("/ask/info") })
  const [turns, setTurns] = useState<Turn[]>(() => {
    const saved: Turn[] = JSON.parse(sessionStorage.getItem("zenvo.chat") ?? "[]")
    return saved.at(-1)?.role === "user" ? saved.slice(0, -1) : saved
  })
  const [text, setText] = useState("")
  const bottom = useRef<HTMLDivElement>(null)

  useEffect(() => {
    sessionStorage.setItem("zenvo.chat", JSON.stringify(turns))
  }, [turns])

  const ask = useMutation({
    mutationFn: (question: string) => {
      const history: { role: string; content: string }[] = []
      for (let i = 0; i + 1 < turns.length; i += 2) {
        const a = turns[i + 1]
        if (a.role === "assistant" && !a.error) history.push({ role: "user", content: (turns[i] as { text: string }).text }, { role: "assistant", content: a.text ?? "" })
      }
      return send<Reply>("/ask", { question, history: history.slice(-12), week, region })
    },
    onSuccess: (reply) => setTurns((t) => [...t, { role: "assistant", ...reply }]),
    onError: (e) => setTurns((t) => [...t, { role: "assistant", error: "failed", error_text: e instanceof Error ? e.message : "Something went wrong." }]),
  })

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" }) }, [turns.length, ask.isPending])

  const submit = (q: string) => {
    const question = q.trim()
    if (!question || ask.isPending) return
    setTurns((t) => [...t, { role: "user", text: question }])
    setText("")
    ask.mutate(question)
  }

  return (
    <>
      <PageHeader title="Ask Zenvo" description={`Ask a question in your own words. Zenvo looks the answer up in the customer messages and shows you the messages it used, so you can check it. It answers for ${regionLabel}, ${weekLabel}, unless you name others.`}>
        {turns.length > 0 && <Button variant="outline" onClick={() => setTurns([])}><RefreshCw />Start a new chat</Button>}
      </PageHeader>

      {info.data?.not_set_up && (
        <div className="flex items-start gap-3 rounded-xl border border-soon/30 bg-soon-soft px-4 py-3 text-sm"><CloudOff className="mt-0.5 size-4 shrink-0 text-soon" /><p>{info.data.not_set_up}</p></div>
      )}

      <div className="space-y-6">
        {turns.length === 0 && (
          <div className="rounded-2xl border bg-card p-6">
            <p className="flex items-center gap-2 font-semibold"><Sparkles className="size-4 text-primary" />Try one of these</p>
            <div className="mt-4 grid gap-2 sm:grid-cols-2">
              {(info.data?.examples ?? []).map((ex) => (
                <button key={ex} onClick={() => submit(ex)}
                  className="flex items-center gap-3 rounded-xl border bg-background px-4 py-3 text-left text-sm transition hover:border-primary/40 hover:bg-accent active:scale-[0.99]">
                  <MessageCircle className="size-4 shrink-0 text-primary" />{ex}
                </button>
              ))}
            </div>
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i} className={cn("flex", t.role === "user" ? "justify-end" : "justify-start")}>
            {t.role === "user" ? (
              <p className="max-w-[80%] rounded-2xl rounded-br-md bg-primary px-4 py-2.5 text-primary-foreground">{t.text}</p>
            ) : (
              <div className="w-full max-w-3xl rounded-2xl rounded-bl-md border bg-card px-5 py-4"><Answer turn={t} /></div>
            )}
          </div>
        ))}
        {ask.isPending && (
          <div className="flex items-center gap-2 text-sm text-muted-foreground"><Loader2 className="size-4 animate-spin text-primary" />Looking through the messages…</div>
        )}
        <div ref={bottom} />
      </div>

      <form className="sticky bottom-0 z-10 -mx-2 bg-gradient-to-t from-background from-70% to-transparent px-2 pt-6 pb-4" onSubmit={(e) => { e.preventDefault(); submit(text) }}>
        <div className="flex items-end gap-2 rounded-2xl border bg-card p-2 shadow-lg shadow-foreground/5">
          <Textarea value={text} onChange={(e) => setText(e.target.value)} rows={1} maxLength={1000}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(text) } }}
            placeholder="Ask about a store, a problem or a warning" aria-label="Your question"
            className="max-h-40 min-h-10 resize-none border-0 bg-transparent shadow-none focus-visible:ring-0" />
          <Button type="submit" size="icon-lg" disabled={!text.trim() || ask.isPending} aria-label="Ask"><ArrowUp /></Button>
        </div>
        {info.data?.privacy && <p className="mt-2 px-2 text-xs text-muted-foreground">{info.data.privacy}</p>}
      </form>
    </>
  )
}
