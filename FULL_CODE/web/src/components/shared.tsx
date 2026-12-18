import type { ReactNode } from "react"
import { AlertCircle, ArrowDownRight, ArrowUpRight, ChevronRight, Minus } from "lucide-react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Skeleton } from "@/components/ui/skeleton"
import { useSpring } from "@/lib/motion"
import type { Severity } from "@/lib/api"
import { cn } from "@/lib/utils"

const URGENCY: Record<Severity, { label: string; cls: string; dot: string }> = {
  critical: { label: "Fix today", cls: "bg-urgent-soft text-urgent ring-urgent/25", dot: "bg-urgent" },
  high: { label: "Fix within a day", cls: "bg-soon-soft text-soon ring-soon/25", dot: "bg-soon" },
  medium: { label: "Fix this week", cls: "bg-week-soft text-week ring-week/20", dot: "bg-week" },
  low: { label: "Minor", cls: "bg-muted text-muted-foreground ring-border", dot: "bg-muted-foreground/50" },
}

export function UrgencyBadge({ severity, className }: { severity: Severity; className?: string }) {
  const u = URGENCY[severity] ?? URGENCY.low
  return (
    <span className={cn("inline-flex h-6 shrink-0 items-center gap-1.5 rounded-full px-2.5 text-xs font-semibold ring-1 ring-inset", u.cls, className)}>
      <span className={cn("size-1.5 rounded-full", u.dot)} aria-hidden />
      {u.label}
    </span>
  )
}

export function Tag({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "check" | "done" }) {
  const cls = {
    neutral: "bg-muted text-muted-foreground",
    check: "bg-soon-soft text-soon",
    done: "bg-calm-soft text-calm",
  }[tone]
  return <span className={cn("inline-flex h-6 items-center gap-1 whitespace-nowrap rounded-full px-2.5 text-xs font-medium", cls)}>{children}</span>
}

/** A number that counts up when it first appears and springs to its new value when it changes. */
export function CountUp({ value, className, format = (n) => Math.round(n).toLocaleString() }: { value: number; className?: string; format?: (n: number) => string }) {
  const shown = useSpring(value, "count")
  return (
    <span className={cn("num", className)}>
      <span className="sr-only">{format(value)}</span>
      <span aria-hidden>{format(shown)}</span>
    </span>
  )
}

export function Change({ text, direction }: { text: string; direction: "up" | "down" | "flat" }) {
  const Icon = direction === "up" ? ArrowUpRight : direction === "down" ? ArrowDownRight : Minus
  return (
    <span className={cn("inline-flex items-center gap-1 text-xs font-medium",
      direction === "up" ? "text-urgent" : direction === "down" ? "text-calm" : "text-muted-foreground")}>
      <Icon className="size-3.5" aria-hidden />
      {text}
    </span>
  )
}

export function PageHeader({ title, description, children }: { title: string; description?: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4">
      <div className="max-w-2xl space-y-1.5">
        <h1 className="text-2xl font-bold sm:text-[1.75rem]">{title}</h1>
        {description && <p className="text-[0.95rem] leading-relaxed text-muted-foreground">{description}</p>}
      </div>
      {children}
    </div>
  )
}

export function Section({ title, description, action, children, className, contentClassName }: {
  title?: ReactNode
  description?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
  contentClassName?: string
}) {
  return (
    <Card className={cn("gap-4", className)}>
      {(title || action) && (
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0 flex-1 space-y-1">
            {title && <CardTitle className="text-base font-semibold">{title}</CardTitle>}
            {description && <CardDescription className="leading-relaxed">{description}</CardDescription>}
          </div>
          {action}
        </CardHeader>
      )}
      <CardContent className={contentClassName}>{children}</CardContent>
    </Card>
  )
}

export function Empty({ title, children, icon }: { title: string; children?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-2 rounded-xl border border-dashed px-6 py-10 text-center">
      {icon && <div className="text-muted-foreground">{icon}</div>}
      <p className="font-semibold">{title}</p>
      {children && <p className="max-w-md text-sm text-muted-foreground">{children}</p>}
    </div>
  )
}

export function ErrorNote({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : "Something went wrong."
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl border border-urgent/30 bg-urgent-soft px-4 py-3 text-sm text-urgent">
      <AlertCircle className="mt-0.5 size-4 shrink-0" />
      <p>{message}</p>
    </div>
  )
}

export function Loading({ rows = 3, className }: { rows?: number; className?: string }) {
  return (
    <div className={cn("space-y-3", className)} aria-busy="true" aria-label="Loading">
      {Array.from({ length: rows }, (_, i) => <Skeleton key={i} className="h-16 w-full rounded-xl" />)}
    </div>
  )
}

export function Stat({ label, value, note, tone, format }: {
  label: string
  value: number
  note?: ReactNode
  tone?: "urgent" | "soon" | "calm"
  format?: (n: number) => string
}) {
  return (
    <Card className={cn("gap-1 py-4", tone === "urgent" && value > 0 && "border-urgent/30 bg-urgent-soft/50")}>
      <CardContent className="space-y-1 px-4">
        <p className="text-sm font-medium text-muted-foreground">{label}</p>
        <CountUp value={value} format={format}
          className={cn("block text-3xl font-bold tracking-tight", tone === "urgent" && value > 0 && "text-urgent", tone === "soon" && value > 0 && "text-soon")} />
        {note && <p className="text-xs leading-snug text-muted-foreground">{note}</p>}
      </CardContent>
    </Card>
  )
}

/** The circled rank used by every ranked list. */
export function Rank({ n, className }: { n: number; className?: string }) {
  return <span className={cn("num grid size-8 shrink-0 place-items-center rounded-full bg-muted text-sm font-bold text-muted-foreground", className)}>{n}</span>
}

/** A quiet "show more" toggle for technical detail, with the same animation as every other panel. */
export function Details({ summary, children, className, boxed }: { summary: ReactNode; children: ReactNode; className?: string; boxed?: boolean }) {
  return (
    <Collapsible className={cn("group/d text-sm", boxed && "rounded-lg border px-3 py-2", className)}>
      <CollapsibleTrigger className="flex items-center gap-1 rounded-sm font-medium text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
        <ChevronRight className="size-3.5 transition-transform duration-200 group-data-[open]/d:rotate-90" aria-hidden />
        {summary}
      </CollapsibleTrigger>
      <CollapsibleContent className="panel-height">
        <div className="pt-2">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  )
}
