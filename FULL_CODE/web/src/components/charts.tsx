import { Area, AreaChart, Bar, BarChart, CartesianGrid, ComposedChart, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { useIsMobile } from "@/hooks/use-mobile"
import { prefersReducedMotion } from "@/lib/motion"
import type { Severity } from "@/lib/api"
import { cn } from "@/lib/utils"

/** Axis numbers that never get cut off: 1,500 becomes 1.5k. */
function compact(n: number) {
  return Math.abs(n) >= 1000 ? `${+(n / 1000).toFixed(1)}k` : String(n)
}

/** Recharts animations, unless the device asks for less motion. */
const animate = () => !prefersReducedMotion()

/** The four urgency levels, always in this order, in colours checked for colour-blind readers (see index.css). */
const URGENCY_SERIES: { key: Severity; label: string; color: string }[] = [
  { key: "critical", label: "Fix today", color: "var(--sev-critical)" },
  { key: "high", label: "Fix within a day", color: "var(--sev-high)" },
  { key: "medium", label: "Fix this week", color: "var(--sev-medium)" },
  { key: "low", label: "Minor", color: "var(--sev-low)" },
]
const URGENCY_CONFIG = Object.fromEntries(URGENCY_SERIES.map((s) => [s.key, { label: s.label, color: s.color }])) satisfies ChartConfig

/** A legend in urgency order (Recharts would otherwise order it by drawing order). Counts are optional. */
export function UrgencyLegend({ counts, className }: { counts?: Partial<Record<Severity, number>>; className?: string }) {
  return (
    <ul className={cn("flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-muted-foreground", className)}>
      {URGENCY_SERIES.map((s) => (
        <li key={s.key} className="flex items-center gap-1.5">
          <span className="size-2.5 shrink-0 rounded-[3px]" style={{ background: s.color }} aria-hidden />
          <span>{s.label}</span>
          {counts && <span className="num font-semibold text-foreground">{(counts[s.key] ?? 0).toLocaleString()}</span>}
        </li>
      ))}
    </ul>
  )
}

/** Six small columns: how often one problem came up each week. A dash means no data that week. */
export function WeekBars({ points, className }: { points: { label: string; count: number | null }[]; className?: string }) {
  const peak = Math.max(1, ...points.map((p) => p.count ?? 0))
  return (
    <div className={cn("flex h-32 items-end gap-2", className)} role="img"
      aria-label={`Mentions by week: ${points.map((p) => `${p.label} ${p.count ?? "no data"}`).join(", ")}`}>
      {points.map((p, i) => {
        const last = i === points.length - 1
        return (
          <div key={p.label} className="flex h-full flex-1 flex-col items-center justify-end gap-1.5">
            <span className={cn("num text-xs font-semibold", last ? "text-foreground" : "text-muted-foreground")}>{p.count ?? "–"}</span>
            <div className="flex w-full flex-1 items-end">
              <div className={cn("grow-y w-full rounded-t-md rounded-b-sm", last ? "bg-primary" : "bg-primary/25")}
                style={{ height: `${Math.max(4, (100 * (p.count ?? 0)) / peak)}%`, ["--i" as string]: i }} />
            </div>
            <span className="text-[0.7rem] text-muted-foreground">{p.label}</span>
          </div>
        )
      })}
    </div>
  )
}

/** A ranked list of horizontal bars, such as complaints by region. */
export function RankBars({ rows }: { rows: { name: string; count: number }[] }) {
  const peak = Math.max(1, ...rows.map((r) => r.count))
  return (
    <ul className="space-y-3">
      {rows.map((r, i) => (
        <li key={r.name} className="space-y-1.5">
          <div className="flex items-baseline justify-between gap-3 text-sm">
            <span className="truncate">{r.name}</span>
            <span className="num font-semibold">{r.count.toLocaleString()}</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-muted">
            <div className="grow-x h-full rounded-full bg-primary" style={{ width: `${(100 * r.count) / peak}%`, ["--i" as string]: i }} />
          </div>
        </li>
      ))}
    </ul>
  )
}

/**
 * One whole split by urgency: a tall segmented bar with a 2px gap between parts, the share printed inside
 * where it fits, and a legend with every count, so nothing depends on colour or hover alone.
 */
export function UrgencyMix({ counts, className }: { counts: Partial<Record<Severity, number>>; className?: string }) {
  const total = URGENCY_SERIES.reduce((a, s) => a + (counts[s.key] ?? 0), 0)
  if (!total) return <p className="text-sm text-muted-foreground">No messages in this selection.</p>
  const parts = URGENCY_SERIES.map((s) => ({ ...s, n: counts[s.key] ?? 0 })).filter((p) => p.n > 0)
  return (
    <div className={cn("space-y-3", className)}>
      <div className="flex h-7 w-full gap-0.5" role="img"
        aria-label={`By urgency: ${parts.map((p) => `${p.label} ${p.n}`).join(", ")}, ${total} in all`}>
        {parts.map((p, i) => {
          const share = (100 * p.n) / total
          return (
            <Tooltip key={p.key}>
              <TooltipTrigger render={
                <div className="grow-x flex h-full min-w-1 items-center overflow-hidden rounded-[4px] px-2 outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  tabIndex={0} style={{ width: `${share}%`, background: p.color, ["--i" as string]: i }} />
              }>
                {share >= 9 && (
                  <span className={cn("num text-xs font-semibold", p.key === "low" || p.key === "high" ? "text-neutral-900" : "text-white")}>
                    {Math.round(share)}%
                  </span>
                )}
              </TooltipTrigger>
              <TooltipContent><span className="num">{p.label}: {p.n.toLocaleString()} ({Math.round(share)}%)</span></TooltipContent>
            </Tooltip>
          )
        })}
      </div>
      <UrgencyLegend counts={counts} />
    </div>
  )
}

/** One measure over the weeks, as a soft area with the chosen week marked. */
export function AreaTrend({ data, dataKey, label, selected, height = 200 }: {
  data: Record<string, unknown>[]
  dataKey: string
  label: string
  selected?: string
  height?: number
}) {
  const config = { [dataKey]: { label, color: "var(--chart-1)" } } satisfies ChartConfig
  const id = `fill-${dataKey}`
  return (
    <ChartContainer config={config} className="w-full" style={{ height }}>
      <AreaChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={`var(--color-${dataKey})`} stopOpacity={0.28} />
            <stop offset="100%" stopColor={`var(--color-${dataKey})`} stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="label" tickLine={false} axisLine={false} tickMargin={8} minTickGap={28} />
        <YAxis tickLine={false} axisLine={false} width={40} tickFormatter={compact} allowDecimals={false} />
        <ChartTooltip cursor={{ strokeDasharray: "3 3" }} content={<ChartTooltipContent indicator="line" />} />
        {selected && <ReferenceLine x={selected} stroke="var(--muted-foreground)" strokeDasharray="4 4" />}
        <Area dataKey={dataKey} type="monotone" stroke={`var(--color-${dataKey})`} strokeWidth={2} fill={`url(#${id})`}
          activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }} isAnimationActive={animate()} animationDuration={900} />
      </AreaChart>
    </ChartContainer>
  )
}

export function TrendChart({ data, series, selected, height = 260 }: {
  data: Record<string, unknown>[]
  series: { key: string; label: string; color: string }[]
  selected?: string
  height?: number
}) {
  const config = Object.fromEntries(series.map((s) => [s.key, { label: s.label, color: s.color }])) satisfies ChartConfig
  return (
    <ChartContainer config={config} className="w-full" style={{ height }}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="label" tickLine={false} axisLine={false} tickMargin={8} minTickGap={24} />
        <YAxis tickLine={false} axisLine={false} width={40} tickFormatter={compact} />
        <ChartTooltip cursor={{ strokeDasharray: "3 3" }} content={<ChartTooltipContent indicator="line" />} />
        {selected && <ReferenceLine x={selected} stroke="var(--muted-foreground)" strokeDasharray="4 4" />}
        {series.map((s) => (
          <Line key={s.key} dataKey={s.key} type="monotone" stroke={`var(--color-${s.key})`} strokeWidth={2} dot={false}
            activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--card)" }} isAnimationActive={animate()} animationDuration={900} />
        ))}
        <ChartLegend content={<ChartLegendContent />} />
      </LineChart>
    </ChartContainer>
  )
}

/** Horizontal bars split by urgency, one bar per region or team, with a 2px gap between segments. */
export function UrgencyBars({ data, category, height }: { data: Record<string, unknown>[]; category: string; height?: number }) {
  const mobile = useIsMobile()
  return (
    <div className="space-y-3">
      <ChartContainer config={URGENCY_CONFIG} className="w-full" style={{ height: height ?? Math.max(160, data.length * 38 + 32) }}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 12, left: 0, bottom: 0 }} barCategoryGap="22%">
          <CartesianGrid horizontal={false} />
          <XAxis type="number" tickLine={false} axisLine={false} tickFormatter={compact} allowDecimals={false} />
          <YAxis type="category" dataKey={category} tickLine={false} axisLine={false} width={mobile ? 92 : 150} tick={{ fontSize: mobile ? 11 : 12 }} />
          <ChartTooltip cursor={{ fill: "var(--muted)", opacity: 0.5 }} content={<ChartTooltipContent />} />
          {URGENCY_SERIES.map((s, i) => (
            <Bar key={s.key} dataKey={s.key} stackId="u" fill={`var(--color-${s.key})`} stroke="var(--card)" strokeWidth={2}
              radius={i === URGENCY_SERIES.length - 1 ? [0, 4, 4, 0] : 0} isAnimationActive={animate()} animationDuration={700} />
          ))}
        </BarChart>
      </ChartContainer>
      <UrgencyLegend className="justify-center" />
    </div>
  )
}

/** Weekly complaints at one store with the normal level drawn over them. */
export function WarningChart({ data, flatExpected }: { data: { label: string; complaints: number; expected: number | null; is_warning_week: boolean }[]; flatExpected: number | null }) {
  const config = {
    complaints: { label: "Complaints", color: "var(--chart-2)" },
    expected: { label: "Normal for this store", color: "var(--urgent)" },
  } satisfies ChartConfig
  const warnWeek = data.find((d) => d.is_warning_week)?.label
  return (
    <ChartContainer config={config} className="h-64 w-full">
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="label" tickLine={false} axisLine={false} tickMargin={8} minTickGap={20} />
        <YAxis tickLine={false} axisLine={false} allowDecimals={false} width={36} tickFormatter={compact} />
        <ChartTooltip content={<ChartTooltipContent />} />
        <Bar dataKey="complaints" fill="var(--color-complaints)" radius={[4, 4, 0, 0]} isAnimationActive={animate()} animationDuration={700} />
        {flatExpected === null
          ? <Line dataKey="expected" stroke="var(--color-expected)" strokeDasharray="5 4" strokeWidth={2} dot={{ r: 2.5 }} connectNulls isAnimationActive={animate()} animationDuration={900} />
          : <ReferenceLine y={flatExpected} stroke="var(--urgent)" strokeDasharray="5 4" />}
        {warnWeek && <ReferenceLine x={warnWeek} stroke="var(--soon)" strokeWidth={2} />}
        <ChartLegend content={<ChartLegendContent />} />
      </ComposedChart>
    </ChartContainer>
  )
}
