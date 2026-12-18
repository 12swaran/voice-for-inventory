import { Bar, BarChart, CartesianGrid, ComposedChart, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { cn } from "@/lib/utils"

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
              <div className={cn("grow-y w-full rounded-md", last ? "bg-primary" : "bg-primary/25")}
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

export function TrendChart({ data, series, selected, height = 260 }: {
  data: Record<string, unknown>[]
  series: { key: string; label: string; color: string }[]
  selected?: string
  height?: number
}) {
  const config = Object.fromEntries(series.map((s) => [s.key, { label: s.label, color: s.color }])) satisfies ChartConfig
  return (
    <ChartContainer config={config} className="w-full" style={{ height }}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="label" tickLine={false} axisLine={false} tickMargin={8} minTickGap={24} />
        <YAxis tickLine={false} axisLine={false} width={44} />
        <ChartTooltip content={<ChartTooltipContent />} />
        {selected && <ReferenceLine x={selected} stroke="var(--color-soon, var(--soon))" strokeDasharray="4 4" />}
        {series.map((s) => (
          <Line key={s.key} dataKey={s.key} type="monotone" stroke={`var(--color-${s.key})`} strokeWidth={2.25} dot={false} animationDuration={900} />
        ))}
        <ChartLegend content={<ChartLegendContent />} />
      </LineChart>
    </ChartContainer>
  )
}

const URGENCY_SERIES = [
  { key: "critical", label: "Fix today", color: "var(--urgent)" },
  { key: "high", label: "Fix within a day", color: "var(--soon)" },
  { key: "medium", label: "Fix this week", color: "var(--week)" },
  { key: "low", label: "Minor", color: "color-mix(in oklch, var(--muted-foreground) 45%, transparent)" },
]

/** Horizontal bars split by urgency, one bar per region or team. */
export function UrgencyBars({ data, category, height }: { data: Record<string, unknown>[]; category: string; height?: number }) {
  const config = Object.fromEntries(URGENCY_SERIES.map((s) => [s.key, { label: s.label, color: s.color }])) satisfies ChartConfig
  return (
    <ChartContainer config={config} className="w-full" style={{ height: height ?? Math.max(180, data.length * 40 + 60) }}>
      <BarChart data={data} layout="vertical" margin={{ top: 0, right: 12, left: 0, bottom: 0 }}>
        <CartesianGrid horizontal={false} />
        <XAxis type="number" tickLine={false} axisLine={false} />
        <YAxis type="category" dataKey={category} tickLine={false} axisLine={false} width={150} tick={{ fontSize: 12 }} />
        <ChartTooltip content={<ChartTooltipContent />} />
        {URGENCY_SERIES.map((s, i) => (
          <Bar key={s.key} dataKey={s.key} stackId="u" fill={`var(--color-${s.key})`} radius={i === URGENCY_SERIES.length - 1 ? [0, 4, 4, 0] : 0} animationDuration={700} />
        ))}
        <ChartLegend content={<ChartLegendContent />} />
      </BarChart>
    </ChartContainer>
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
      <ComposedChart data={data} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="label" tickLine={false} axisLine={false} tickMargin={8} minTickGap={20} />
        <YAxis tickLine={false} axisLine={false} allowDecimals={false} width={40} />
        <ChartTooltip content={<ChartTooltipContent />} />
        <Bar dataKey="complaints" fill="var(--color-complaints)" radius={[4, 4, 0, 0]} animationDuration={700} />
        {flatExpected === null
          ? <Line dataKey="expected" stroke="var(--color-expected)" strokeDasharray="5 4" strokeWidth={2} dot={{ r: 2.5 }} connectNulls animationDuration={900} />
          : <ReferenceLine y={flatExpected} stroke="var(--urgent)" strokeDasharray="5 4" />}
        {warnWeek && <ReferenceLine x={warnWeek} stroke="var(--soon)" strokeWidth={2} />}
        <ChartLegend content={<ChartLegendContent />} />
      </ComposedChart>
    </ChartContainer>
  )
}
