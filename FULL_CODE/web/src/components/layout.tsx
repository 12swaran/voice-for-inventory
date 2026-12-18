import { useEffect, type ReactNode } from "react"
import { NavLink, useLocation } from "react-router"
import { useTheme } from "next-themes"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import {
  BadgeCheck, CalendarDays, FileText, FlaskConical, House, MapPin, MessagesSquare, Moon, Siren, Store, Sun, Undo2, Wrench,
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import {
  Sidebar, SidebarContent, SidebarFooter, SidebarGroup, SidebarGroupContent, SidebarGroupLabel, SidebarHeader, SidebarInset,
  SidebarMenu, SidebarMenuBadge, SidebarMenuButton, SidebarMenuItem, SidebarProvider, SidebarRail, SidebarTrigger,
} from "@/components/ui/sidebar"
import { Separator } from "@/components/ui/separator"
import { send } from "@/lib/api"
import { useSidebar } from "@/hooks/use-sidebar"
import { useScope } from "@/lib/scope"

const PAGES = [
  { to: "/", label: "Home", icon: House, help: "The week in one look." },
  { to: "/ask", label: "Ask Zenvo", icon: MessagesSquare, help: "Ask a question in your own words." },
  { to: "/fix", label: "What to fix", icon: Wrench, help: "Every problem, who fixes it and what to do." },
  { to: "/warnings", label: "Warnings", icon: Siren, help: "Stores where one problem is suddenly growing." },
  { to: "/stores", label: "Find a store", icon: Store, help: "One store's complaints, or search every message." },
  { to: "/reports", label: "Reports", icon: FileText, help: "A one-page summary for each region." },
] as const

const TOOLS = [
  { to: "/try", label: "Try it", icon: FlaskConical, help: "Test a complaint, check a file or load different data." },
  { to: "/judges", label: "For judges", icon: BadgeCheck, help: "Scores, the method and the official detector." },
] as const

function Logo() {
  return (
    <svg viewBox="0 0 32 32" className="size-5" aria-hidden>
      <path fill="currentColor" d="M3 3H31L22 12H0ZM11 14H24L11 27H0ZM17 24H31L26 29H12Z" />
    </svg>
  )
}

function NavItems({ items }: { items: readonly { to: string; label: string; icon: typeof House }[] }) {
  const { pathname } = useLocation()
  const { meta, week } = useScope()
  const { setOpenMobile } = useSidebar()
  const warnings = meta?.weeks?.find((w) => w.value === week)?.warnings ?? 0
  return (
    <SidebarMenu>
      {items.map((p) => {
        const active = p.to === "/" ? pathname === "/" : pathname.startsWith(p.to)
        return (
          <SidebarMenuItem key={p.to}>
            <SidebarMenuButton isActive={active} tooltip={p.label} size="lg" className="h-10 text-[0.95rem] data-active:font-semibold"
              render={<NavLink to={p.to} onClick={() => setOpenMobile(false)} />}>
              <p.icon />
              <span>{p.label}</span>
            </SidebarMenuButton>
            {p.to === "/warnings" && warnings > 0 && (
              <SidebarMenuBadge className="num rounded-full bg-soon-soft text-soon">{warnings}</SidebarMenuBadge>
            )}
          </SidebarMenuItem>
        )
      })}
    </SidebarMenu>
  )
}

function AppSidebar() {
  const { meta } = useScope()
  return (
    <Sidebar collapsible="icon" variant="inset">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton size="lg" render={<NavLink to="/" />} tooltip="Zenvo">
              <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-primary text-primary-foreground"><Logo /></span>
              <span className="grid leading-tight">
                <span className="font-bold tracking-tight">Zenvo</span>
                <span className="truncate text-xs text-muted-foreground">What customers are telling your stores</span>
              </span>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupLabel>Every week</SidebarGroupLabel>
          <SidebarGroupContent><NavItems items={PAGES} /></SidebarGroupContent>
        </SidebarGroup>
        <SidebarGroup>
          <SidebarGroupLabel>Tools</SidebarGroupLabel>
          <SidebarGroupContent><NavItems items={TOOLS} /></SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>
      <SidebarFooter className="group-data-[collapsible=icon]:hidden">
        <p className="px-2 pb-1 text-xs leading-relaxed text-muted-foreground">
          Data: {meta?.dataset.name ?? "…"}
          {meta?.corrections ? <><br />{meta.corrections} correction{meta.corrections === 1 ? "" : "s"} saved on this computer</> : null}
        </p>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  )
}

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme()
  const dark = resolvedTheme === "dark"
  return (
    <Button variant="ghost" size="icon" onClick={() => setTheme(dark ? "light" : "dark")} aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}>
      {dark ? <Sun /> : <Moon />}
    </Button>
  )
}

function ScopePickers() {
  const { meta, week, region, setWeek, setRegion } = useScope()
  if (!meta?.weeks) return null
  const weekItems = meta.weeks.map((w) => ({ value: w.value, label: w.label }))
  return (
    <div className="order-last flex w-full min-w-0 items-center gap-2 sm:order-none sm:w-auto sm:flex-1 sm:justify-end">
      <Select value={region} onValueChange={(v) => v && setRegion(v)} items={meta.regions}>
        <SelectTrigger className="h-9 min-w-0 flex-1 bg-card sm:w-auto sm:flex-none sm:min-w-40" aria-label="Which region?">
          <MapPin className="text-muted-foreground" /><SelectValue />
        </SelectTrigger>
        <SelectContent>{meta.regions?.map((r) => <SelectItem key={r.value} value={r.value}>{r.label}</SelectItem>)}</SelectContent>
      </Select>
      <Select value={week} onValueChange={(v) => v && setWeek(v)} items={weekItems}>
        <SelectTrigger className="h-9 min-w-0 flex-1 bg-card sm:w-auto sm:flex-none sm:min-w-52" aria-label="Which week?">
          <CalendarDays className="text-muted-foreground" /><SelectValue />
        </SelectTrigger>
        <SelectContent className="max-h-80">
          {meta.weeks.map((w) => (
            <SelectItem key={w.value} value={w.value}>
              <span className="num">{w.label}</span>
              {w.warnings > 0 && <span className="ml-2 rounded-full bg-soon-soft px-1.5 text-[0.7rem] font-semibold text-soon">{w.warnings} warning{w.warnings > 1 ? "s" : ""}</span>}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

function OtherDataBanner() {
  const { meta } = useScope()
  const client = useQueryClient()
  const reset = useMutation({ mutationFn: () => send("/datasets/reset"), onSuccess: () => {
    client.removeQueries({ type: "inactive" })
    return client.invalidateQueries()
  } })
  if (!meta || meta.dataset.original) return null
  return (
    <div className="mx-4 mt-3 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-soon/30 bg-soon-soft px-4 py-2.5 text-sm md:mx-6">
      <p>All pages use <b>{meta.dataset.name}</b>. Change the dataset in Try it.</p>
      {meta.dataset.can_reset && <Button size="sm" variant="outline" onClick={() => reset.mutate()} disabled={reset.isPending}><Undo2 />Back to the original data</Button>}
    </div>
  )
}

export function Shell({ children }: { children: ReactNode }) {
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo({ top: 0 }) }, [pathname])
  return (
    <SidebarProvider>
      <AppSidebar />
      <SidebarInset className="min-w-0">
        <header className="sticky top-0 z-20 flex min-h-14 flex-wrap items-center gap-2 border-b bg-background/85 px-3 py-2 backdrop-blur-md md:rounded-t-xl md:px-4">
          <SidebarTrigger aria-label="Show or hide the menu" />
          <Separator orientation="vertical" className="mr-1 hidden h-5 sm:block" />
          <span className="flex-1 font-bold sm:hidden">Zenvo</span>
          <ScopePickers />
          <ThemeToggle />
        </header>
        <OtherDataBanner />
        <main key={pathname} className="page-in mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-6 md:px-6 md:py-8">
          {children}
        </main>
      </SidebarInset>
    </SidebarProvider>
  )
}
