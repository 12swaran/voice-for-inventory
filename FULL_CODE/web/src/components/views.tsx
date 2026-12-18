import { useSearchParams } from "react-router"
import type { LucideIcon } from "lucide-react"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"

export type View = { value: string; label: string; icon?: LucideIcon }

/** Which part of a page is showing. Kept in the address (?view=) so links can open a part directly. */
export function useView(views: View[]) {
  const [params, setParams] = useSearchParams()
  const current = views.some((v) => v.value === params.get("view")) ? params.get("view")! : views[0].value
  const set = (value: string) => setParams((p) => {
    const next = new URLSearchParams()
    if (value !== views[0].value) next.set("view", value)
    void p
    return next
  }, { replace: true })
  return [current, set, params] as const
}

export function ViewTabs({ views, value, onChange }: { views: View[]; value: string; onChange: (v: string) => void }) {
  return (
    <Tabs value={value} onValueChange={(v) => onChange(String(v))} className="-mx-1 overflow-x-auto px-1 pb-1">
      <TabsList className="h-auto w-max gap-1 bg-muted/70 p-1">
        {views.map((v) => (
          <TabsTrigger key={v.value} value={v.value} className="h-8 gap-1.5 px-3 text-sm">
            {v.icon && <v.icon className="size-4" />}
            {v.label}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>
  )
}
