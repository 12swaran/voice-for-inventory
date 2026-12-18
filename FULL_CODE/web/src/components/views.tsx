import type { LucideIcon } from "lucide-react"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"

export type View = { value: string; label: string; icon?: LucideIcon }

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
