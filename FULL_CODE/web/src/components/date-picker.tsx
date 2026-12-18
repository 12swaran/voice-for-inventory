import { useState } from "react"
import { CalendarDays, X } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Calendar } from "@/components/ui/calendar"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { cn } from "@/lib/utils"

const iso = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`
const parse = (s?: string) => (s && /^\d{4}-\d{2}-\d{2}$/.test(s) ? new Date(`${s}T00:00:00`) : undefined)
const show = (d: Date) => d.toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" })

/** A shadcn date picker that reads and writes YYYY-MM-DD, limited to the days the data covers. */
export function DatePicker({ value, onChange, min, max, label, placeholder = "Pick a day", clearable, className }: {
  value?: string
  onChange: (day: string) => void
  min?: string
  max?: string
  label: string
  placeholder?: string
  clearable?: boolean
  className?: string
}) {
  const [open, setOpen] = useState(false)
  const day = parse(value)
  const from = parse(min)
  const to = parse(max)
  return (
    <div className={cn("flex items-center gap-1", className)}>
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger render={<Button variant="outline" className={cn("h-9 w-44 justify-start font-normal", !day && "text-muted-foreground")} aria-label={label} />}>
          <CalendarDays className="text-muted-foreground" />
          <span className="num">{day ? show(day) : placeholder}</span>
        </PopoverTrigger>
        <PopoverContent className="w-auto p-0" align="start">
          <Calendar mode="single" selected={day} defaultMonth={day ?? to} startMonth={from} endMonth={to}
            disabled={[...(from ? [{ before: from }] : []), ...(to ? [{ after: to }] : [])]}
            captionLayout="dropdown" weekStartsOn={1}
            onSelect={(d) => { if (d) { onChange(iso(d)); setOpen(false) } }} />
        </PopoverContent>
      </Popover>
      {clearable && day && (
        <Button variant="ghost" size="icon-sm" onClick={() => onChange("")} aria-label={`Clear ${label}`}><X /></Button>
      )}
    </div>
  )
}
