import { useSearchParams } from "react-router"
import type { View } from "@/components/views"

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
