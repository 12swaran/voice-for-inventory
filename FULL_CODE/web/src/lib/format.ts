export function plural(n: number, word: string, many?: string) {
  return `${n.toLocaleString()} ${n === 1 ? word : (many ?? word + "s")}`
}

export function when(iso: string, withTime = true) {
  const d = new Date(iso)
  const day = d.toLocaleDateString("en-GB", { day: "2-digit", month: "short" })
  return withTime ? `${day}, ${d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}` : day
}

/** Plain-words definitions, shown where a word might be new. */
export const WORDS: Record<string, string> = {
  Message: "Anything a customer or staff member wrote: a review, an app rating, a call to the help line or a shift note.",
  Complaint: "A message about something a store team can fix.",
  Urgent: "Someone could get hurt or sick, like expired food, pests or a wet floor. Deal with it today.",
  Warning: "One store suddenly gets many more complaints about the same thing than it normally does.",
  Region: "A group of stores. Messages that name no store, like most online orders, are under Online orders (no store).",
}
