// Talks to FULL_CODE/api (the Python server). Every type matches a JSON answer there.

export type Severity = "critical" | "high" | "medium" | "low"
export type Option = { value: string; label: string }

export type Message = {
  id: string
  text: string
  severity: Severity
  urgency: string
  problem: string
  problem_id: string
  team: string
  step: string
  store: string | null
  store_id: string | null
  region: string | null
  when: string
  channel: string
  language: string
  rating: number | null
  check_reasons: string[]
  corrected: boolean
  actionable: boolean
  technical: {
    margin: number | null
    review_below: number
    company_minimum: string
    escalation: string
    raw_store: string
    store_match: string
    evidence_ok: boolean
    correction: null | { problem_id: string; severity: string; actionable: number | null; store_id: string | null; reason: string | null; reviewer: string | null }
  }
}

export type Problem = {
  rank: number
  problem: string
  problem_id: string
  team: string
  step: string
  severity: Severity
  urgency: string
  complaints: number
  stores: number
  store_names: string
  change: string
  direction: "up" | "down" | "flat"
  warnings: number
  evidence_ids: string[]
  quote?: { text: string; store: string; when: string; id: string }
}

export type WeekPoint = { week: string; label: string; count: number | null }

export type Warning = {
  key: string
  week: string
  week_label: string
  store: string
  store_id: string
  problem: string
  problem_id: string
  observed: number
  expected: number
  team: string
  step: string
  region: string | null
  first_detected: string | null
  evidence_count: number
}

export type Meta = {
  ready: boolean
  dataset: { key: string; name: string; original: boolean; can_reset: boolean; build_seconds: number | null }
  regions?: Option[]
  weeks?: (Option & { warnings: number })[]
  corrections?: number
  first_run?: { original: boolean; data_folder: string; missing: string[] }
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

type Params = Record<string, string | number | boolean | string[] | null | undefined>

export function query(params: Params = {}): string {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "" || v === false) continue
    if (Array.isArray(v)) v.forEach((x) => q.append(k, x))
    else q.set(k, String(v))
  }
  const s = q.toString()
  return s ? `?${s}` : ""
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Something went wrong (${res.status}).`
    try {
      const body = await res.json()
      if (typeof body.detail === "string") message = body.detail
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join(". ")
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, message)
  }
  return res.json() as Promise<T>
}

export function get<T>(path: string, params?: Params): Promise<T> {
  return fetch(`/api${path}${query(params)}`).then((r) => handle<T>(r))
}

export function send<T>(path: string, body?: unknown, method = "POST"): Promise<T> {
  return fetch(`/api${path}`, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  }).then((r) => handle<T>(r))
}

export function upload<T>(path: string, file: File): Promise<T> {
  const form = new FormData()
  form.append("file", file)
  return fetch(`/api${path}`, { method: "POST", body: form }).then((r) => handle<T>(r))
}

export function href(path: string, params?: Params): string {
  return `/api${path}${query(params)}`
}

export function downloadText(text: string, name: string, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const a = Object.assign(document.createElement("a"), { href: url, download: name })
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
