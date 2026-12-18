import { useState } from "react"
import { useMutation, useQueryClient } from "@tanstack/react-query"
import { FolderOpen, Play, Undo2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { ErrorNote } from "@/components/shared"
import { send } from "@/lib/api"
import { useScope } from "@/lib/scope"
import { DatasetManager, JobProgress } from "@/pages/try"

export default function FirstRun() {
  const { meta } = useScope()
  const client = useQueryClient()
  const [job, setJob] = useState<string | null>(null)
  const build = useMutation({ mutationFn: () => send<{ job: string }>("/first-build"), onSuccess: (r) => setJob(r.job) })
  const reset = useMutation({ mutationFn: () => send("/datasets/reset"), onSuccess: () => client.invalidateQueries() })
  const info = meta?.first_run
  const missing = info?.missing ?? []
  return (
    <div className="grid min-h-svh place-items-center bg-muted/40 p-6">
      <Card className="page-in w-full min-w-0 max-w-2xl">
        <CardContent className="space-y-5">
          <span className="grid size-11 place-items-center rounded-xl bg-primary text-primary-foreground">
            <svg viewBox="0 0 32 32" className="size-6" aria-hidden><path fill="currentColor" d="M3 3H31L22 12H0ZM11 14H24L11 27H0ZM17 24H31L26 29H12Z" /></svg>
          </span>
          {info && !info.original ? (
            <>
              <h1 className="text-2xl font-bold">This data has not been processed yet</h1>
              <p className="text-muted-foreground">Go back to the original data, then load the new data again under Try it.</p>
              <Button size="lg" onClick={() => reset.mutate()} disabled={reset.isPending}><Undo2 />Back to the original data</Button>
            </>
          ) : (
            <>
              <h1 className="text-2xl font-bold">Welcome to Zenvo</h1>
              <p className="text-muted-foreground">Zenvo reads what customers and staff say about your stores, then tells you what to fix first. Before the first look, it needs to read the messages once. That takes about a minute.</p>
              {missing.length > 0 ? (
                <div className="flex items-start gap-3 rounded-xl border border-soon/30 bg-soon-soft px-4 py-3 text-sm">
                  <FolderOpen className="mt-0.5 size-4 shrink-0 text-soon" />
                  <p>Choose a folder or ZIP below, or place the five CSV files in <code className="text-xs break-all">{info?.data_folder}</code>, then reload this page. Missing: {missing.join(", ")}.</p>
                </div>
              ) : job ? (
                <JobProgress id={job} onDone={(ok) => { if (ok) client.invalidateQueries(); else setJob(null) }} />
              ) : (
                <Button size="lg" onClick={() => build.mutate()} disabled={build.isPending}><Play />Read the messages</Button>
              )}
              {missing.length > 0 && <DatasetManager firstRun />}
              {build.isError && <ErrorNote error={build.error} />}
            </>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
