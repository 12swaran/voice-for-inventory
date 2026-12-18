import { lazy, Suspense } from "react"
import { Navigate, Route, Routes } from "react-router"
import { Shell } from "@/components/layout"
import { Loading } from "@/components/shared"
import { useScope } from "@/lib/scope"
import FirstRun from "@/pages/first-run"
import TryPage from "@/pages/try"
import HomePage from "@/pages/home"
const WarningsPage = lazy(() => import("@/pages/warnings"))
const StoresPage = lazy(() => import("@/pages/stores"))
const ReportsPage = lazy(() => import("@/pages/reports"))
const JudgesPage = lazy(() => import("@/pages/judges"))
const FixPage = lazy(() => import("@/pages/fix"))
const AskPage = lazy(() => import("@/pages/ask"))

export default function App() {
  const { meta, loading } = useScope()
  if (loading || !meta) {
    return <div className="mx-auto max-w-3xl p-10"><Loading rows={4} /></div>
  }
  if (!meta.ready) return <FirstRun />
  return (
    <Shell key={meta.dataset.key}>
      <Suspense fallback={<Loading rows={4} />}>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/ask" element={<AskPage />} />
        <Route path="/fix" element={<FixPage />} />
        <Route path="/warnings" element={<WarningsPage />} />
        <Route path="/stores" element={<StoresPage />} />
        <Route path="/reports" element={<ReportsPage />} />
        <Route path="/try" element={<TryPage />} />
        <Route path="/judges" element={<JudgesPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      </Suspense>
    </Shell>
  )
}
