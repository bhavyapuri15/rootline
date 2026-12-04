import { lazy, Suspense } from 'react'
import { Navigate, Outlet, Route, Routes, useLocation } from 'react-router'
import { useAuth } from '@/auth/useAuth'
import { AppShell } from '@/components/layout/AppShell'
import { Loading } from '@/components/ui/States'

// one chunk per page: charts load with Evaluation only, the login accent with Login only
const LoginPage = lazy(() => import('@/pages/LoginPage').then((m) => ({ default: m.LoginPage })))
const DiagnosePage = lazy(() => import('@/pages/DiagnosePage').then((m) => ({ default: m.DiagnosePage })))
const KnowledgeBasePage = lazy(() => import('@/pages/KnowledgeBasePage').then((m) => ({ default: m.KnowledgeBasePage })))
const RunTracePage = lazy(() => import('@/pages/RunTracePage').then((m) => ({ default: m.RunTracePage })))
const EvaluationPage = lazy(() => import('@/pages/EvaluationPage').then((m) => ({ default: m.EvaluationPage })))
const NotFoundPage = lazy(() => import('@/pages/NotFoundPage').then((m) => ({ default: m.NotFoundPage })))

function RequireAuth() {
  const { session } = useAuth()
  const location = useLocation()
  if (!session) return <Navigate to="/login" replace state={{ from: location.pathname + location.search }} />
  return (
    <AppShell>
      <Suspense fallback={<Loading />}>
        <Outlet />
      </Suspense>
    </AppShell>
  )
}

export function App() {
  return (
    <Routes>
      <Route
        path="/login"
        element={
          <Suspense fallback={<Loading />}>
            <LoginPage />
          </Suspense>
        }
      />
      <Route element={<RequireAuth />}>
        <Route index element={<Navigate to="/diagnose" replace />} />
        <Route path="/diagnose" element={<DiagnosePage />} />
        <Route path="/knowledge-base" element={<KnowledgeBasePage />} />
        <Route path="/runs" element={<RunTracePage />} />
        <Route path="/runs/:runId" element={<RunTracePage />} />
        <Route path="/evaluation" element={<EvaluationPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  )
}
