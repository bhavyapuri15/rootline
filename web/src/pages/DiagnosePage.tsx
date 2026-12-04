import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { Network } from 'lucide-react'
import { api, unwrap } from '@/api/client'
import { diagnoseStream } from '@/api/sse'
import type { DiagnoseResult, FollowUpField, IncidentDraft, IncidentReport, StreamedTraceEvent } from '@/api/types'
import { SyntheticBadge } from '@/components/ui/Badge'
import { Card, PageHeader } from '@/components/ui/Card'
import { Empty, ErrorState, Loading } from '@/components/ui/States'
import { FollowUp } from '@/features/diagnose/FollowUp'
import { IncidentForm } from '@/features/diagnose/IncidentForm'
import { applyAnswers, EMPTY_DRAFT, requestBody } from '@/features/diagnose/incident'
import { Progress } from '@/features/diagnose/Progress'
import { ReportView } from '@/features/diagnose/ReportView'
import { ReviewPanel } from '@/features/diagnose/ReviewPanel'
import { formatMs } from '@/lib/format'

export function DiagnosePage() {
  const [params, setParams] = useSearchParams()
  const reportParam = params.get('report')
  const [draft, setDraft] = useState<IncidentDraft>(EMPTY_DRAFT)
  const [files, setFiles] = useState<File[]>([])
  const [events, setEvents] = useState<StreamedTraceEvent[]>([])
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState<DiagnoseResult | null>(null)
  const [error, setError] = useState<unknown>(null)
  const abort = useRef<AbortController | null>(null)

  useEffect(() => () => abort.current?.abort(), [])

  // a stored report opened from the run trace (?report=RPT-…)
  const stored = useQuery({
    queryKey: ['report', reportParam],
    enabled: !!reportParam && !result,
    queryFn: () => unwrap(api.GET('/api/v1/reports/{report_id}', { params: { path: { report_id: reportParam! } } })),
  })

  const run = useCallback(
    async (next: IncidentDraft) => {
      abort.current?.abort()
      const ctrl = new AbortController()
      abort.current = ctrl
      setRunning(true)
      setError(null)
      setEvents([])
      setResult(null)
      if (reportParam) setParams({}, { replace: true })
      try {
        const out = await diagnoseStream(requestBody(next, files), {
          signal: ctrl.signal,
          onTrace: (ev) => setEvents((prev) => [...prev, ev]),
        })
        setResult(out)
      } catch (exc) {
        if (!ctrl.signal.aborted) setError(exc)
      } finally {
        if (abort.current === ctrl) setRunning(false)
      }
    },
    [files, reportParam, setParams],
  )

  function continueWith(answers: Partial<Record<FollowUpField, string>>) {
    const next = applyAnswers(draft, answers)
    setDraft(next)
    void run(next) // the first submission's uploads are sent again
  }

  const report: IncidentReport | null | undefined = result?.report ?? (reportParam ? stored.data : null)
  const runId = result?.run_id ?? report?.run_id

  return (
    <>
      <PageHeader
        title="Diagnose an incident"
        badges={<SyntheticBadge />}
        actions={
          runId && (
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <span>Run</span>
              <Link to={`/runs/${runId}`} className="inline-flex items-center gap-1 rounded border border-line bg-white px-2.5 py-1 font-mono font-medium text-slate-800 hover:text-primary">
                <Network aria-hidden="true" className="size-3.5" />
                {runId}
              </Link>
            </div>
          )
        }
      />
      <p className="-mt-3 mb-6 max-w-3xl text-sm text-slate-600">
        Rootline retrieves manual sections and past incidents, proposes causes with citations, verifies each citation and abstains when the evidence is insufficient.
        You decide.
      </p>
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
        <IncidentForm draft={draft} files={files} running={running} onChange={setDraft} onFiles={setFiles} onSubmit={() => void run(draft)} />

        <div className="space-y-6 lg:col-span-3">
          <Progress events={events} running={running} />
          {result?.outcome === 'NEEDS_INFO' && !running && (
            <FollowUp key={result.run_id} questions={result.follow_up_questions ?? []} fields={result.follow_up_fields ?? []} running={running} onSubmit={continueWith} />
          )}
        </div>

        <Card aria-label="Report" className="flex min-h-[24rem] flex-col lg:col-span-5">
          {error != null && <ErrorState title="Could not diagnose" error={error} onRetry={() => void run(draft)} />}
          {error == null && running && <Loading label="Retrieving evidence, diagnosing and verifying…" />}
          {error == null && !running && reportParam && !result && stored.isPending && <Loading label="Loading the report…" />}
          {error == null && !running && reportParam && !result && stored.isError && <ErrorState title="Could not load the report" error={stored.error} onRetry={() => stored.refetch()} />}
          {error == null && !running && report && (
            <>
              <ReportView report={report} />
              {result && (
                <p className="mb-4 font-mono text-xs text-slate-500">
                  {formatMs(result.latency_ms)} · {result.retries} retries · {result.usage?.llm_calls ?? 0} model calls
                </p>
              )}
              <ReviewPanel key={report.incident_id} report={report} onReviewed={(r) => (result ? setResult({ ...result, report: r.report }) : void stored.refetch())} />
            </>
          )}
          {error == null && !running && !report && result?.outcome === 'NEEDS_INFO' && (
            <Empty title="More information needed">Answer the follow-up questions to continue the diagnosis.</Empty>
          )}
          {error == null && !running && !report && !result && !reportParam && (
            <Empty title="No report yet">Describe an incident or upload a log, then run the diagnosis.</Empty>
          )}
        </Card>
      </div>
    </>
  )
}
