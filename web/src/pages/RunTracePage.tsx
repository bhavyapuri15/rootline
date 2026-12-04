import { useMemo } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { Coins, Cpu, Download, ExternalLink, Hash, RotateCcw, Timer } from 'lucide-react'
import { api, unwrap } from '@/api/client'
import type { RunDetail, TraceEvent } from '@/api/types'
import { MetricCard } from '@/components/MetricCard'
import { StatusBadge, SyntheticBadge, Tag } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Card, CardHeader } from '@/components/ui/Card'
import { SelectField } from '@/components/ui/Field'
import { Empty, ErrorState, Loading } from '@/components/ui/States'
import { buildTimeline } from '@/features/trace/timeline'
import { TimelineView } from '@/features/trace/TimelineView'
import { formatDate, formatMs } from '@/lib/format'
import type { ReportStatus } from '@/api/types'

const STATUSES = new Set(['SUGGESTED', 'CONFIRMED', 'REJECTED', 'ABSTAINED'])

export function RunTracePage() {
  const { runId } = useParams()
  const navigate = useNavigate()
  const runs = useQuery({ queryKey: ['runs'], queryFn: () => unwrap(api.GET('/api/v1/runs', { params: { query: { limit: 100 } } })) })
  const selected = runId ?? runs.data?.[0]?.run_id
  const detail = useQuery({
    queryKey: ['run', selected],
    enabled: !!selected,
    queryFn: () => unwrap(api.GET('/api/v1/runs/{run_id}', { params: { path: { run_id: selected! } } })),
  })

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            Run {selected && <span className="font-mono font-semibold">{selected}</span>}
          </h1>
          {detail.data && <Tag>{detail.data.outcome.toLowerCase()}</Tag>}
          {detail.data?.status && STATUSES.has(detail.data.status) && <StatusBadge status={detail.data.status as ReportStatus} />}
          <SyntheticBadge />
        </div>
        <div className="flex flex-wrap items-end gap-2">
          {runs.data && runs.data.length > 0 && (
            <div className="w-72">
              <SelectField label="Agent run" value={selected ?? ''} onChange={(e) => navigate(`/runs/${e.target.value}`)}>
                {runs.data.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · {r.status ?? r.outcome} · {formatDate(r.created_at)}
                  </option>
                ))}
              </SelectField>
            </div>
          )}
          {detail.data && (
            <>
              <Button variant="secondary" size="sm" onClick={() => download(detail.data)}>
                <Download aria-hidden="true" className="size-4" /> Export JSON
              </Button>
              {detail.data.report_id && (
                <Link to={`/diagnose?report=${encodeURIComponent(detail.data.report_id)}`} className="inline-flex items-center gap-1.5 rounded bg-primary px-3 py-1.5 text-xs font-medium text-white hover:bg-primary-hover">
                  <ExternalLink aria-hidden="true" className="size-4" /> View diagnosis
                </Link>
              )}
            </>
          )}
        </div>
      </div>

      {runs.isPending && <Loading label="Loading runs…" />}
      {runs.isError && <ErrorState title="Could not load runs" error={runs.error} onRetry={() => runs.refetch()} />}
      {runs.data && !runs.data.length && !runId && <Empty title="No agent runs yet">Run a diagnosis and its trace appears here.</Empty>}
      {selected && detail.isPending && <Loading label="Loading the trace…" />}
      {detail.isError && <ErrorState title="Could not load this run" error={detail.error} onRetry={() => detail.refetch()} />}
      {detail.data && <RunView run={detail.data} />}
    </div>
  )
}

function download(run: RunDetail) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(run, null, 2)], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = `${run.run_id}.json`
  a.click()
  URL.revokeObjectURL(url)
}

function RunView({ run }: { run: RunDetail }) {
  const trace = useMemo(() => run.trace ?? [], [run.trace])
  const uploads = run.uploads ?? []
  const questions = run.follow_up_questions ?? []
  const timeline = useMemo(() => buildTimeline(trace), [trace])
  const tokens = run.prompt_tokens != null || run.completion_tokens != null ? (run.prompt_tokens ?? 0) + (run.completion_tokens ?? 0) : null
  return (
    <>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600">
        <span>
          Created by <span className="font-mono font-medium text-slate-800">{run.created_by ?? '—'}</span>
        </span>
        <span className="font-mono text-slate-700">{formatDate(run.created_at)}</span>
        {run.awaiting_approval && <span className="text-primary">awaiting a reviewer</span>}
      </div>
      <section aria-label="Run metrics" className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
        <MetricCard label="Total latency" value={run.latency_ms / 1000} decimals={1} suffix=" s" icon={Timer} />
        <MetricCard label="LLM calls" value={run.llm_calls} icon={Cpu} />
        <MetricCard label="Tokens" value={tokens} icon={Hash} detail={tokens != null ? `${run.prompt_tokens ?? 0} in · ${run.completion_tokens ?? 0} out` : undefined} />
        <MetricCard label="Cost" value={run.cost_usd} decimals={4} prefix="$" icon={Coins} />
        <MetricCard label="Retries" value={run.retries} icon={RotateCcw} />
      </section>
      {trace.length === 0 ? (
        <Empty title="No trace events were recorded for this run" />
      ) : (
        <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
          <TimelineView timeline={timeline} />
          <div className="space-y-6 lg:col-span-4">
            <Verification trace={trace} />
            <Card aria-labelledby="components-title">
              <CardHeader id="components-title" title="Components" />
              <dl className="grid grid-cols-[8rem_1fr] gap-x-3 gap-y-1 text-xs">
                {Object.entries(run.components ?? {}).map(([k, v]) => (
                  <div key={k} className="contents">
                    <dt className="text-slate-500">{k}</dt>
                    <dd className="font-mono text-slate-800">{String(v)}</dd>
                  </div>
                ))}
              </dl>
            </Card>
            {(questions.length > 0 || uploads.length > 0) && (
              <Card aria-labelledby="inputs-title">
                <CardHeader id="inputs-title" title="Inputs" />
                {uploads.length > 0 && (
                  <ul className="mb-3 space-y-1 text-xs">
                    {uploads.map((u) => (
                      <li key={u.id} className="font-mono text-slate-700">
                        {u.name} · {u.size_bytes ?? '?'} bytes · untrusted upload
                      </li>
                    ))}
                  </ul>
                )}
                {questions.length > 0 && (
                  <ul className="list-inside list-disc space-y-1 text-xs text-slate-700">
                    {questions.map((q) => (
                      <li key={q}>{q}</li>
                    ))}
                  </ul>
                )}
              </Card>
            )}
          </div>
        </div>
      )}
      <p className="text-xs text-slate-500">Latency and token counts are those recorded for this run ({formatMs(run.latency_ms)} end to end).</p>
    </>
  )
}

function Verification({ trace }: { trace: TraceEvent[] }) {
  const verify = trace.filter((e) => e.kind === 'verify')
  const citation = verify.find((e) => e.name === 'citation_check')
  const result = [...verify].reverse().find((e) => e.name === 'result' || e.name === 'skipped')
  const support = verify.filter((e) => e.name.startsWith('support_check'))
  const d = (e?: TraceEvent) => (e?.data ?? {}) as Record<string, unknown>
  return (
    <Card aria-labelledby="verification-title">
      <CardHeader id="verification-title" title="Verification" aside={result ? (d(result).verified ? 'verified' : 'not verified') : undefined} />
      {!verify.length ? (
        <p className="text-xs text-slate-500">No verification step ran (for example, the agent asked follow-up questions first).</p>
      ) : (
        <div className="space-y-3 text-xs">
          {citation && (
            <p>
              Citation check:{' '}
              <span className={d(citation).ok ? 'font-semibold text-teal-800' : 'font-semibold text-red-700'}>{d(citation).ok ? 'all cited IDs were retrieved' : 'invalid citations'}</span>
              {Array.isArray(d(citation).invalid_ids) && (d(citation).invalid_ids as string[]).length > 0 && (
                <span className="font-mono"> ({(d(citation).invalid_ids as string[]).join(', ')})</span>
              )}
            </p>
          )}
          {support.length > 0 && (
            <ul className="space-y-2">
              {support.map((e) => (
                <li key={e.seq} className="rounded border border-line p-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-slate-800">
                      {String(d(e).cause ?? '—')} ← {String(d(e).chunk_id ?? '—')}
                    </span>
                    <span className={d(e).supported ? 'font-semibold text-teal-800' : 'font-semibold text-red-700'}>{d(e).supported ? 'supported' : 'not supported'}</span>
                  </div>
                  {typeof d(e).reason === 'string' && <p className="mt-1 line-clamp-3 text-slate-600">{d(e).reason as string}</p>}
                </li>
              ))}
            </ul>
          )}
          {result && Array.isArray(d(result).problems) && (d(result).problems as unknown[]).length > 0 && (
            <ul className="list-inside list-disc text-red-700">
              {(d(result).problems as unknown[]).map((p, i) => (
                <li key={i}>{String(p)}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </Card>
  )
}
