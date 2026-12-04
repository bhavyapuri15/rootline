import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { FlaskConical, Layers, ListChecks } from 'lucide-react'
import { api, unwrap } from '@/api/client'
import type { EvalRun } from '@/api/types'
import { MetricCard } from '@/components/MetricCard'
import { SyntheticBadge, Tag } from '@/components/ui/Badge'
import { Card, CardHeader, PageHeader, SubHeading } from '@/components/ui/Card'
import { SelectField } from '@/components/ui/Field'
import { Empty, ErrorState, Loading } from '@/components/ui/States'
import { Table, Td, Th } from '@/components/ui/Table'
import { ForestPlot, RiskCoverageChart } from '@/features/eval/charts'
import { curveName, deltaGroups, fmt, fmtCI, isCI, riskCoverageCurves, systemsTables, type CI } from '@/features/eval/metrics'
import { formatDate } from '@/lib/format'

export function EvaluationPage() {
  const runs = useQuery({ queryKey: ['eval-runs'], queryFn: () => unwrap(api.GET('/api/v1/eval/runs')) })
  const [chosen, setChosen] = useState<string | null>(null)
  const name = chosen ?? runs.data?.[0]?.name ?? null
  const run = useQuery({
    queryKey: ['eval-run', name],
    enabled: !!name,
    queryFn: () => unwrap(api.GET('/api/v1/eval/runs/{name}', { params: { path: { name: name! } } })),
  })

  return (
    <>
      <PageHeader title="Evaluation" badges={<SyntheticBadge>Synthetic and public research data</SyntheticBadge>} />
      <p className="-mt-3 mb-6 max-w-3xl text-sm text-slate-600">
        Results of logged evaluation runs in <span className="font-mono">eval/results/</span>, shown exactly as each run wrote them: point estimates with 95% bootstrap
        confidence intervals. This page computes no numbers of its own.
      </p>
      {runs.isPending && <Loading label="Loading logged runs…" />}
      {runs.isError && <ErrorState title="Could not load evaluation runs" error={runs.error} onRetry={() => runs.refetch()} />}
      {runs.data && !runs.data.length && <Empty title="No logged evaluation runs">Run an evaluation (see docs/EVALUATION.md) to see results here.</Empty>}
      {runs.data && runs.data.length > 0 && (
        <div className="mb-6 w-full max-w-xl">
          <SelectField label="Logged run" value={name ?? ''} onChange={(e) => setChosen(e.target.value)}>
            {(['test', 'dev'] as const).map((split) => (
              <optgroup key={split} label={split === 'test' ? 'Test split (reported results)' : 'Dev split (development and gate runs)'}>
                {runs.data
                  .filter((r) => r.split === split)
                  .map((r) => (
                    <option key={r.name} value={r.name}>
                      {r.suite} · {r.dataset ?? '—'} · {formatDate(r.created_at)}
                    </option>
                  ))}
              </optgroup>
            ))}
          </SelectField>
        </div>
      )}
      {name && run.isPending && <Loading label="Loading the run…" />}
      {run.isError && <ErrorState title="Could not load this run" error={run.error} onRetry={() => run.refetch()} />}
      {run.data && <RunResults run={run.data} />}
    </>
  )
}

function RunResults({ run }: { run: EvalRun }) {
  const tables = useMemo(() => systemsTables(run.metrics), [run.metrics])
  const deltas = useMemo(() => deltaGroups(run.metrics), [run.metrics])
  const curves = useMemo(() => riskCoverageCurves(run.metrics), [run.metrics])
  const headline = useMemo(() => {
    const t = tables[0]
    const row = t?.rows.find((r) => r.name === 'agent') ?? t?.rows[0]
    if (!row) return []
    return Object.entries(row.cells)
      .filter((e): e is [string, CI] => isCI(e[1]) && e[1].value != null)
      .slice(0, 2)
      .map(([k, ci]) => ({ label: `${row.name} · ${k}`, ci }))
  }, [tables])
  const items = typeof run.metrics.items === 'number' ? run.metrics.items : null

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
        <Tag>{run.name}</Tag>
        <Tag>{run.split}</Tag>
        {run.dataset && <span>dataset <span className="font-mono">{run.dataset}</span></span>}
        {run.git_commit && <span>commit <span className="font-mono">{run.git_commit}</span></span>}
      </div>

      <section aria-label="Headline results" className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <MetricCard label="Items evaluated" value={items} icon={ListChecks} />
        <MetricCard label="Systems compared" value={tables[0]?.rows.length ?? null} icon={Layers} />
        {headline.map((h) => (
          <MetricCard key={h.label} label={h.label} value={h.ci.value} decimals={3} icon={FlaskConical} detail={h.ci.ci_low != null ? `95% CI [${fmt(h.ci.ci_low)}, ${fmt(h.ci.ci_high)}]` : undefined} />
        ))}
      </section>

      {tables.map((t) => (
        <Card key={t.path} aria-label={`Results: ${t.path}`} className="p-0">
          <div className="p-5 pb-0">
            <CardHeader title="Results by system" aside={t.path} />
          </div>
          <div className="px-5 pb-5">
            <Table caption={`Results by system (${t.path}); value [95% CI]`}>
              <thead>
                <tr>
                  <Th>System</Th>
                  {t.columns.map((c) => (
                    <Th key={c} numeric>
                      {c}
                    </Th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {t.rows.map((r) => (
                  <tr key={r.name} className="hover:bg-slate-50">
                    <Td mono className="font-medium text-slate-900">{r.name}</Td>
                    {t.columns.map((c) => {
                      const v = r.cells[c]
                      return (
                        <Td key={c} numeric className="whitespace-nowrap">
                          {v == null ? '—' : isCI(v) ? fmtCI(v) : fmt(v)}
                        </Td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </Table>
            {t.cost && (
              <div className="mt-5">
                <SubHeading>Cost and latency (as logged)</SubHeading>
                <Table caption="Cost and latency by system">
                  <thead>
                    <tr>
                      <Th>System</Th>
                      {t.cost.columns.map((c) => (
                        <Th key={c} numeric>
                          {c}
                        </Th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {t.cost.rows.map((r) => (
                      <tr key={r.name}>
                        <Td mono className="font-medium text-slate-900">{r.name}</Td>
                        {t.cost!.columns.map((c) => (
                          <Td key={c} numeric>
                            {fmt(r.cells[c], 2)}
                          </Td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </Table>
              </div>
            )}
          </div>
        </Card>
      ))}

      {deltas.map((g) => (
        <Card key={g.path} aria-labelledby={`deltas-${g.path}`}>
          <CardHeader id={`deltas-${g.path}`} title="Ablations: differences with 95% CIs" aside={g.path} />
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            {Object.entries(g.metrics).map(([metric, rows]) => (
              <div key={metric}>
                <SubHeading>{metric}</SubHeading>
                <ForestPlot metric={metric} rows={rows} />
                <Table caption={`${metric}: difference [95% CI]`} className="mt-2">
                  <thead>
                    <tr>
                      <Th>Comparison</Th>
                      <Th numeric>Difference [95% CI]</Th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.comparison}>
                        <Td mono>{r.comparison}</Td>
                        <Td numeric>{fmtCI(r.ci)}</Td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              </div>
            ))}
          </div>
        </Card>
      ))}

      {curves.length > 0 && (
        <Card aria-labelledby="risk-coverage">
          <CardHeader id="risk-coverage" title="Risk–coverage" aside="selective accuracy" />
          <p className="mb-3 text-xs text-slate-600">Accuracy on the items the agent answers as it abstains on more of them (lower coverage). Points are the logged thresholds.</p>
          <RiskCoverageChart curves={curves} />
          <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-2">
            {curves.slice(0, 2).map((c) => (
              <div key={c.path}>
              <SubHeading>{curveName(c.path)}</SubHeading>
              <Table caption={`Risk-coverage points: ${curveName(c.path)}`}>
                <thead>
                  <tr>
                    <Th numeric>Coverage</Th>
                    <Th numeric>Answered</Th>
                    <Th numeric>Accuracy</Th>
                    <Th numeric>Threshold</Th>
                  </tr>
                </thead>
                <tbody>
                  {c.points.map((p) => (
                    <tr key={p.coverage}>
                      <Td numeric>{fmt(p.coverage, 2)}</Td>
                      <Td numeric>{fmt(p.answered)}</Td>
                      <Td numeric>{fmt(p.accuracy)}</Td>
                      <Td numeric>{fmt(p.threshold)}</Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
              </div>
            ))}
          </div>
        </Card>
      )}

      {!tables.length && !deltas.length && !curves.length && <Empty title="This run has no system table, ablation or curve">Its logged metrics are listed below.</Empty>}

      <details className="rounded border border-line bg-white p-4">
        <summary className="cursor-pointer text-sm font-medium text-slate-800">Logged metrics.json</summary>
        <pre className="mt-3 max-h-[32rem] overflow-auto whitespace-pre font-mono text-micro text-slate-700">{JSON.stringify(run.metrics, null, 2)}</pre>
      </details>
    </div>
  )
}
