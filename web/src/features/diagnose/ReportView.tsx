/**
 * The incident report: status, confidence, ranked causes with clickable citations, recommended checks
 * and, when the agent abstains, why. All text comes from the model, documents or users and is rendered
 * as plain text (React escapes it; no HTML or markdown is interpreted, C8).
 */
import { CircleAlert, PauseCircle, TriangleAlert } from 'lucide-react'
import type { IncidentReport } from '@/api/types'
import { CitationChip } from '@/components/citations/CitationDrawer'
import { StatusBadge, SyntheticBadge } from '@/components/ui/Badge'
import { SubHeading } from '@/components/ui/Card'
import { formatNum } from '@/lib/format'
import { reportConfidence } from './confidence'
import { cn } from '@/lib/utils'

export function ConfidenceMeter({ value, label }: { value: number; label: string }) {
  const pct = Math.round(Math.min(1, Math.max(0, value)) * 100)
  return (
    <div className="flex items-center gap-2.5">
      <span className="text-xs text-slate-500">{label}</span>
      <div role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={1} aria-valuenow={value} aria-valuetext={value.toFixed(2)} className="h-2 w-24 overflow-hidden rounded-full border border-line bg-slate-100">
        <div className="h-full rounded-full bg-primary" style={{ width: `${pct}%` }} />
      </div>
      <span className="font-mono text-xs font-semibold text-slate-900">{value.toFixed(2)}</span>
    </div>
  )
}

export function ReportView({ report }: { report: IncidentReport }) {
  const confidence = reportConfidence(report)
  const causes = report.suggested_causes ?? []
  const steps = report.troubleshooting_steps ?? []
  const abstained = report.status === 'ABSTAINED'
  return (
    <div>
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-900">Report</h2>
          <StatusBadge status={report.status} />
          <SyntheticBadge className="text-micro" />
        </div>
        {confidence && <ConfidenceMeter {...confidence} />}
      </div>

      <dl className="mb-5 grid grid-cols-[6.5rem_1fr] gap-x-3 gap-y-1 text-xs">
        <dt className="text-slate-500">Report</dt>
        <dd className="font-mono text-slate-900">{report.incident_id}</dd>
        <dt className="text-slate-500">Machine · code</dt>
        <dd className="font-mono text-slate-900">
          {report.machine_id} · {report.error_code}
        </dd>
        <dt className="text-slate-500">Evidence</dt>
        <dd className="font-mono text-slate-900">{report.evidence_sufficiency}</dd>
      </dl>

      {abstained && (
        <div role="status" className="mb-5 flex items-start gap-2.5 rounded border border-amber-200 bg-amber-50 px-3.5 py-3 text-xs text-amber-900">
          <PauseCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-amber-700" />
          <div>
            <p className="font-semibold">The agent abstained — escalate to an engineer</p>
            <p className="mt-0.5">{report.abstention_reason || 'The evidence was not sufficient for a supported diagnosis.'}</p>
            <p className="mt-1 text-amber-800">Inspect the machine and record the cause you find; any causes below are unconfirmed leads only.</p>
          </div>
        </div>
      )}

      {(report.warnings?.length ?? 0) > 0 && (
        <ul className="mb-5 space-y-1.5" aria-label="Warnings">
          {report.warnings!.map((w, i) => (
            <li key={i} className="flex items-start gap-2 rounded border border-amber-200 bg-amber-50/60 px-3 py-2 text-xs text-amber-900">
              <TriangleAlert aria-hidden="true" className="mt-0.5 size-3.5 shrink-0 text-amber-700" />
              {w}
            </li>
          ))}
        </ul>
      )}

      <section aria-labelledby="causes-title" className="mb-6">
        <SubHeading id="causes-title">Ranked suggested causes</SubHeading>
        {causes.length === 0 ? (
          <p className="text-xs text-slate-500">No cause is suggested.</p>
        ) : (
          <ol className="space-y-3">
            {causes.map((c, i) => (
              <li key={`${c.cause_id ?? 'cause'}-${i}`} className={cn('rounded border border-line p-3.5', i === 0 ? 'bg-slate-50/50' : 'bg-white')}>
                <div className="mb-1.5 flex items-start justify-between gap-2">
                  <h4 className="text-sm font-semibold text-slate-900">
                    {i + 1}. {c.description}
                  </h4>
                  <span className={cn('shrink-0 font-mono text-xs font-semibold', i === 0 ? 'text-primary' : 'text-slate-600')} title="model confidence">
                    {formatNum(c.confidence, 2)}
                  </span>
                </div>
                <div className="mb-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-600">
                  {c.cause_id && <span className="font-mono">{c.cause_id}</span>}
                  {c.supported === false && (
                    <span className="inline-flex items-center gap-1 text-red-700">
                      <CircleAlert aria-hidden="true" className="size-3.5" /> not supported by the cited evidence
                    </span>
                  )}
                  {c.support_notes && <span>{c.support_notes}</span>}
                </div>
                <div className="flex flex-wrap gap-1.5" aria-label="Citations">
                  {c.citations.map((cit) => (
                    <CitationChip key={cit.chunk_id} citation={cit} />
                  ))}
                </div>
              </li>
            ))}
          </ol>
        )}
      </section>

      {steps.length > 0 && (
        <section aria-labelledby="checks-title" className="mb-6">
          <SubHeading id="checks-title">Recommended checks</SubHeading>
          <ol className="list-inside list-decimal space-y-2 text-xs text-slate-700">
            {steps.map((s, i) => (
              <li key={i} className="leading-relaxed">
                {s.step}{' '}
                {(s.citations ?? []).map((cit) => (
                  <span key={cit.chunk_id} className="ml-1 inline-block">
                    <CitationChip citation={cit} />
                  </span>
                ))}
              </li>
            ))}
          </ol>
          <p className="mt-2 text-xs text-slate-500">Suggestions for a qualified engineer to check; Rootline never executes machine commands.</p>
        </section>
      )}

      {report.log_analysis && (
        <section aria-labelledby="logs-title" className="mb-6">
          <SubHeading id="logs-title">Log analysis</SubHeading>
          <p className="text-xs text-slate-700">
            <span className={cn('font-semibold', report.log_analysis.anomalous ? 'text-amber-800' : 'text-teal-800')}>
              {report.log_analysis.anomalous ? 'Anomalous' : 'Not anomalous'}
            </span>{' '}
            · score <span className="font-mono">{formatNum(report.log_analysis.score)}</span> (threshold{' '}
            <span className="font-mono">{formatNum(report.log_analysis.threshold)}</span>) · {report.log_analysis.lines_analysed} lines ·{' '}
            <span className="font-mono">{report.log_analysis.model}</span>
          </p>
          {report.log_analysis.note && <p className="mt-1 text-xs text-slate-500">{report.log_analysis.note}</p>}
        </section>
      )}

      {(report.confirmed_cause_id || report.confirmed_cause || report.human_resolution) && (
        <section aria-labelledby="review-title" className="mb-2 rounded border border-teal-200 bg-teal-50/50 p-3 text-xs text-slate-800">
          <SubHeading id="review-title">Reviewer decision</SubHeading>
          <dl className="grid grid-cols-[6.5rem_1fr] gap-x-3 gap-y-1">
            {report.confirmed_cause_id && (
              <>
                <dt className="text-slate-500">Confirmed cause</dt>
                <dd className="font-mono">{report.confirmed_cause_id}</dd>
              </>
            )}
            {report.confirmed_cause && (
              <>
                <dt className="text-slate-500">Description</dt>
                <dd>{report.confirmed_cause}</dd>
              </>
            )}
            {report.human_resolution && (
              <>
                <dt className="text-slate-500">Resolution</dt>
                <dd>{report.human_resolution}</dd>
              </>
            )}
            {report.reviewed_by && (
              <>
                <dt className="text-slate-500">Reviewed by</dt>
                <dd className="font-mono">{report.reviewed_by}</dd>
              </>
            )}
          </dl>
        </section>
      )}
    </div>
  )
}
