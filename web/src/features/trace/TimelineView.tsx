import { useState } from 'react'
import { ChevronDown, ChevronRight, CircleAlert, CircleCheck, CornerDownRight, Flag, RotateCcw } from 'lucide-react'
import type { TraceEvent } from '@/api/types'
import { CitationChip } from '@/components/citations/CitationDrawer'
import { formatMs } from '@/lib/format'
import { cn } from '@/lib/utils'
import { retrievedIds, type Timeline, type TimelineRow } from './timeline'

function pct(v: number, total: number) {
  return total > 0 ? Math.min(100, (v / total) * 100) : 0
}

function Bar({ row, total, child }: { row: TimelineRow; total: number; child?: boolean }) {
  const left = pct(row.start, total)
  const width = Math.max(0.5, pct(row.end - row.start, total))
  const kind = row.event.kind
  return (
    <div className={cn('relative w-full overflow-hidden rounded-sm bg-slate-100', child ? 'h-1.5' : 'h-2')} aria-hidden="true">
      <div
        className={cn('absolute h-full rounded-sm', kind === 'retry' ? 'bg-amber-500' : kind === 'decision' ? 'bg-slate-400' : child ? 'bg-primary/70' : 'bg-teal-600')}
        style={{ left: `${left}%`, width: `${Math.min(width, 100 - left)}%` }}
      />
    </div>
  )
}

function failed(e: TraceEvent): boolean {
  const d = e.data as Record<string, unknown>
  return d?.ok === false || d?.supported === false || d?.verified === false || e.name === 'error'
}

function StepIcon({ e }: { e: TraceEvent }) {
  if (e.kind === 'retry') return <RotateCcw aria-label="retry" className="size-4 shrink-0 text-amber-700" />
  if (e.kind === 'decision') return <Flag aria-label="decision" className="size-4 shrink-0 text-slate-500" />
  if (failed(e)) return <CircleAlert aria-label="check failed" className="size-4 shrink-0 text-red-700" />
  return <CircleCheck aria-label="completed" className="size-4 shrink-0 text-teal-700" />
}

/** Event data as label/value pairs. The values include model and document text: shown as plain text. */
function Details({ e }: { e: TraceEvent }) {
  const ids = retrievedIds(e)
  const entries = Object.entries(e.data ?? {}).filter(([k]) => k !== 'retrieved_ids')
  return (
    <div className="space-y-2 border-t border-slate-100 bg-white px-4 py-2.5 pl-10">
      {ids.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-micro font-medium text-slate-500">Retrieved:</span>
          {ids.map((id) => (
            <CitationChip key={id} chunkId={id} />
          ))}
        </div>
      )}
      {entries.length > 0 && (
        <dl className="grid grid-cols-[9rem_1fr] gap-x-3 gap-y-1 text-micro">
          {entries.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="font-mono text-slate-500">{k}</dt>
              <dd className="max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-slate-800">{typeof v === 'string' ? v : JSON.stringify(v, null, 1)}</dd>
            </div>
          ))}
        </dl>
      )}
      {!ids.length && !entries.length && <p className="text-micro text-slate-500">No details recorded.</p>}
    </div>
  )
}

function Row({ row, total, child }: { row: TimelineRow; total: number; child?: boolean }) {
  const [open, setOpen] = useState(false)
  const e = row.event
  const name = child || e.kind !== 'node' ? `${e.kind}:${e.name}` : e.name
  return (
    <>
      <div className={cn('grid h-row grid-cols-12 items-center gap-2 px-4 hover:bg-slate-50', child && 'border-t border-slate-100')}>
        <div className={cn('col-span-2 font-mono tabular-nums sm:col-span-1', child ? 'pl-2 text-slate-400' : 'text-slate-500')}>+{(row.start / 1000).toFixed(2)}s</div>
        <div className={cn('col-span-5 flex min-w-0 items-center gap-2', child && 'pl-5')}>
          <button
            type="button"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            aria-label={`${open ? 'Hide' : 'Show'} details of ${name}`}
            className="rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
          >
            {open ? <ChevronDown aria-hidden="true" className="size-3.5" /> : <ChevronRight aria-hidden="true" className="size-3.5" />}
          </button>
          {child ? <CornerDownRight aria-hidden="true" className="size-3.5 shrink-0 text-slate-400" /> : <StepIcon e={e} />}
          {child && failed(e) && <CircleAlert aria-label="check failed" className="size-3.5 shrink-0 text-red-700" />}
          <span className={cn('truncate font-mono', child ? 'text-slate-700' : 'font-medium text-slate-900')}>{name}</span>
        </div>
        <div className="col-span-3 flex items-center sm:col-span-4">
          <Bar row={row} total={total} child={child} />
        </div>
        <div className={cn('col-span-2 text-right font-mono tabular-nums', child ? 'text-slate-600' : 'text-slate-700')}>{formatMs(e.latency_ms)}</div>
      </div>
      {open && <Details e={e} />}
    </>
  )
}

export function TimelineView({ timeline }: { timeline: Timeline }) {
  return (
    <section aria-labelledby="timeline-title" className="rounded border border-line bg-white lg:col-span-8">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <h2 id="timeline-title" className="text-sm font-semibold text-slate-900">
          Execution timeline
        </h2>
        <span className="font-mono text-xs text-slate-500">
          {timeline.nodes} nodes · {timeline.calls} tool and model calls
        </span>
      </div>
      <div className="grid grid-cols-12 gap-2 border-b border-line bg-slate-50 px-4 py-2 text-micro font-semibold uppercase tracking-wider text-slate-500" aria-hidden="true">
        <div className="col-span-2 sm:col-span-1">Offset</div>
        <div className="col-span-5">Step / call</div>
        <div className="col-span-3 sm:col-span-4">Latency</div>
        <div className="col-span-2 text-right">Duration</div>
      </div>
      <div className="divide-y divide-line text-xs">
        {timeline.rows.map((r) => (
          <div key={r.event.seq} className={r.children.length ? 'bg-slate-50/40' : undefined}>
            <Row row={r} total={timeline.totalMs} />
            {r.children.map((c) => (
              <Row key={c.event.seq} row={c} total={timeline.totalMs} child />
            ))}
          </div>
        ))}
      </div>
    </section>
  )
}
