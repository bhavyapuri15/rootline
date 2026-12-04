import { CircleCheck, CircleDashed, Loader2, RotateCcw } from 'lucide-react'
import type { StreamedTraceEvent } from '@/api/types'
import { Card, CardHeader } from '@/components/ui/Card'
import { formatMs } from '@/lib/format'

/** Live node-by-node progress from the diagnosis stream (trace events of kind node and retry). */
export function Progress({ events, running }: { events: StreamedTraceEvent[]; running: boolean }) {
  const steps = events.filter((e) => e.kind === 'node' || e.kind === 'retry')
  const calls = events.filter((e) => e.kind === 'tool' || e.kind === 'llm').length
  const last = steps[steps.length - 1]
  return (
    <Card aria-labelledby="progress-title">
      <CardHeader id="progress-title" title="Agent progress" aside={steps.length ? `${steps.length} steps` : undefined} />
      {!steps.length && !running ? (
        <p className="text-xs text-slate-500">Each step of the agent appears here as it finishes.</p>
      ) : (
        <ol className="space-y-3">
          {steps.map((e) => (
            <li key={e.seq} className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-2.5">
                {e.kind === 'retry' ? (
                  <RotateCcw aria-label="retry" className="size-4 text-amber-700" />
                ) : (
                  <CircleCheck aria-label="done" className="size-4 text-teal-700" />
                )}
                <span className="font-mono text-slate-800">{e.kind === 'retry' ? `retry ${String(e.data?.retry ?? '')}` : e.name}</span>
              </div>
              <span className="font-mono text-slate-500">{formatMs(e.latency_ms)}</span>
            </li>
          ))}
          {running && (
            <li className="-mx-2 flex items-center justify-between rounded bg-primary/5 px-2 py-1 text-xs">
              <div className="flex items-center gap-2.5">
                <Loader2 aria-hidden="true" className="size-4 animate-spin text-primary motion-reduce:animate-none" />
                <span className="font-mono font-medium text-primary">{steps.length ? 'next step' : 'starting'}</span>
              </div>
              <span className="font-mono text-primary">running</span>
            </li>
          )}
          {!running && steps.length > 0 && (
            <li className="flex items-center gap-2.5 text-xs text-slate-400">
              <CircleDashed aria-hidden="true" className="size-4" />
              <span className="font-mono">done</span>
            </li>
          )}
        </ol>
      )}
      {calls > 0 && <p className="mt-3 border-t border-slate-100 pt-2 font-mono text-micro text-slate-500">{calls} tool and model calls</p>}
      <p role="status" aria-live="polite" className="sr-only">
        {running ? (last ? `Finished ${last.name}` : 'Diagnosis started') : steps.length ? 'Diagnosis finished' : ''}
      </p>
    </Card>
  )
}
