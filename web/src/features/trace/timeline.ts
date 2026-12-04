/**
 * Turn a run's trace events into timeline rows. Events are logged when a step finishes, with its
 * latency, so a step started at `ts - latency_ms`. Tool calls, model calls and checks are logged before
 * the node that made them, so each one is nested under the next node event.
 */
import type { TraceEvent } from '@/api/types'

export interface TimelineRow {
  event: TraceEvent
  /** ms from the start of the run */
  start: number
  end: number
  children: TimelineRow[]
}

export interface Timeline {
  rows: TimelineRow[]
  totalMs: number
  nodes: number
  calls: number
  retries: number
}

const CHILD = new Set(['tool', 'llm', 'verify'])
const HIDDEN_DECISIONS = new Set(['start', 'end'])

export function buildTimeline(trace: TraceEvent[]): Timeline {
  const events = [...trace].sort((a, b) => a.seq - b.seq)
  const t = (e: TraceEvent) => Date.parse(e.ts)
  const t0 = events.length ? Math.min(...events.map((e) => t(e) - (e.latency_ms ?? 0))) : 0
  const row = (e: TraceEvent): TimelineRow => ({ event: e, start: Math.max(0, t(e) - t0 - e.latency_ms), end: Math.max(0, t(e) - t0), children: [] })

  const rows: TimelineRow[] = []
  let pending: TimelineRow[] = []
  for (const e of events) {
    if (CHILD.has(e.kind)) pending.push(row(e))
    else if (e.kind === 'node') {
      rows.push({ ...row(e), children: pending })
      pending = []
    } else if (e.kind === 'retry' || (e.kind === 'decision' && !HIDDEN_DECISIONS.has(e.name))) rows.push(row(e))
  }
  rows.push(...pending) // calls after the last node (none in a normal run)

  const end = events.find((e) => e.kind === 'decision' && e.name === 'end')
  const totalMs = end ? end.latency_ms : Math.max(0, ...rows.map((r) => r.end))
  return {
    rows,
    totalMs,
    nodes: events.filter((e) => e.kind === 'node').length,
    calls: events.filter((e) => e.kind === 'tool' || e.kind === 'llm').length,
    retries: events.filter((e) => e.kind === 'retry').length,
  }
}

/** IDs of retrieved chunks named in an event's data (retrieve nodes and search tools). */
export function retrievedIds(e: TraceEvent): string[] {
  const ids = (e.data as { retrieved_ids?: unknown })?.retrieved_ids
  return Array.isArray(ids) ? ids.filter((x): x is string => typeof x === 'string') : []
}
