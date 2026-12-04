import { describe, expect, it } from 'vitest'
import type { TraceEvent } from '@/api/types'
import { buildTimeline, retrievedIds } from './timeline'

const T0 = Date.UTC(2026, 11, 4, 19, 1, 0)
const e = (seq: number, kind: string, name: string, endMs: number, latency_ms: number, data = {}): TraceEvent => ({ seq, kind, name, latency_ms, data, ts: new Date(T0 + endMs).toISOString() })

// the shape of a stored run: calls are logged before the node that made them
const TRACE = [
  e(1, 'decision', 'start', 0, 0),
  e(2, 'node', 'parse_incident', 1, 1),
  e(3, 'tool', 'hybrid.search', 3000, 2900, { retrieved_ids: ['MAN-SPN#3.3', 'INC-0007'] }),
  e(4, 'node', 'retrieve', 3100, 3000, { retrieved_ids: ['MAN-SPN#3.3', 'INC-0007'] }),
  e(5, 'retry', 'retry', 3200, 0, { retry: 1 }),
  e(6, 'llm', 'diagnoser.llm', 9000, 5000),
  e(7, 'verify', 'citation_check', 9001, 0, { ok: true }),
  e(8, 'node', 'generate_diagnosis', 9002, 5800),
  e(9, 'decision', 'awaiting_approval', 9003, 0),
  e(10, 'decision', 'end', 9004, 9004),
]

describe('buildTimeline', () => {
  it('nests calls under the node that made them, with offsets from the run start', () => {
    const t = buildTimeline(TRACE)
    expect(t.rows.map((r) => r.event.name)).toEqual(['parse_incident', 'retrieve', 'retry', 'generate_diagnosis', 'awaiting_approval'])
    expect(t.rows[1].children.map((c) => c.event.name)).toEqual(['hybrid.search'])
    expect(t.rows[3].children.map((c) => c.event.name)).toEqual(['diagnoser.llm', 'citation_check'])
    expect(t.rows[1].start).toBe(100)
    expect(t.rows[1].end).toBe(3100)
    expect(t.rows[1].children[0].start).toBe(100)
    expect(t.totalMs).toBe(9004) // the run's logged end-to-end latency
    expect(t).toMatchObject({ nodes: 3, calls: 2, retries: 1 })
  })

  it('handles an empty trace', () => {
    expect(buildTimeline([])).toMatchObject({ rows: [], totalMs: 0, nodes: 0 })
  })

  it('reads retrieved ids', () => {
    expect(retrievedIds(TRACE[2])).toEqual(['MAN-SPN#3.3', 'INC-0007'])
    expect(retrievedIds(TRACE[1])).toEqual([])
  })
})
