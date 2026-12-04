import type { DiagnoseResult, IncidentReport, StreamedTraceEvent } from '@/api/types'

export function report(over: Partial<IncidentReport> = {}): IncidentReport {
  return {
    incident_id: 'RPT-0001',
    run_id: 'RUN-0001',
    machine_id: 'CNC-SP-03',
    error_code: 'E-SPN-115',
    description: 'Tool slipped in the spindle.',
    symptoms: ['drawbar force gauge reads 15 kN'],
    suggested_causes: [
      {
        cause_id: 'RC-SPN-DRAWBAR-SPRING',
        description: 'Fatigue of the disc spring stack',
        citations: [
          { chunk_id: 'MAN-SPN#3.3', source: 'MAN-SPN', section: '3.3' },
          { chunk_id: 'INC-0007', source: 'INC-0007' },
        ],
        confidence: 0.82,
        supported: true,
        support_notes: '',
      },
      {
        cause_id: 'RC-PNE-REGULATOR-DRIFT',
        description: 'Air regulator drift',
        citations: [{ chunk_id: 'INC-0008', source: 'INC-0008' }],
        confidence: 0.41,
        supported: true,
        support_notes: '',
      },
    ],
    troubleshooting_steps: [{ step: 'Measure the clamp force with the gauge.', citations: [{ chunk_id: 'MAN-SPN#3.3', source: 'MAN-SPN', section: '3.3' }] }],
    evidence_sufficiency: 'SUFFICIENT',
    status: 'SUGGESTED',
    abstention_reason: null,
    warnings: [],
    synthetic_data: true,
    ...over,
  }
}

export function result(over: Partial<DiagnoseResult> = {}): DiagnoseResult {
  return {
    run_id: 'RUN-0001',
    outcome: 'REPORT',
    follow_up_questions: [],
    follow_up_fields: [],
    report: report(),
    retries: 0,
    latency_ms: 31131,
    awaiting_approval: true,
    usage: { llm_calls: 5, cached_calls: 0, failed_calls: 0, prompt_tokens: 5188, completion_tokens: 653, cost_usd: 0 },
    synthetic_data: true,
    ...over,
  }
}

let seq = 0
export function ev(kind: string, name: string, latency_ms = 10, data: Record<string, unknown> = {}): StreamedTraceEvent {
  seq += 1
  return { run_id: 'RUN-0001', seq, ts: new Date(Date.UTC(2026, 11, 4, 19, 1, 0) + seq * 1000).toISOString(), kind, name, latency_ms, data }
}
