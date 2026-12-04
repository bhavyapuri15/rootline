/** Names for the generated OpenAPI types (schema.d.ts is generated: `npm run gen:api`). */
import type { components } from './schema'

type S = components['schemas']

export type Role = S['Me']['role']
export type TokenResponse = S['TokenResponse']
export type DiagnoseResult = S['DiagnoseResult']
export type IncidentReport = S['IncidentReport']
export type SuggestedCause = S['SuggestedCause']
export type Citation = S['Citation']
export type ReportStatus = IncidentReport['status']
export type ReviewResult = S['ReviewResult']
export type TraceEvent = S['TraceEventOut']
export type RunSummary = S['RunSummary']
export type RunDetail = S['RunDetail']
export type Incident = S['IncidentOut']
export type KbDocument = S['DocumentOut']
export type SearchHit = S['SearchHit']
export type Chunk = S['ChunkOut']
export type AuditEntry = S['AuditEntry']
export type Feedback = S['FeedbackOut']
export type EvalRunSummary = S['EvalRunSummary']
export type EvalRun = S['EvalRun']

/** The incident form (IncidentInput fields). */
export interface IncidentDraft {
  machine_id: string
  error_code: string
  description: string
  symptoms: string[]
  log_excerpt: string
}

export type FollowUpField = DiagnoseResult['follow_up_fields'] extends (infer F)[] | undefined ? F : never

/** A trace event as streamed by POST /diagnose/stream (carries its run id). */
export type StreamedTraceEvent = TraceEvent & { run_id: string }
