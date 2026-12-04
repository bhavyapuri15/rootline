/**
 * Approve, edit or reject a report. Only reviewers see the controls (the API enforces the role too).
 * Approve and edit record the confirmed cause and add a trusted incident to the knowledge base; reject
 * discards the report. Every decision is audited by the API.
 */
import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Check, Info, Pencil, X } from 'lucide-react'
import { api, unwrap } from '@/api/client'
import type { IncidentReport, ReviewResult } from '@/api/types'
import { useAuth } from '@/auth/useAuth'
import { Button } from '@/components/ui/Button'
import { TextAreaField, TextField } from '@/components/ui/Field'
import { ErrorState } from '@/components/ui/States'

type Mode = 'idle' | 'edit' | 'reject'

const CAUSE_ID = /^RC-[A-Z]+(?:-[A-Z0-9]+)+$/ // CAUSE_ID_PATTERN in rootline/agent/schema.py

export function ReviewPanel({ report, onReviewed }: { report: IncidentReport; onReviewed: (result: ReviewResult) => void }) {
  const { session, isReviewer } = useAuth()
  const queryClient = useQueryClient()
  const top = report.suggested_causes?.[0]
  const [resolution, setResolution] = useState('')
  const [comment, setComment] = useState('')
  const [mode, setMode] = useState<Mode>('idle')
  const [causeId, setCauseId] = useState(top?.cause_id ?? '')
  const [cause, setCause] = useState(top?.description ?? '')
  const [saved, setSaved] = useState<string | null>(null)

  const review = useMutation({
    mutationFn: async (action: 'approve' | 'edit' | 'reject') => {
      const path = { params: { path: { report_id: report.incident_id } } }
      if (action === 'approve')
        return unwrap(api.POST('/api/v1/reports/{report_id}/approve', { ...path, body: { resolution: resolution.trim(), comment } }))
      if (action === 'edit')
        return unwrap(
          api.POST('/api/v1/reports/{report_id}/edit', {
            ...path,
            body: { resolution: resolution.trim(), comment, confirmed_cause_id: causeId.trim() || null, confirmed_cause: cause.trim() || null },
          }),
        )
      return unwrap(api.POST('/api/v1/reports/{report_id}/reject', { ...path, body: { comment: comment.trim() } }))
    },
    onSuccess: (result) => {
      let msg = `Saved: the report is now ${result.report.status}.`
      if (result.incident) msg += ` Trusted incident ${result.incident.incident_id} was added to the knowledge base.`
      setSaved(msg)
      setMode('idle')
      for (const key of ['incidents', 'reports', 'report', 'runs', 'run', 'audit']) {
        void queryClient.invalidateQueries({ queryKey: [key] })
      }
      onReviewed(result)
    },
  })

  const reviewable = report.status === 'SUGGESTED' || report.status === 'ABSTAINED'

  return (
    <section aria-labelledby="your-review" className="mt-auto border-t border-line pt-4">
      <h3 id="your-review" className="mb-2 text-micro font-semibold uppercase tracking-wider text-slate-500">
        Your review
      </h3>
      {saved && (
        <p role="status" className="mb-3 rounded border border-teal-200 bg-teal-50 px-3 py-2 text-xs text-teal-900">
          {saved}
        </p>
      )}
      {!reviewable ? (
        !saved && <p className="text-xs text-slate-600">This report has been reviewed.</p>
      ) : !isReviewer ? (
        <p className="flex items-start gap-2 rounded border border-line bg-slate-50 px-3 py-2 text-xs text-slate-700">
          <Info aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-slate-500" />
          Waiting for a reviewer: only users with the reviewer role can approve, edit or reject a report.
        </p>
      ) : (
        <div className="space-y-3">
          <p className="text-xs text-slate-500">
            Reviewing as <span className="font-mono text-slate-800">{session?.username}</span>. Approve or edit to record the confirmed cause (the incident then becomes
            trusted evidence for future diagnoses); reject to discard it.
          </p>
          <TextAreaField label={mode === 'reject' ? 'Resolution (not needed to reject)' : 'Resolution (required to approve or edit)'} rows={2} value={resolution} onChange={(e) => setResolution(e.target.value)} maxLength={4000} />
          <TextField label={mode === 'reject' ? 'Reason for rejecting (required)' : 'Comment (optional)'} value={comment} onChange={(e) => setComment(e.target.value)} maxLength={4000} required={mode === 'reject'} />

          {mode === 'edit' && (
            <fieldset className="space-y-3 rounded border border-line p-3">
              <legend className="px-1 text-xs font-medium text-slate-700">Confirmed cause</legend>
              <TextField label="Cause ID (optional)" mono value={causeId} onChange={(e) => setCauseId(e.target.value.toUpperCase())} placeholder="e.g. RC-SPN-DRAWBAR-SPRING" hint="Format RC-AREA-NAME; leave empty to describe a new cause." />
              <TextAreaField label="Cause description" rows={2} value={cause} onChange={(e) => setCause(e.target.value)} maxLength={1000} />
              <div className="flex gap-2">
                <Button size="sm" disabled={review.isPending || !resolution.trim() || (!cause.trim() && !causeId.trim()) || (!!causeId.trim() && !CAUSE_ID.test(causeId.trim()))} onClick={() => review.mutate('edit')}>
                  Save edited cause
                </Button>
                <Button size="sm" variant="secondary" onClick={() => setMode('idle')}>
                  Cancel
                </Button>
              </div>
            </fieldset>
          )}

          {mode === 'reject' && (
            <div className="flex gap-2">
              <Button size="sm" variant="danger" disabled={review.isPending || !comment.trim()} onClick={() => review.mutate('reject')}>
                Confirm reject
              </Button>
              <Button size="sm" variant="secondary" onClick={() => setMode('idle')}>
                Cancel
              </Button>
            </div>
          )}

          {mode === 'idle' && (
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="approve" size="sm" className="flex-1" disabled={review.isPending || !top || !resolution.trim()} onClick={() => review.mutate('approve')} title={top ? `Confirm ${top.cause_id ?? 'the top suggestion'}` : 'No suggestion to approve: use Edit'}>
                <Check aria-hidden="true" className="size-4" /> Approve
              </Button>
              <Button variant="secondary" size="sm" className="flex-1" disabled={review.isPending} onClick={() => setMode('edit')}>
                <Pencil aria-hidden="true" className="size-4" /> Edit
              </Button>
              <Button variant="danger" size="sm" className="flex-1" disabled={review.isPending} onClick={() => setMode('reject')}>
                <X aria-hidden="true" className="size-4" /> Reject
              </Button>
            </div>
          )}
          {!top && mode === 'idle' && <p className="text-xs text-slate-500">There is no suggestion to approve. Use Edit to record the cause you found.</p>}
          {review.isError && <ErrorState title="Not saved" error={review.error} />}
        </div>
      )}
    </section>
  )
}
