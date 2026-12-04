import { useState } from 'react'
import { Link } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { api, unwrap } from '@/api/client'
import type { ReportStatus } from '@/api/types'
import { StatusBadge } from '@/components/ui/Badge'
import { SelectField } from '@/components/ui/Field'
import { Empty, ErrorState, Loading } from '@/components/ui/States'
import { Table, Td, Th } from '@/components/ui/Table'
import { formatDate } from '@/lib/format'

const STATUSES: ('' | ReportStatus)[] = ['', 'SUGGESTED', 'ABSTAINED', 'CONFIRMED', 'REJECTED']

/** Reports by status: reviewers find the ones waiting for a decision here. */
export function Reports() {
  const [status, setStatus] = useState<'' | ReportStatus>('SUGGESTED')
  const q = useQuery({
    queryKey: ['reports', status],
    queryFn: () => unwrap(api.GET('/api/v1/reports', { params: { query: { status: status || undefined, limit: 200 } } })),
  })
  return (
    <div className="space-y-4">
      <div className="w-56">
        <SelectField label="Status" value={status} onChange={(e) => setStatus(e.target.value as '' | ReportStatus)}>
          {STATUSES.map((s) => (
            <option key={s} value={s}>
              {s || 'any'}
            </option>
          ))}
        </SelectField>
      </div>
      {q.isPending && <Loading label="Loading reports…" />}
      {q.isError && <ErrorState title="Could not load reports" error={q.error} onRetry={() => q.refetch()} />}
      {q.data && !q.data.length && <Empty title="No reports with this status" />}
      {q.data && q.data.length > 0 && (
        <Table caption="Incident reports">
          <thead>
            <tr>
              <Th>Report</Th>
              <Th>Status</Th>
              <Th>Machine · code</Th>
              <Th>Top suggestion</Th>
              <Th>Reviewed by</Th>
              <Th>Created</Th>
            </tr>
          </thead>
          <tbody>
            {q.data.map((r) => (
              <tr key={r.incident_id} className="hover:bg-slate-50">
                <Td>
                  <Link to={`/diagnose?report=${encodeURIComponent(r.incident_id)}`} className="whitespace-nowrap font-mono font-medium text-primary hover:underline">
                    {r.incident_id}
                  </Link>
                </Td>
                <Td>
                  <StatusBadge status={r.status} />
                </Td>
                <Td mono>
                  {r.machine_id} · {r.error_code}
                </Td>
                <Td mono>{r.confirmed_cause_id ?? r.suggested_causes?.[0]?.cause_id ?? '—'}</Td>
                <Td mono>{r.reviewed_by ?? '—'}</Td>
                <Td mono className="whitespace-nowrap">{formatDate(r.timestamp)}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </div>
  )
}
