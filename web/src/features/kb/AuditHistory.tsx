import { useQuery } from '@tanstack/react-query'
import { api, unwrap } from '@/api/client'
import { useAuth } from '@/auth/useAuth'
import { Empty, ErrorState, Loading } from '@/components/ui/States'
import { Table, Td, Th } from '@/components/ui/Table'
import { formatDate } from '@/lib/format'

/** Audit entries for one entity (or the latest overall). Reviewers only: the API refuses engineers. */
export function AuditHistory({ entityId, limit = 50 }: { entityId?: string; limit?: number }) {
  const { isReviewer } = useAuth()
  const q = useQuery({
    queryKey: ['audit', entityId ?? null, limit],
    enabled: isReviewer,
    queryFn: () => unwrap(api.GET('/api/v1/audit', { params: { query: { entity_id: entityId, limit } } })),
  })
  if (!isReviewer) return <p className="text-xs text-slate-500">The audit history is visible to reviewers.</p>
  if (q.isPending) return <Loading label="Loading the audit history…" />
  if (q.isError) return <ErrorState title="Could not load the audit history" error={q.error} onRetry={() => q.refetch()} />
  if (!q.data.length) return <Empty title="No audit entries" />
  return (
    <Table caption={entityId ? `Audit history of ${entityId}` : 'Latest audit entries'}>
      <thead>
        <tr>
          <Th>Time</Th>
          <Th>Actor</Th>
          <Th>Action</Th>
          {!entityId && <Th>Entity</Th>}
          <Th>Provenance</Th>
          <Th>Details</Th>
        </tr>
      </thead>
      <tbody>
        {q.data.map((a) => (
          <tr key={a.id}>
            <Td mono className="whitespace-nowrap">{formatDate(a.ts)}</Td>
            <Td mono>{a.actor}</Td>
            <Td mono>{a.action}</Td>
            {!entityId && (
              <Td mono>
                {a.entity_type}:{a.entity_id}
              </Td>
            )}
            <Td mono>{a.provenance ?? '—'}</Td>
            <Td className="max-w-[24rem] truncate font-mono text-micro text-slate-500" title={a.details ? JSON.stringify(a.details) : ''}>
              {a.details ? JSON.stringify(a.details) : '—'}
            </Td>
          </tr>
        ))}
      </tbody>
    </Table>
  )
}
