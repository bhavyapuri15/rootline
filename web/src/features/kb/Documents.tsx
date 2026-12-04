import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api, unwrap } from '@/api/client'
import { SelectField } from '@/components/ui/Field'
import { Empty, ErrorState, Loading } from '@/components/ui/States'
import { Table, Td, Th } from '@/components/ui/Table'
import { formatDate } from '@/lib/format'

const TYPES = ['', 'manual', 'bulletin', 'upload'] as const

export function Documents() {
  const [docType, setDocType] = useState('')
  const q = useQuery({
    queryKey: ['documents', docType],
    queryFn: () => unwrap(api.GET('/api/v1/documents', { params: { query: { doc_type: docType || undefined, limit: 500 } } })),
  })
  return (
    <div className="space-y-4">
      <div className="w-56">
        <SelectField label="Document type" value={docType} onChange={(e) => setDocType(e.target.value)}>
          {TYPES.map((t) => (
            <option key={t} value={t}>
              {t || 'any'}
            </option>
          ))}
        </SelectField>
      </div>
      {q.isPending && <Loading label="Loading documents…" />}
      {q.isError && <ErrorState title="Could not load documents" error={q.error} onRetry={() => q.refetch()} />}
      {q.data && !q.data.length && <Empty title="No documents of this type" />}
      {q.data && q.data.length > 0 && (
        <Table caption="Documents and uploads">
          <thead>
            <tr>
              <Th>Document</Th>
              <Th>Type</Th>
              <Th>Title</Th>
              <Th>Rev.</Th>
              <Th numeric>Chunks</Th>
              <Th>In KB</Th>
              <Th>Provenance</Th>
              <Th>SHA-256</Th>
              <Th>Added</Th>
            </tr>
          </thead>
          <tbody>
            {q.data.map((d) => (
              <tr key={d.id} className="hover:bg-slate-50">
                <Td mono className="font-medium text-slate-900">{d.doc_id ?? d.name}</Td>
                <Td mono>{d.doc_type ?? '—'}</Td>
                <Td className="max-w-[18rem] truncate" title={d.title ?? ''}>{d.title ?? d.name}</Td>
                <Td mono>{d.revision ?? '—'}</Td>
                <Td numeric>{d.chunk_ids?.length ?? 0}</Td>
                <Td>{d.in_knowledge_base ? 'yes' : <span className="text-slate-500">no (untrusted upload)</span>}</Td>
                <Td mono>{d.provenance ?? '—'}</Td>
                <Td mono className="text-slate-500" title={d.sha256 ?? ''}>{d.sha256 ? d.sha256.slice(0, 12) : '—'}</Td>
                <Td mono className="whitespace-nowrap">{formatDate(d.created_at)}</Td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </div>
  )
}
