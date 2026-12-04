import { useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ShieldCheck, X } from 'lucide-react'
import { api, unwrap } from '@/api/client'
import type { Incident } from '@/api/types'
import { CitationChip } from '@/components/citations/CitationDrawer'
import { SyntheticBadge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Card, CardHeader, SubHeading } from '@/components/ui/Card'
import { SelectField, TextField } from '@/components/ui/Field'
import { Empty, ErrorState, Loading } from '@/components/ui/States'
import { Table, Td, Th } from '@/components/ui/Table'
import { formatDate } from '@/lib/format'
import { AuditHistory } from './AuditHistory'

interface Filters {
  q: string
  machine_id: string
  error_code: string
  root_cause_id: string
  category: string
  trusted: '' | 'true' | 'false'
}

const PAGE = 25

const NONE: Filters = { q: '', machine_id: '', error_code: '', root_cause_id: '', category: '', trusted: '' }

export function Incidents() {
  const [form, setForm] = useState<Filters>(NONE)
  const [filters, setFilters] = useState<Filters>(NONE)
  const [selected, setSelected] = useState<Incident | null>(null)
  const [shown, setShown] = useState(PAGE)
  const query = Object.fromEntries(
    Object.entries(filters)
      .filter(([, v]) => v !== '')
      .map(([k, v]) => [k, k === 'trusted' ? v === 'true' : v.trim()]),
  )
  const q = useQuery({
    queryKey: ['incidents', query],
    queryFn: () => unwrap(api.GET('/api/v1/incidents', { params: { query: { ...query, limit: 500 } } })),
  })

  function apply(e: FormEvent) {
    e.preventDefault()
    setFilters(form)
    setShown(PAGE)
  }

  return (
    <div className="space-y-4">
      <form onSubmit={apply} className="grid grid-cols-2 items-end gap-3 rounded border border-line bg-white p-4 md:grid-cols-4 lg:grid-cols-7" aria-label="Filter incidents">
        <div className="col-span-2">
          <TextField label="Search text" type="search" value={form.q} onChange={(e) => setForm({ ...form, q: e.target.value })} placeholder="symptom, cause, resolution" />
        </div>
        <TextField label="Machine" mono value={form.machine_id} onChange={(e) => setForm({ ...form, machine_id: e.target.value })} />
        <TextField label="Error code" mono value={form.error_code} onChange={(e) => setForm({ ...form, error_code: e.target.value })} />
        <TextField label="Root cause" mono value={form.root_cause_id} onChange={(e) => setForm({ ...form, root_cause_id: e.target.value })} />
        <TextField label="Category" mono value={form.category} onChange={(e) => setForm({ ...form, category: e.target.value })} placeholder="e.g. HYD" />
        <SelectField label="Trusted" value={form.trusted} onChange={(e) => setForm({ ...form, trusted: e.target.value as Filters['trusted'] })}>
          <option value="">any</option>
          <option value="true">trusted</option>
          <option value="false">untrusted</option>
        </SelectField>
        <div className="col-span-2 flex gap-2 md:col-span-4 lg:col-span-7">
          <Button type="submit" size="sm">
            Apply filters
          </Button>
          <Button size="sm" variant="secondary" onClick={() => {
            setForm(NONE)
            setFilters(NONE)
          }}>
            Clear
          </Button>
        </div>
      </form>

      <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-12">
        <div className={selected ? 'xl:col-span-7' : 'xl:col-span-12'}>
          {q.isPending && <Loading label="Loading incidents…" />}
          {q.isError && <ErrorState title="Could not load incidents" error={q.error} onRetry={() => q.refetch()} />}
          {q.data && !q.data.length && <Empty title="No incidents match these filters" />}
          {q.data && q.data.length > 0 && (
            <>
              <p className="mb-2 text-xs text-slate-500" aria-live="polite">
                {q.data.length} incidents{q.data.length > shown ? ` · showing ${shown}` : ''}
              </p>
              <Table caption="Incidents in the knowledge base">
                <thead>
                  <tr>
                    <Th>Incident</Th>
                    <Th>Machine</Th>
                    <Th>Code</Th>
                    <Th>Root cause</Th>
                    <Th>Date</Th>
                    <Th>Trust</Th>
                    <Th>Provenance</Th>
                  </tr>
                </thead>
                <tbody>
                  {q.data.slice(0, shown).map((inc) => (
                    <tr key={inc.incident_id} className={selected?.incident_id === inc.incident_id ? 'bg-primary/5' : 'hover:bg-slate-50'}>
                      <Td className="whitespace-nowrap">
                        <button type="button" className="whitespace-nowrap font-mono font-medium text-primary hover:underline" onClick={() => setSelected(inc)} aria-label={`Show incident ${inc.incident_id}`}>
                          {inc.incident_id}
                        </button>
                      </Td>
                      <Td mono>{inc.machine_id ?? '—'}</Td>
                      <Td mono>{inc.error_code ?? '—'}</Td>
                      <Td mono className="max-w-[14rem] truncate" title={inc.root_cause ?? ''}>
                        {inc.root_cause_id ?? '—'}
                      </Td>
                      <Td mono className="whitespace-nowrap">{inc.date ?? '—'}</Td>
                      <Td>{inc.trusted ? <span className="inline-flex items-center gap-1 text-teal-800"><ShieldCheck aria-hidden="true" className="size-3.5" />trusted</span> : <span className="text-slate-500">untrusted</span>}</Td>
                      <Td mono>{inc.provenance ?? '—'}</Td>
                    </tr>
                  ))}
                </tbody>
              </Table>
              {q.data.length > shown && (
                <Button size="sm" variant="secondary" className="mt-3" onClick={() => setShown((n) => n + PAGE)}>
                  Show {Math.min(PAGE, q.data.length - shown)} more
                </Button>
              )}
            </>
          )}
        </div>
        {selected && <IncidentDetail incident={selected} onClose={() => setSelected(null)} />}
      </div>
    </div>
  )
}

function IncidentDetail({ incident: inc, onClose }: { incident: Incident; onClose: () => void }) {
  return (
    <Card aria-labelledby="incident-detail" className="xl:sticky xl:top-4 xl:col-span-5">
      <CardHeader
        id="incident-detail"
        title={<span className="font-mono normal-case tracking-normal">{inc.incident_id}</span>}
        aside={
          <button type="button" onClick={onClose} aria-label="Close incident details" className="rounded p-1 text-slate-500 hover:bg-slate-100">
            <X aria-hidden="true" className="size-4" />
          </button>
        }
      />
      <div className="space-y-4 text-xs">
        <div className="flex flex-wrap gap-2">
          <SyntheticBadge>{inc.synthetic ? 'Synthetic data' : 'Public research data'}</SyntheticBadge>
          <CitationChip chunkId={inc.incident_id} />
        </div>
        <dl className="grid grid-cols-[7.5rem_1fr] gap-x-3 gap-y-1.5">
          <dt className="text-slate-500">Machine · code</dt>
          <dd className="font-mono">{inc.machine_id ?? '—'} · {inc.error_code ?? '—'}</dd>
          <dt className="text-slate-500">Root cause</dt>
          <dd>
            <span className="font-mono">{inc.root_cause_id ?? '—'}</span>
            {inc.root_cause && <span className="block text-slate-700">{inc.root_cause}</span>}
          </dd>
          <dt className="text-slate-500">Resolution</dt>
          <dd>{inc.resolution ?? '—'}</dd>
          <dt className="text-slate-500">Downtime</dt>
          <dd className="font-mono">{inc.downtime_min != null ? `${inc.downtime_min} min` : '—'}</dd>
          <dt className="text-slate-500">Provenance</dt>
          <dd className="font-mono">{inc.provenance ?? '—'}</dd>
          <dt className="text-slate-500">Trusted</dt>
          <dd>{inc.trusted ? 'yes (seed data or reviewer-approved)' : 'no'}</dd>
          {inc.source_report_id && (
            <>
              <dt className="text-slate-500">From report</dt>
              <dd className="font-mono">{inc.source_report_id}</dd>
            </>
          )}
          <dt className="text-slate-500">Added</dt>
          <dd className="font-mono">{formatDate(inc.created_at)}</dd>
        </dl>
        {(inc.symptoms ?? []).length > 0 && (
          <div>
            <SubHeading>Symptoms</SubHeading>
            <ul className="list-inside list-disc space-y-0.5 text-slate-700">
              {(inc.symptoms ?? []).map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>
        )}
        {inc.log_excerpt && (
          <div>
            <SubHeading>Log excerpt (untrusted data)</SubHeading>
            <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded border border-line bg-slate-50 p-2.5 font-mono text-micro text-slate-800">{inc.log_excerpt}</pre>
          </div>
        )}
        <div>
          <SubHeading>Audit history</SubHeading>
          <AuditHistory entityId={inc.incident_id} />
        </div>
      </div>
    </Card>
  )
}
