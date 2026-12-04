import { useState } from 'react'
import { useAuth } from '@/auth/useAuth'
import { SyntheticBadge } from '@/components/ui/Badge'
import { PageHeader } from '@/components/ui/Card'
import { Tabs, type TabItem } from '@/components/ui/Tabs'
import { AuditHistory } from '@/features/kb/AuditHistory'
import { Documents } from '@/features/kb/Documents'
import { Incidents } from '@/features/kb/Incidents'
import { Reports } from '@/features/kb/Reports'
import { Search } from '@/features/kb/Search'

type Tab = 'incidents' | 'reports' | 'documents' | 'search' | 'audit'

export function KnowledgeBasePage() {
  const { isReviewer } = useAuth()
  const [tab, setTab] = useState<Tab>('incidents')
  const items: TabItem<Tab>[] = [
    { key: 'incidents', label: 'Incidents' },
    { key: 'reports', label: 'Reports' },
    { key: 'documents', label: 'Documents' },
    { key: 'search', label: 'Search' },
    ...(isReviewer ? [{ key: 'audit' as const, label: 'Audit log' }] : []),
  ]
  return (
    <>
      <PageHeader title="Knowledge base" badges={<SyntheticBadge />} />
      <p className="-mt-3 mb-6 max-w-3xl text-sm text-slate-600">
        Manuals, service bulletins and past incidents the agent retrieves and cites. Seed data and reviewer-approved incidents are trusted; uploads stay attached to their
        incident and never enter the knowledge base.
      </p>
      <Tabs<Tab> label="Knowledge base views" items={items} value={tab} onChange={setTab}>
        {tab === 'incidents' && <Incidents />}
        {tab === 'reports' && <Reports />}
        {tab === 'documents' && <Documents />}
        {tab === 'search' && <Search />}
        {tab === 'audit' && isReviewer && <AuditHistory limit={200} />}
      </Tabs>
    </>
  )
}
