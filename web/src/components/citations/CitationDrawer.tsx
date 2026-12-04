/**
 * Clickable citations: a chip opens a side panel with the cited knowledge-base chunk
 * (GET /chunks/{id}), its source, section, page and provenance. The chunk text is untrusted data and is
 * rendered as plain text (C8). Esc or the close button closes it and focus returns to the chip.
 */
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { X } from 'lucide-react'
import { api, unwrap } from '@/api/client'
import type { Citation } from '@/api/types'
import { SyntheticBadge } from '@/components/ui/Badge'
import { ErrorState, Loading } from '@/components/ui/States'
import { citationLabel as label } from '@/lib/format'

const OpenCitation = createContext<(chunkId: string) => void>(() => {})

export function CitationProvider({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState<string | null>(null)
  const opener = useRef<HTMLElement | null>(null)
  const show = useCallback((id: string) => {
    opener.current = document.activeElement as HTMLElement | null
    setOpen(id)
  }, [])
  const close = useCallback(() => {
    setOpen(null)
    opener.current?.focus()
  }, [])
  return (
    <OpenCitation.Provider value={show}>
      {children}
      {open && <CitationPanel chunkId={open} onClose={close} />}
    </OpenCitation.Provider>
  )
}

export function CitationChip({ citation, chunkId }: { citation?: Citation; chunkId?: string }) {
  const show = useContext(OpenCitation)
  const id = citation?.chunk_id ?? chunkId ?? ''
  return (
    <button
      type="button"
      onClick={() => show(id)}
      title={citation ? label(citation) : id}
      aria-label={`Open cited evidence ${id}`}
      aria-haspopup="dialog"
      className="rounded border border-slate-200 bg-white px-1.5 py-0.5 font-mono text-micro text-slate-700 hover:border-primary/40 hover:bg-primary/5 hover:text-primary"
    >
      {id}
    </button>
  )
}

function CitationPanel({ chunkId, onClose }: { chunkId: string; onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)
  const q = useQuery({
    queryKey: ['chunk', chunkId],
    queryFn: () => unwrap(api.GET('/api/v1/chunks/{chunk_id}', { params: { path: { chunk_id: chunkId } } })),
  })

  useEffect(() => {
    closeRef.current?.focus()
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      if (e.key === 'Tab' && panelRef.current) {
        // keep focus inside the panel while it is open
        const items = panelRef.current.querySelectorAll<HTMLElement>('button, [href], [tabindex]:not([tabindex="-1"])')
        const first = items[0]
        const last = items[items.length - 1]
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault()
          last?.focus()
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault()
          first?.focus()
        }
      }
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <div aria-hidden="true" className="absolute inset-0 bg-slate-900/20" onClick={onClose} />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="citation-title"
        className="relative flex h-full w-full max-w-lg flex-col border-l border-line bg-white shadow-xl"
      >
        <div className="flex h-header items-center justify-between gap-3 border-b border-line px-5">
          <h2 id="citation-title" className="font-mono text-sm font-semibold text-slate-900">
            {chunkId}
          </h2>
          <button ref={closeRef} type="button" onClick={onClose} aria-label="Close evidence" className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900">
            <X aria-hidden="true" className="size-5" />
          </button>
        </div>
        <div className="flex-1 space-y-4 overflow-y-auto p-5 text-sm">
          {q.isPending && <Loading label="Loading the cited evidence…" />}
          {q.isError && <ErrorState title="Could not load this evidence" error={q.error} onRetry={() => q.refetch()} />}
          {q.data && (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <SyntheticBadge>{q.data.synthetic ? 'Synthetic data' : 'Public research data'}</SyntheticBadge>
                <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-xs text-slate-600">{q.data.doc_type}</span>
              </div>
              <dl className="grid grid-cols-[7rem_1fr] gap-x-3 gap-y-1.5 text-xs">
                <dt className="text-slate-500">Source</dt>
                <dd className="text-slate-900">{label(q.data.citation)}</dd>
                {q.data.citation.title && (
                  <>
                    <dt className="text-slate-500">Title</dt>
                    <dd className="text-slate-900">{q.data.citation.title}</dd>
                  </>
                )}
                <dt className="text-slate-500">Provenance</dt>
                <dd className="font-mono text-slate-900">{q.data.provenance ?? '—'}</dd>
              </dl>
              <div>
                <h3 className="mb-1.5 text-micro font-semibold uppercase tracking-wider text-slate-500">Cited text (untrusted data)</h3>
                <pre className="whitespace-pre-wrap break-words rounded border border-line bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-800">
                  {q.data.text}
                </pre>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
