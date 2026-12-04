import { useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Search as SearchIcon } from 'lucide-react'
import { api, unwrap } from '@/api/client'
import { CitationChip } from '@/components/citations/CitationDrawer'
import { Button } from '@/components/ui/Button'
import { SelectField, TextField } from '@/components/ui/Field'
import { Empty, ErrorState, Loading } from '@/components/ui/States'

type Retriever = 'hybrid' | 'bm25' | 'vector'

export function Search() {
  const [text, setText] = useState('')
  const [retriever, setRetriever] = useState<Retriever>('hybrid')
  const [submitted, setSubmitted] = useState<{ q: string; retriever: Retriever } | null>(null)
  const q = useQuery({
    queryKey: ['search', submitted],
    enabled: !!submitted,
    queryFn: () => unwrap(api.GET('/api/v1/search', { params: { query: { q: submitted!.q, k: 10, retriever: submitted!.retriever } } })),
  })
  function submit(e: FormEvent) {
    e.preventDefault()
    if (text.trim()) setSubmitted({ q: text.trim(), retriever })
  }
  return (
    <div className="space-y-4">
      <form onSubmit={submit} className="flex flex-wrap items-end gap-3 rounded border border-line bg-white p-4" role="search" aria-label="Search the knowledge base">
        <div className="min-w-[16rem] flex-1">
          <TextField label="Query" type="search" value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. drawbar clamp force low" maxLength={2000} />
        </div>
        <div className="w-40">
          <SelectField label="Retriever" value={retriever} onChange={(e) => setRetriever(e.target.value as Retriever)}>
            <option value="hybrid">hybrid</option>
            <option value="bm25">bm25</option>
            <option value="vector">vector</option>
          </SelectField>
        </div>
        <Button type="submit" size="sm" disabled={!text.trim()}>
          <SearchIcon aria-hidden="true" className="size-4" /> Search
        </Button>
      </form>
      {!submitted && <Empty title="Search manuals, bulletins and past incidents">Results show the chunk ID, score and source of each hit.</Empty>}
      {submitted && q.isPending && <Loading label="Searching…" />}
      {q.isError && <ErrorState title="Search failed" error={q.error} onRetry={() => q.refetch()} />}
      {q.data && !q.data.length && <Empty title="No results" />}
      {q.data && q.data.length > 0 && (
        <ol className="space-y-2" aria-label="Search results">
          {q.data.map((h) => (
            <li key={h.chunk_id} className="rounded border border-line bg-white p-3.5">
              <div className="mb-1.5 flex flex-wrap items-center gap-2 text-xs">
                <span className="font-mono text-slate-500">#{h.rank}</span>
                <CitationChip citation={h.citation} />
                <span className="text-slate-700">{h.label}</span>
                <span className="ml-auto font-mono text-slate-500">
                  {h.retriever} · score {h.score.toFixed(4)} · {h.doc_type}
                </span>
              </div>
              <p className="line-clamp-3 whitespace-pre-wrap font-mono text-micro text-slate-700">{h.text}</p>
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}
