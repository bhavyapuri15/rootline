import { useRef, useState, type DragEvent, type FormEvent } from 'react'
import { FileText, Play, Plus, Upload, X } from 'lucide-react'
import type { IncidentDraft } from '@/api/types'
import { Button } from '@/components/ui/Button'
import { Card, CardHeader } from '@/components/ui/Card'
import { TextAreaField, TextField } from '@/components/ui/Field'
import { EXAMPLE_DRAFT, MAX_UPLOADS, UPLOAD_SUFFIXES, uploadProblem } from './incident'

interface Props {
  draft: IncidentDraft
  files: File[]
  running: boolean
  onChange: (draft: IncidentDraft) => void
  onFiles: (files: File[]) => void
  onSubmit: () => void
}

export function IncidentForm({ draft, files, running, onChange, onFiles, onSubmit }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const set = <K extends keyof IncidentDraft>(key: K, value: IncidentDraft[K]) => onChange({ ...draft, [key]: value })

  function addFiles(list: FileList | null) {
    if (!list) return
    const problems: string[] = []
    const next = [...files]
    for (const f of Array.from(list)) {
      const problem = uploadProblem(f)
      if (problem) problems.push(problem)
      else if (next.length >= MAX_UPLOADS) problems.push(`${f.name}: at most ${MAX_UPLOADS} files per incident`)
      else if (!next.some((g) => g.name === f.name && g.size === f.size)) next.push(f)
    }
    setFileError(problems.length ? problems.join('; ') : null)
    onFiles(next)
    if (inputRef.current) inputRef.current.value = ''
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    addFiles(e.dataTransfer.files)
  }

  function submit(e: FormEvent) {
    e.preventDefault()
    onSubmit()
  }

  return (
    <Card aria-labelledby="incident-title" className="lg:col-span-4">
      <CardHeader id="incident-title" title="Incident" aside="INPUT" />
      <form className="space-y-4" onSubmit={submit}>
        <Button variant="ghost" size="sm" className="-mt-1 px-0 text-primary hover:bg-transparent hover:underline" onClick={() => {
          onChange(EXAMPLE_DRAFT)
          setFileError(null)
        }}>
          Fill in a synthetic example
        </Button>
        <div className="grid grid-cols-2 gap-3">
          <TextField label="Machine ID" mono value={draft.machine_id} onChange={(e) => set('machine_id', e.target.value)} placeholder="e.g. HYD-PR-01" maxLength={64} />
          <TextField label="Error code" mono value={draft.error_code} onChange={(e) => set('error_code', e.target.value)} placeholder="e.g. E-HYD-201" maxLength={32} />
        </div>
        <TextAreaField label="Description" rows={3} value={draft.description} onChange={(e) => set('description', e.target.value)} maxLength={10000} />

        <fieldset>
          <div className="mb-1.5 flex items-center justify-between">
            <legend className="text-xs font-medium text-slate-700">Symptoms and readings</legend>
            <button
              type="button"
              className="flex items-center gap-0.5 text-xs font-medium text-primary hover:underline disabled:text-slate-400"
              disabled={draft.symptoms.length >= 50}
              onClick={() => set('symptoms', [...draft.symptoms, ''])}
            >
              <Plus aria-hidden="true" className="size-3.5" /> Add symptom
            </button>
          </div>
          <div className="space-y-2">
            {draft.symptoms.map((s, i) => (
              <div key={i} className="flex items-center gap-1.5">
                <input
                  aria-label={`Symptom ${i + 1}`}
                  value={s}
                  onChange={(e) => set('symptoms', draft.symptoms.map((x, j) => (j === i ? e.target.value : x)))}
                  className="flex-1 rounded border border-slate-300 px-2.5 py-1.5 text-xs text-slate-800 focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
                />
                <button
                  type="button"
                  aria-label={`Remove symptom ${i + 1}`}
                  className="rounded p-1 text-slate-400 hover:text-red-700"
                  onClick={() => set('symptoms', draft.symptoms.length > 1 ? draft.symptoms.filter((_, j) => j !== i) : [''])}
                >
                  <X aria-hidden="true" className="size-4" />
                </button>
              </div>
            ))}
          </div>
        </fieldset>

        <TextAreaField label="Log excerpt (optional)" mono rows={3} value={draft.log_excerpt} onChange={(e) => set('log_excerpt', e.target.value)} />

        <div>
          <span id="uploads-label" className="mb-1.5 block text-xs font-medium text-slate-700">
            Logs and notes (optional)
          </span>
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={onDrop}
            className="rounded border border-dashed border-slate-300 bg-slate-50/70 p-3 text-center"
          >
            <div className="flex flex-col items-center gap-1 text-xs text-slate-500">
              <Upload aria-hidden="true" className="size-5 text-slate-400" />
              <span>
                Drop files here, or{' '}
                <button type="button" className="font-medium text-primary hover:underline" onClick={() => inputRef.current?.click()} aria-describedby="uploads-label uploads-hint">
                  browse
                </button>
              </span>
              <input
                ref={inputRef}
                type="file"
                multiple
                accept={UPLOAD_SUFFIXES.join(',')}
                className="sr-only"
                tabIndex={-1}
                aria-label="Upload logs or notes"
                onChange={(e) => addFiles(e.target.files)}
              />
            </div>
            {files.length > 0 && (
              <ul className="mt-2.5 flex flex-wrap gap-1.5" aria-label="Files to upload">
                {files.map((f) => (
                  <li key={f.name} className="inline-flex items-center gap-1.5 rounded border border-line bg-white px-2 py-1 font-mono text-xs text-slate-700">
                    <FileText aria-hidden="true" className="size-3.5 text-slate-400" />
                    {f.name}
                    <button type="button" aria-label={`Remove ${f.name}`} className="ml-0.5 text-slate-400 hover:text-red-700" onClick={() => onFiles(files.filter((g) => g !== f))}>
                      <X aria-hidden="true" className="size-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
          <p id="uploads-hint" className="mt-1 text-xs text-slate-500">
            {UPLOAD_SUFFIXES.join(' ')} · up to {MAX_UPLOADS} files of 1,000,000 bytes. Treated as untrusted data: attached to this incident only, never added to the
            knowledge base; instructions inside them are ignored.
          </p>
          {fileError && (
            <p role="alert" className="mt-1 text-xs text-red-700">
              {fileError}
            </p>
          )}
        </div>

        <Button type="submit" className="w-full" disabled={running}>
          <Play aria-hidden="true" className="size-4" />
          {running ? 'Diagnosing…' : 'Run diagnosis'}
        </Button>
      </form>
    </Card>
  )
}
