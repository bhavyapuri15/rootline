import type { FollowUpField, IncidentDraft } from '@/api/types'

/** Same limits as the API (rootline/service.py); the API checks them again. */
export const UPLOAD_SUFFIXES = ['.txt', '.log', '.md', '.csv', '.json', '.pdf'] as const
export const MAX_UPLOADS = 5
export const MAX_UPLOAD_BYTES = 1_000_000

export const EMPTY_DRAFT: IncidentDraft = { machine_id: '', error_code: '', description: '', symptoms: [''], log_excerpt: '' }

/** A synthetic example written from the synthetic spindle manual (MAN-SPN section 3.3). */
export const EXAMPLE_DRAFT: IncidentDraft = {
  machine_id: 'CNC-SP-03',
  error_code: 'E-SPN-115',
  description: 'Tool slipped in the spindle during a heavy roughing cut.',
  symptoms: ['drawbar force gauge reads 15 kN', 'tools pulling out during heavy cuts', 'unclamping works normally'],
  log_excerpt: '2026-05-12 13:02:10 CNC-SP-03 E ALARM E-SPN-115 clamp position not reached',
}

export function symptomsOf(draft: IncidentDraft): string[] {
  return draft.symptoms.map((s) => s.trim()).filter(Boolean)
}

/** Why a file cannot be uploaded, or null. */
export function uploadProblem(file: File): string | null {
  const name = file.name.toLowerCase()
  if (!UPLOAD_SUFFIXES.some((s) => name.endsWith(s))) return `${file.name}: only ${UPLOAD_SUFFIXES.join(' ')} files are accepted`
  if (file.size > MAX_UPLOAD_BYTES) return `${file.name}: larger than ${MAX_UPLOAD_BYTES.toLocaleString('en-US')} bytes`
  if (file.size === 0) return `${file.name}: the file is empty`
  return null
}

/** The request body: JSON without files, multipart form with them (the API accepts both). */
export function requestBody(draft: IncidentDraft, files: File[]): FormData | object {
  const symptoms = symptomsOf(draft)
  if (!files.length) {
    return {
      machine_id: draft.machine_id.trim() || null,
      error_code: draft.error_code.trim() || null,
      description: draft.description,
      symptoms,
      log_excerpt: draft.log_excerpt,
    }
  }
  const form = new FormData()
  form.set('machine_id', draft.machine_id.trim())
  form.set('error_code', draft.error_code.trim())
  form.set('description', draft.description)
  form.set('log_excerpt', draft.log_excerpt)
  for (const s of symptoms) form.append('symptoms', s)
  for (const f of files) form.append('files', f, f.name)
  return form
}

/** Copy follow-up answers into the draft (a symptoms answer is added as a new symptom). */
export function applyAnswers(draft: IncidentDraft, answers: Partial<Record<FollowUpField, string>>): IncidentDraft {
  const next = { ...draft, symptoms: symptomsOf(draft) }
  for (const [field, raw] of Object.entries(answers) as [FollowUpField, string][]) {
    const value = raw.trim()
    if (!value) continue
    if (field === 'symptoms') next.symptoms = [...next.symptoms, value]
    else next[field] = value
  }
  if (!next.symptoms.length) next.symptoms = ['']
  return next
}
