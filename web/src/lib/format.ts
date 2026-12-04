import type { Citation } from '@/api/types'

/** Display formatting only: values come from the API or a logged run and are never recomputed. */

export function formatMs(ms: number | null | undefined): string {
  if (ms == null) return '—'
  if (ms < 1000) return `${Math.round(ms)} ms`
  return `${(ms / 1000).toFixed(2)} s`
}

export function formatNum(v: number | null | undefined, digits = 3): string {
  return v == null || Number.isNaN(v) ? '—' : v.toFixed(digits)
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return '—'
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toISOString().replace('T', ' ').slice(0, 19) + ' UTC'
}

/** "MAN-SPN (section 3.3)": same wording as Citation.label() in rootline/retrieval/models.py. */
export function citationLabel(c: Citation): string {
  const where: string[] = []
  if (c.section) where.push(`section ${c.section}`)
  if (c.page != null && c.page_end != null && c.page_end !== c.page) where.push(`pages ${c.page}-${c.page_end}`)
  else if (c.page != null) where.push(`page ${c.page}`)
  return c.source + (where.length ? ` (${where.join(', ')})` : '')
}

export function formatNumber(value: number, decimals: number): string {
  return value.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals })
}
