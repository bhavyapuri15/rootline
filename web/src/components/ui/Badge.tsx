import type { ReactNode } from 'react'
import { CircleCheck, CircleX, FlaskConical, Lightbulb, PauseCircle } from 'lucide-react'
import type { ReportStatus } from '@/api/types'
import { cn } from '@/lib/utils'

/** "Synthetic data" label shown next to every view of synthetic or public research data (C7). */
export function SyntheticBadge({ className, children = 'Synthetic data' }: { className?: string; children?: ReactNode }) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600',
        className,
      )}
    >
      <FlaskConical aria-hidden="true" className="size-3.5" />
      {children}
    </span>
  )
}

const STATUS: Record<ReportStatus, { cls: string; icon: typeof Lightbulb; label: string }> = {
  SUGGESTED: { cls: 'border-primary/20 bg-primary/10 text-primary', icon: Lightbulb, label: 'SUGGESTED' },
  CONFIRMED: { cls: 'border-teal-200 bg-teal-50 text-teal-800', icon: CircleCheck, label: 'CONFIRMED' },
  REJECTED: { cls: 'border-red-200 bg-red-50 text-red-800', icon: CircleX, label: 'REJECTED' },
  ABSTAINED: { cls: 'border-amber-200 bg-amber-50 text-amber-900', icon: PauseCircle, label: 'ABSTAINED' },
}

/** Report status: colour plus icon plus text, never colour alone. */
export function StatusBadge({ status }: { status: ReportStatus }) {
  const s = STATUS[status]
  const Icon = s.icon
  return (
    <span className={cn('inline-flex items-center gap-1 rounded border px-2 py-0.5 text-micro font-semibold', s.cls)}>
      <Icon aria-hidden="true" className="size-3.5" />
      {s.label}
    </span>
  )
}

/** Neutral monospace tag (outcome, retriever, doc type). */
export function Tag({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span className={cn('inline-flex items-center rounded border border-slate-300 bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-700', className)}>
      {children}
    </span>
  )
}
