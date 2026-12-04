import type { ReactNode } from 'react'
import { AlertTriangle, Inbox, Loader2 } from 'lucide-react'
import { Button } from './Button'

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div role="status" aria-live="polite" className="flex items-center gap-2 py-6 text-sm text-slate-500">
      <Loader2 aria-hidden="true" className="size-4 animate-spin motion-reduce:animate-none" />
      {label}
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-1 rounded border border-dashed border-slate-300 bg-slate-50/70 px-4 py-8 text-center">
      <Inbox aria-hidden="true" className="size-5 text-slate-400" />
      <p className="text-sm font-medium text-slate-700">{title}</p>
      {children && <div className="text-xs text-slate-500">{children}</div>}
    </div>
  )
}

export function ErrorState({ title = 'Something went wrong', error, onRetry }: { title?: string; error: unknown; onRetry?: () => void }) {
  const message = error instanceof Error ? error.message : String(error)
  return (
    <div role="alert" className="flex items-start gap-2.5 rounded border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800">
      <AlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-red-700" />
      <div className="flex-1">
        <p className="font-medium">{title}</p>
        <p className="mt-0.5 text-red-700">{message}</p>
      </div>
      {onRetry && (
        <Button variant="danger" size="sm" onClick={onRetry}>
          Retry
        </Button>
      )}
    </div>
  )
}
