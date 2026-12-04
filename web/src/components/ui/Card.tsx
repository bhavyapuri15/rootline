import type { HTMLAttributes, ReactNode } from 'react'
import { cn } from '@/lib/utils'

/** White card, 1 px slate border, 4 px radius; shadow only on hover (design system). */
export function Card({ className, children, ...rest }: HTMLAttributes<HTMLElement>) {
  return (
    <section className={cn('rounded border border-line bg-white p-5 transition-shadow hover:shadow-card', className)} {...rest}>
      {children}
    </section>
  )
}

/** Uppercase section title with an optional right-hand aside (mono label, count, action). */
export function CardHeader({ title, aside, id, level = 2 }: { title: ReactNode; aside?: ReactNode; id?: string; level?: 2 | 3 }) {
  const H = level === 2 ? 'h2' : 'h3'
  return (
    <div className="mb-4 flex items-center justify-between gap-3 border-b border-slate-100 pb-3">
      <H id={id} className="text-sm font-semibold uppercase tracking-wider text-slate-900">
        {title}
      </H>
      {aside != null && <div className="font-mono text-xs text-slate-500">{aside}</div>}
    </div>
  )
}

/** Small uppercase sub-heading inside a card. */
export function SubHeading({ children, id }: { children: ReactNode; id?: string }) {
  return (
    <h3 id={id} className="mb-2.5 text-micro font-semibold uppercase tracking-wider text-slate-500">
      {children}
    </h3>
  )
}

/** Page title row: title, synthetic badge and optional actions. */
export function PageHeader({ title, badges, actions }: { title: ReactNode; badges?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-center justify-between gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="font-display text-xl font-bold tracking-tight text-slate-900">{title}</h1>
        {badges}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  )
}
