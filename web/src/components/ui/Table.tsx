import type { ReactNode, TdHTMLAttributes, ThHTMLAttributes } from 'react'
import { cn } from '@/lib/utils'

/** Compact data table: 36 px rows, monospace IDs, right-aligned numerics (design system). */
export function Table({ caption, children, className }: { caption: string; children: ReactNode; className?: string }) {
  return (
    <div className={cn('overflow-x-auto rounded border border-line bg-white', className)}>
      <table className="w-full border-collapse text-xs">
        <caption className="sr-only">{caption}</caption>
        {children}
      </table>
    </div>
  )
}

export function Th({ className, numeric, ...rest }: ThHTMLAttributes<HTMLTableCellElement> & { numeric?: boolean }) {
  return (
    <th
      scope="col"
      className={cn('border-b border-line bg-slate-50 px-3 py-2 text-left text-micro font-semibold uppercase tracking-wider text-slate-500', numeric && 'text-right', className)}
      {...rest}
    />
  )
}

export function Td({ className, numeric, mono, ...rest }: TdHTMLAttributes<HTMLTableCellElement> & { numeric?: boolean; mono?: boolean }) {
  return <td className={cn('h-row border-b border-slate-100 px-3 py-1.5 align-middle text-slate-700', (numeric || mono) && 'whitespace-nowrap', numeric && 'text-right font-mono tabular-nums', mono && 'font-mono', className)} {...rest} />
}
