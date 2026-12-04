import { forwardRef, useId, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes, type TextareaHTMLAttributes } from 'react'
import { cn } from '@/lib/utils'

const CONTROL =
  'w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary disabled:bg-slate-50'

interface FieldProps {
  label: ReactNode
  hint?: ReactNode
  mono?: boolean
}

function Wrap({ id, label, hint, children }: { id: string; label: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-xs font-medium text-slate-700">
        {label}
      </label>
      {children}
      {hint && (
        <p id={`${id}-hint`} className="mt-1 text-xs text-slate-500">
          {hint}
        </p>
      )}
    </div>
  )
}

export const TextField = forwardRef<HTMLInputElement, FieldProps & InputHTMLAttributes<HTMLInputElement>>(function TextField(
  { label, hint, mono, className, id, ...rest },
  ref,
) {
  const auto = useId()
  const fid = id ?? auto
  return (
    <Wrap id={fid} label={label} hint={hint}>
      <input ref={ref} id={fid} aria-describedby={hint ? `${fid}-hint` : undefined} className={cn(CONTROL, mono && 'font-mono', className)} {...rest} />
    </Wrap>
  )
})

export const TextAreaField = forwardRef<HTMLTextAreaElement, FieldProps & TextareaHTMLAttributes<HTMLTextAreaElement>>(
  function TextAreaField({ label, hint, mono, className, id, ...rest }, ref) {
    const auto = useId()
    const fid = id ?? auto
    return (
      <Wrap id={fid} label={label} hint={hint}>
        <textarea
          ref={ref}
          id={fid}
          aria-describedby={hint ? `${fid}-hint` : undefined}
          className={cn(CONTROL, 'leading-relaxed', mono && 'font-mono text-xs', className)}
          {...rest}
        />
      </Wrap>
    )
  },
)

export function SelectField({ label, hint, className, id, children, ...rest }: FieldProps & SelectHTMLAttributes<HTMLSelectElement>) {
  const auto = useId()
  const fid = id ?? auto
  return (
    <Wrap id={fid} label={label} hint={hint}>
      <select id={fid} aria-describedby={hint ? `${fid}-hint` : undefined} className={cn(CONTROL, className)} {...rest}>
        {children}
      </select>
    </Wrap>
  )
}
