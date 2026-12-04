import { TriangleAlert } from 'lucide-react'

/** Thin amber banner at the top of every page, signed in or not (C7). */
export function PrototypeBanner() {
  return (
    <div
      role="note"
      aria-label="Prototype notice"
      className="flex w-full shrink-0 items-center justify-center gap-2 border-b border-amber-200 bg-amber-50 px-4 py-1.5 text-xs font-medium text-amber-900"
    >
      <TriangleAlert aria-hidden="true" className="size-4 text-amber-700" />
      <span>Prototype — decision support only</span>
      <span aria-hidden="true" className="text-amber-700">
        ·
      </span>
      <span>Synthetic and public research data; never executes machine commands</span>
    </div>
  )
}

export function Footer() {
  return (
    <footer className="mt-auto w-full border-t border-line bg-white">
      <div className="mx-auto flex w-full max-w-content flex-wrap items-center justify-between gap-2 px-6 py-3 text-xs text-slate-500">
        <span>Rootline — Prototype decision support only. Verify all diagnoses against physical inspection.</span>
        <span>No machine commands are executed. Suggestions require human review.</span>
      </div>
    </footer>
  )
}
