/**
 * Headline metric card. The two React Bits accents used here are decorative only: SpotlightCard adds a
 * faint hover light, CountUp animates the number once. Both stop animating under
 * prefers-reduced-motion, and screen readers get the final value as plain text.
 */
import type { ComponentType, ReactNode } from 'react'
import CountUp from '@/components/CountUp'
import SpotlightCard from '@/components/SpotlightCard'
import { formatNumber } from '@/lib/format'

export interface MetricCardProps {
  label: string
  /** Shown as given: the number of a logged run or API response, never computed here. */
  value: number | null | undefined
  decimals?: number
  prefix?: string
  suffix?: string
  icon?: ComponentType<{ className?: string; 'aria-hidden'?: boolean }>
  detail?: ReactNode
  animate?: boolean
}

export function MetricCard({ label, value, decimals = 0, prefix = '', suffix = '', icon: Icon, detail, animate = true }: MetricCardProps) {
  const text = value == null ? '—' : `${prefix}${formatNumber(value, decimals)}${suffix}`
  return (
    <SpotlightCard
      theme="light"
      spotlightColor="#0f4c81"
      intensity={0.35}
      spotlightSize={220}
      borderGlow={0.4}
      flare={false}
      className="border border-line"
      style={{ borderRadius: 4, padding: '1rem', boxShadow: 'none' }}
    >
      <div className="mb-1.5 flex items-center justify-between text-xs font-medium text-slate-500">
        <span>{label}</span>
        {Icon && <Icon aria-hidden className="size-4 text-slate-400" />}
      </div>
      <div className="font-mono text-2xl font-semibold tabular-nums text-slate-900">
        {value == null || !animate ? (
          text
        ) : (
          <>
            <span aria-hidden="true">
              <CountUp to={value} decimals={decimals} prefix={prefix} suffix={suffix} separator="," duration={0.8} />
            </span>
            <span className="sr-only">{text}</span>
          </>
        )}
      </div>
      {detail && <div className="mt-1 text-xs text-slate-500">{detail}</div>}
    </SpotlightCard>
  )
}
