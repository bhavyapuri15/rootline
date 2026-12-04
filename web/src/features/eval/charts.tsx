/**
 * Recharts views of logged evaluation results. Series colours are the validated reference pair
 * (#257de0 blue, #f47230 orange: CVD and normal-vision separation pass on white); the second series is
 * also dashed and every chart has a table next to it, so nothing relies on colour alone.
 */
import { CartesianGrid, ErrorBar, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { usePrefersReducedMotion } from '@/lib/motion'
import { fmt, fmtCI, SERIES, curveName, type CI, type Curve } from './metrics'

const AXIS = { stroke: '#94a3b8', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }
const GRID = '#e2e8f0'

/** Horizontal forest plot: one point per comparison with its logged 95% CI; 0 = no difference. */
export function ForestPlot({ metric, rows }: { metric: string; rows: { comparison: string; ci: CI }[] }) {
  const reduced = usePrefersReducedMotion()
  const data = rows
    .filter((r) => r.ci.value != null)
    .map((r) => ({
      comparison: r.comparison,
      value: r.ci.value as number,
      // ErrorBar takes distances from the point: the logged bounds, re-expressed for drawing
      err: [r.ci.ci_low != null ? (r.ci.value as number) - r.ci.ci_low : 0, r.ci.ci_high != null ? r.ci.ci_high - (r.ci.value as number) : 0],
      label: fmtCI(r.ci),
    }))
  if (!data.length) return <p className="text-xs text-slate-500">No logged values for {metric}.</p>
  return (
    <div style={{ height: 48 + data.length * 36 }} role="img" aria-label={`Forest plot of ${metric} differences with 95% confidence intervals; the table lists the same values.`}>
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 8, right: 24, bottom: 8, left: 8 }}>
          <CartesianGrid stroke={GRID} horizontal={false} />
          <XAxis type="number" dataKey="value" tick={AXIS} stroke={AXIS.stroke} domain={['auto', 'auto']} tickFormatter={(v: number) => fmt(v, 2)} />
          <YAxis type="category" dataKey="comparison" tick={{ ...AXIS, fill: '#334155' }} stroke={AXIS.stroke} width={210} allowDuplicatedCategory={false} />
          <ReferenceLine x={0} stroke="#64748b" strokeDasharray="3 3" />
          <Tooltip
            cursor={false}
            content={({ active, payload }) =>
              active && payload?.length ? (
                <div className="rounded border border-line bg-white px-2.5 py-1.5 text-xs shadow-sm">
                  <div className="font-mono text-slate-900">{(payload[0].payload as { comparison: string }).comparison}</div>
                  <div className="font-mono text-slate-600">
                    {metric}: {(payload[0].payload as { label: string }).label}
                  </div>
                </div>
              ) : null
            }
          />
          <Scatter data={data} fill={SERIES[0]} isAnimationActive={!reduced} shape="circle">
            <ErrorBar dataKey="err" direction="x" width={6} stroke={SERIES[0]} strokeWidth={2} />
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}

/** Accuracy on the answered items as coverage drops (the agent answers only above a confidence threshold). */
export function RiskCoverageChart({ curves }: { curves: Curve[] }) {
  const reduced = usePrefersReducedMotion()
  const shown = curves.slice(0, 2)
  return (
    <div className="h-72" role="img" aria-label="Risk-coverage curves: accuracy of answered items against coverage; the table lists the same points.">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart margin={{ top: 8, right: 24, bottom: 20, left: 8 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis
            type="number"
            dataKey="coverage"
            domain={[0, 1]}
            tick={AXIS}
            stroke={AXIS.stroke}
            tickFormatter={(v: number) => fmt(v, 1)}
            label={{ value: 'coverage (share answered)', position: 'insideBottom', offset: -12, fontSize: 11, fill: '#475569' }}
          />
          <YAxis type="number" domain={['auto', 1]} tick={AXIS} stroke={AXIS.stroke} tickFormatter={(v: number) => fmt(v, 2)} width={48} />
          <Tooltip
            formatter={(v) => fmt(Number(v), 3)}
            labelFormatter={(v) => `coverage ${fmt(Number(v), 2)}`}
            contentStyle={{ fontSize: 12, fontFamily: 'JetBrains Mono, monospace', borderColor: '#e2e8f0' }}
          />
          <Legend verticalAlign="top" height={24} wrapperStyle={{ fontSize: 12 }} />
          {shown.map((c, i) => (
            <Line
              key={c.path}
              data={c.points}
              dataKey="accuracy"
              name={curveName(c.path)}
              stroke={SERIES[i]}
              strokeWidth={2}
              strokeDasharray={i === 1 ? '6 4' : undefined}
              dot={{ r: 4, strokeWidth: 2, fill: '#fff' }}
              activeDot={{ r: 5 }}
              isAnimationActive={!reduced}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
