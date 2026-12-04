/**
 * Find the parts of a logged metrics.json the Evaluation page draws: system tables, ablation deltas
 * with confidence intervals, and risk-coverage curves. These helpers only locate and format values
 * written by the evaluation run; they never compute a metric (C3).
 */

export interface CI {
  value: number | null
  ci_low: number | null
  ci_high: number | null
  n?: number
}

type Json = unknown
type Obj = Record<string, Json>

const isObj = (v: Json): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v)

export function isCI(v: Json): v is CI {
  return isObj(v) && 'value' in v && 'ci_low' in v && 'ci_high' in v
}

export interface SystemsTable {
  path: string
  rows: { name: string; cells: Record<string, CI | number> }[]
  columns: string[]
  cost: { columns: string[]; rows: { name: string; cells: Record<string, number> }[] } | null
}

export interface DeltaGroup {
  path: string
  /** metric -> comparisons ("a - b") with their logged difference and 95% CI */
  metrics: Record<string, { comparison: string; ci: CI }[]>
}

export interface Curve {
  path: string
  points: { coverage: number; accuracy: number; answered?: number; threshold?: number }[]
}

function walk(o: Json, path: string[], visit: (key: string, value: Json, path: string[]) => boolean, depth = 0): void {
  if (!isObj(o) || depth > 6) return
  for (const [k, v] of Object.entries(o)) {
    const p = [...path, k]
    if (visit(k, v, p)) continue // handled: do not descend
    walk(v, p, visit, depth + 1)
  }
}

function metricCells(sys: Obj): Record<string, CI | number> {
  const flat: Obj = { ...sys, ...(isObj(sys.metrics) ? sys.metrics : {}) }
  const out: Record<string, CI | number> = {}
  for (const [k, v] of Object.entries(flat)) {
    if (isCI(v) || (typeof v === 'number' && Number.isFinite(v))) out[k] = v
  }
  return out
}

export function systemsTables(metrics: Json): SystemsTable[] {
  const tables: SystemsTable[] = []
  walk(metrics, [], (key, value, path) => {
    if ((key !== 'systems' && key !== 'models') || !isObj(value)) return false
    const entries = Object.entries(value).filter((e): e is [string, Obj] => isObj(e[1]))
    if (!entries.length) return false
    const rows = entries.map(([name, sys]) => ({ name, cells: metricCells(sys) }))
    const columns = [...new Set(rows.flatMap((r) => Object.keys(r.cells)))]
    const costRows = entries
      .filter(([, sys]) => isObj(sys.cost))
      .map(([name, sys]) => ({
        name,
        cells: Object.fromEntries(Object.entries(sys.cost as Obj).filter((e): e is [string, number] => typeof e[1] === 'number')),
      }))
    tables.push({
      path: path.join('.'),
      rows,
      columns,
      cost: costRows.length ? { columns: [...new Set(costRows.flatMap((r) => Object.keys(r.cells)))], rows: costRows } : null,
    })
    return true
  })
  return tables.filter((t) => t.columns.length > 0)
}

export function deltaGroups(metrics: Json): DeltaGroup[] {
  const groups: DeltaGroup[] = []
  walk(metrics, [], (key, value, path) => {
    if (key !== 'deltas' || !isObj(value)) return false
    const byMetric: DeltaGroup['metrics'] = {}
    for (const [comparison, m] of Object.entries(value)) {
      if (!isObj(m)) continue
      for (const [metric, ci] of Object.entries(m)) {
        if (isCI(ci)) (byMetric[metric] ??= []).push({ comparison, ci })
      }
    }
    if (Object.keys(byMetric).length) groups.push({ path: path.join('.'), metrics: byMetric })
    return true
  })
  return groups
}

export function riskCoverageCurves(metrics: Json): Curve[] {
  const curves: Curve[] = []
  walk(metrics, [], (key, value, path) => {
    if (key !== 'risk_coverage' || !Array.isArray(value)) return false
    const points = value
      .filter((p): p is Obj => isObj(p) && typeof p.coverage === 'number' && typeof p.accuracy === 'number')
      .map((p) => ({
        coverage: p.coverage as number,
        accuracy: p.accuracy as number,
        answered: typeof p.answered === 'number' ? p.answered : undefined,
        threshold: typeof p.threshold === 'number' ? p.threshold : undefined,
      }))
      .sort((a, b) => a.coverage - b.coverage)
    if (points.length) curves.push({ path: path.slice(0, -1).join('.'), points })
    return true
  })
  return curves
}

/** Display format for a logged value; integers stay integers. */
export function fmt(v: number | null | undefined, digits = 3): string {
  if (v == null || Number.isNaN(v)) return '—'
  return Number.isInteger(v) ? v.toLocaleString('en-US') : v.toFixed(digits)
}

export function fmtCI(ci: CI, digits = 3): string {
  if (ci.value == null) return 'n/a'
  return ci.ci_low == null || ci.ci_high == null ? fmt(ci.value, digits) : `${fmt(ci.value, digits)} [${fmt(ci.ci_low, digits)}, ${fmt(ci.ci_high, digits)}]`
}

/** Validated categorical pair for two-series charts (blue, orange). */
export const SERIES = ['#257de0', '#f47230'] as const

const CURVE_NAME: Record<string, string> = {
  'agent_calibration.calibrated': 'calibrated',
  'agent_calibration.uncalibrated_self_consistency': 'uncalibrated (self-consistency)',
}

export function curveName(path: string): string {
  return CURVE_NAME[path] ?? path
}
