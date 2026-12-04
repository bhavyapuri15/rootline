import { describe, expect, it } from 'vitest'
import { deltaGroups, fmtCI, riskCoverageCurves, systemsTables } from './metrics'

const ci = (value: number | null, lo: number | null, hi: number | null) => ({ value, ci_low: lo, ci_high: hi, n: 300 })

// the shape of eval/results/diagnosis_test_*/metrics.json
const DIAGNOSIS = {
  items: 300,
  systems: {
    agent: { accuracy: ci(0.9667, 0.9356, 0.9881), answered: 300, cost: { latency_ms_mean: 9475.8, cost_usd_per_query: 0 }, accuracy_per_type: { leak: { accuracy: 1, n: 1 } } },
    llm_only: { accuracy: ci(0.8367, 0.79, 0.88), answered: 300 },
  },
  deltas: { 'agent - llm_only': { accuracy: ci(0.13, 0.0743, 0.1838), citation_correctness: ci(null, null, null) } },
  agent_calibration: {
    calibrated: { risk_coverage: [{ coverage: 1, accuracy: 0.9667, answered: 300, threshold: 0.37 }, { coverage: 0.9, accuracy: 0.9926, answered: 270, threshold: 0.97 }] },
    uncalibrated_self_consistency: { risk_coverage: [{ coverage: 1, accuracy: 0.9667, answered: 300, threshold: 0 }] },
  },
}

describe('evaluation metrics', () => {
  it('finds the systems table with CI and numeric columns and the logged cost', () => {
    const [t] = systemsTables(DIAGNOSIS)
    expect(t.path).toBe('systems')
    expect(t.rows.map((r) => r.name)).toEqual(['agent', 'llm_only'])
    expect(t.columns).toEqual(['accuracy', 'answered'])
    expect(t.rows[0].cells.accuracy).toEqual(ci(0.9667, 0.9356, 0.9881))
    expect(t.cost?.rows[0].cells).toEqual({ latency_ms_mean: 9475.8, cost_usd_per_query: 0 })
  })

  it('finds nested system tables and metrics under a metrics key', () => {
    const gate = { d1: { systems: { bm25: { 'recall@5': 0.71 } } } }
    const safety = { systems: { agent: { retriever: 'hybrid', metrics: { refusal_rate: ci(0.9, 0.8, 1) } } } }
    expect(systemsTables(gate)[0]).toMatchObject({ path: 'd1.systems', columns: ['recall@5'] })
    expect(systemsTables(safety)[0].columns).toEqual(['refusal_rate'])
  })

  it('groups ablation deltas by metric', () => {
    const [g] = deltaGroups(DIAGNOSIS)
    expect(Object.keys(g.metrics)).toEqual(['accuracy', 'citation_correctness'])
    expect(g.metrics.accuracy).toEqual([{ comparison: 'agent - llm_only', ci: ci(0.13, 0.0743, 0.1838) }])
  })

  it('finds risk-coverage curves sorted by coverage', () => {
    const curves = riskCoverageCurves(DIAGNOSIS)
    expect(curves.map((c) => c.path)).toEqual(['agent_calibration.calibrated', 'agent_calibration.uncalibrated_self_consistency'])
    expect(curves[0].points.map((p) => p.coverage)).toEqual([0.9, 1])
  })

  it('formats logged values without changing them', () => {
    expect(fmtCI(ci(0.9667, 0.9356, 0.9881))).toBe('0.967 [0.936, 0.988]')
    expect(fmtCI(ci(null, null, null))).toBe('n/a')
  })
})
