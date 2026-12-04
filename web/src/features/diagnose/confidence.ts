import type { IncidentReport } from '@/api/types'

/** The report's headline confidence: the calibrated P(correct) when the run has one, else the top
 * cause's model confidence (labelled as uncalibrated). */
export function reportConfidence(report: IncidentReport): { value: number; label: string } | null {
  const calibrated = report.calibration?.calibrated_confidence
  if (typeof calibrated === 'number') return { value: calibrated, label: 'Calibrated confidence' }
  const top = report.suggested_causes?.[0]
  return top ? { value: top.confidence, label: 'Model confidence (uncalibrated)' } : null
}
