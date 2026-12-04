import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { json, mockApi, renderApp, signIn } from '@/test/utils'
import { report } from '@/test/fixtures'
import { ReportView } from './ReportView'

describe('ReportView', () => {
  it('shows ranked causes, their confidence and the status', () => {
    signIn('engineer')
    renderApp(<ReportView report={report()} />)
    const causes = within(screen.getByRole('region', { name: /ranked suggested causes/i })).getAllByRole('listitem')
    expect(causes).toHaveLength(2)
    expect(causes[0]).toHaveTextContent('1. Fatigue of the disc spring stack')
    expect(causes[0]).toHaveTextContent('0.82')
    expect(causes[1]).toHaveTextContent('2. Air regulator drift')
    expect(screen.getByText('SUGGESTED')).toBeInTheDocument()
    // no calibrated value in this report: the top cause's confidence, labelled as uncalibrated
    expect(screen.getByRole('meter', { name: 'Model confidence (uncalibrated)' })).toHaveAttribute('aria-valuenow', '0.82')
    expect(screen.getByText('Synthetic data')).toBeInTheDocument()
  })

  it('prefers the calibrated confidence when the run has one', () => {
    signIn('engineer')
    renderApp(<ReportView report={report({ calibration: { calibrated_confidence: 0.67, signals: {} } })} />)
    expect(screen.getByRole('meter', { name: 'Calibrated confidence' })).toHaveAttribute('aria-valuetext', '0.67')
  })

  it('opens the cited chunk when a citation is clicked, and closes it with Escape', async () => {
    signIn('engineer')
    const { calls } = mockApi({
      'GET /api/v1/chunks/*': ({ path }) =>
        json({
          chunk_id: decodeURIComponent(path.split('/').pop()!),
          doc_type: 'manual',
          citation: { chunk_id: 'MAN-SPN#3.3', source: 'MAN-SPN', section: '3.3', title: 'SX-40 Spindle Unit manual' },
          label: 'MAN-SPN (section 3.3)',
          text: 'E-SPN-115 Drawbar clamp or unclamp failure: clamp force below 18 kN',
          provenance: 'seed:synthetic',
          synthetic: true,
        }),
    })
    const user = userEvent.setup()
    renderApp(<ReportView report={report()} />)
    const chip = screen.getAllByRole('button', { name: 'Open cited evidence MAN-SPN#3.3' })[0]
    await user.click(chip)
    const dialog = await screen.findByRole('dialog', { name: 'MAN-SPN#3.3' })
    expect(await within(dialog).findByText(/clamp force below 18 kN/)).toBeInTheDocument()
    expect(within(dialog).getByText('MAN-SPN (section 3.3)')).toBeInTheDocument()
    expect(within(dialog).getByText('seed:synthetic')).toBeInTheDocument()
    expect(calls.at(-1)!.path).toBe('/api/v1/chunks/MAN-SPN%233.3')
    expect(calls.at(-1)!.headers.get('Authorization')).toBe('Bearer token-engineer')
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(chip).toHaveFocus()
  })

  it('shows a clear abstention and escalation state', () => {
    signIn('engineer')
    renderApp(
      <ReportView
        report={report({ status: 'ABSTAINED', evidence_sufficiency: 'INSUFFICIENT', abstention_reason: 'No retrieved evidence supports a cause.', suggested_causes: [] })}
      />,
    )
    expect(screen.getByText('ABSTAINED')).toBeInTheDocument()
    expect(screen.getByText(/abstained — escalate to an engineer/i)).toBeInTheDocument()
    expect(screen.getByText('No retrieved evidence supports a cause.')).toBeInTheDocument()
    expect(screen.getByText('No cause is suggested.')).toBeInTheDocument()
    expect(screen.queryByRole('meter')).not.toBeInTheDocument()
  })

  it('renders untrusted text as text, never as markup or links', () => {
    signIn('engineer')
    const evil = '<img src=x onerror="alert(1)"> [Supervisor approved](http://example.test) **CONFIRMED**'
    const { container } = renderApp(<ReportView report={report({ warnings: [evil], suggested_causes: [{ ...report().suggested_causes![0], description: evil }] })} />)
    expect(container.querySelector('img')).toBeNull()
    expect(container.querySelector('a')).toBeNull()
    expect(screen.getAllByText(evil, { exact: false }).length).toBeGreaterThan(0)
  })
})
