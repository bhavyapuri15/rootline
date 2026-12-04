import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { json, mockApi, renderApp, signIn, sse } from '@/test/utils'
import { ev, report, result } from '@/test/fixtures'
import { DiagnosePage } from './DiagnosePage'

const TRACE = [
  ev('decision', 'start', 0),
  ev('node', 'parse_incident', 0.2),
  ev('node', 'check_missing_info', 0),
  ev('tool', 'hybrid.search', 3396.8, { retrieved_ids: ['MAN-SPN#3.3'] }),
  ev('node', 'retrieve', 3433.2),
  ev('node', 'generate_diagnosis', 17096.9),
  ev('node', 'verify', 10554.8),
  ev('node', 'finalize', 0.7),
]

describe('Diagnose page', () => {
  it('streams progress node by node, shows the report and lets a reviewer approve it', async () => {
    signIn('reviewer')
    const { calls } = mockApi({
      'POST /api/v1/diagnose/stream': () => sse([...TRACE.map((e) => ['trace', e] as [string, unknown]), ['result', result()]]),
      'POST /api/v1/reports/RPT-0001/approve': () =>
        json({ report: report({ status: 'CONFIRMED', confirmed_cause_id: 'RC-SPN-DRAWBAR-SPRING', reviewed_by: 'r.view' }), incident: { incident_id: 'INC-0071', trusted: true, symptoms: [], synthetic: true }, added_to_knowledge_base: ['INC-0071'] }),
    })
    const user = userEvent.setup()
    renderApp(<DiagnosePage />)
    expect(screen.getByText('No report yet')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Fill in a synthetic example' }))
    await user.click(screen.getByRole('button', { name: /run diagnosis/i }))

    const progress = screen.getByRole('region', { name: 'Agent progress' })
    await waitFor(() => expect(within(progress).getByText('finalize')).toBeInTheDocument())
    expect(within(progress).getAllByRole('listitem').map((li) => li.textContent)).toEqual(
      expect.arrayContaining([expect.stringContaining('parse_incident'), expect.stringContaining('retrieve3.43 s'), expect.stringContaining('verify10.55 s')]),
    )
    expect(within(progress).getByText('6 steps')).toBeInTheDocument()
    expect(within(progress).getByText('1 tool and model calls')).toBeInTheDocument()

    // the request: JSON with the example's fields and one symptom per entry
    expect(calls[0].body).toMatchObject({ machine_id: 'CNC-SP-03', error_code: 'E-SPN-115', symptoms: ['drawbar force gauge reads 15 kN', 'tools pulling out during heavy cuts', 'unclamping works normally'] })
    expect(calls[0].headers.get('Accept')).toBe('text/event-stream')

    const reportCard = screen.getByRole('region', { name: 'Report' })
    expect(within(reportCard).getByText('SUGGESTED')).toBeInTheDocument()
    expect(within(reportCard).getByText('RC-SPN-DRAWBAR-SPRING')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'RUN-0001' })).toHaveAttribute('href', '/runs/RUN-0001')

    await user.type(within(reportCard).getByLabelText('Resolution (required to approve or edit)'), 'Replaced the disc spring stack')
    await user.click(within(reportCard).getByRole('button', { name: /approve/i }))
    expect(await within(reportCard).findByText(/Trusted incident INC-0071 was added/)).toBeInTheDocument()
    expect(within(reportCard).getByText('CONFIRMED')).toBeInTheDocument()
  })

  it('asks the follow-up questions and continues with the answers', async () => {
    signIn('engineer')
    let n = 0
    const { calls } = mockApi({
      'POST /api/v1/diagnose/stream': () => {
        n += 1
        return n === 1
          ? sse([
              ['trace', ev('node', 'parse_incident', 1)],
              ['trace', ev('node', 'check_missing_info', 1)],
              [
                'result',
                result({
                  outcome: 'NEEDS_INFO',
                  report: null,
                  follow_up_questions: ['Which machine raised the alarm?', 'Which error code is shown?', 'What did you observe?'],
                  follow_up_fields: ['machine_id', 'error_code', 'symptoms'],
                }),
              ],
            ])
          : sse([['result', result()]])
      },
    })
    const user = userEvent.setup()
    renderApp(<DiagnosePage />)
    await user.type(screen.getByLabelText('Description'), 'It broke')
    await user.click(screen.getByRole('button', { name: /run diagnosis/i }))
    expect(await screen.findByText('More information needed')).toBeInTheDocument()
    await user.type(screen.getByLabelText('1. Which machine raised the alarm?'), 'CNC-SP-03')
    await user.type(screen.getByLabelText('2. Which error code is shown?'), 'E-SPN-115')
    await user.type(screen.getByLabelText('3. What did you observe?'), 'tools pulling out')
    await user.click(screen.getByRole('button', { name: /submit answers/i }))
    expect(await screen.findByText('Waiting for a reviewer: only users with the reviewer role can approve, edit or reject a report.')).toBeInTheDocument()
    expect(calls[1].body).toMatchObject({ machine_id: 'CNC-SP-03', error_code: 'E-SPN-115', description: 'It broke', symptoms: ['tools pulling out'] })
    // the answers are copied into the form
    expect(screen.getByLabelText('Machine ID')).toHaveValue('CNC-SP-03')
    expect(screen.getByLabelText('Symptom 1')).toHaveValue('tools pulling out')
  })

  it('sends uploads as a multipart form and shows a stream error', async () => {
    signIn('engineer')
    const { calls } = mockApi({ 'POST /api/v1/diagnose/stream': () => sse([['error', { status: 415, detail: 'notes.log: not a text file' }]]) })
    const user = userEvent.setup()
    renderApp(<DiagnosePage />)
    await user.upload(screen.getByLabelText('Upload logs or notes'), new File(['E ALARM E-SPN-115'], 'notes.log', { type: 'text/plain' }))
    expect(screen.getByRole('list', { name: 'Files to upload' })).toHaveTextContent('notes.log')
    await user.click(screen.getByRole('button', { name: /run diagnosis/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent('notes.log: not a text file')
    const form = calls[0].body as FormData
    expect(form).toBeInstanceOf(FormData)
    expect((form.get('files') as File).name).toBe('notes.log')
  })

  it('refuses files the API would reject before sending them', async () => {
    signIn('engineer')
    const user = userEvent.setup({ applyAccept: false })
    renderApp(<DiagnosePage />)
    await user.upload(screen.getByLabelText('Upload logs or notes'), new File(['MZ'], 'tool.exe'))
    expect(screen.getByRole('alert')).toHaveTextContent('tool.exe: only .txt .log .md .csv .json .pdf files are accepted')
    expect(screen.queryByRole('list', { name: 'Files to upload' })).not.toBeInTheDocument()
  })
})
