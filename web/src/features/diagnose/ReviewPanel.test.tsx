import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { json, mockApi, renderApp, signIn } from '@/test/utils'
import { report } from '@/test/fixtures'
import { ReviewPanel } from './ReviewPanel'

const confirmed = () =>
  json({
    report: report({ status: 'CONFIRMED', confirmed_cause_id: 'RC-SPN-DRAWBAR-SPRING', human_resolution: 'Replaced the disc spring stack', reviewed_by: 'r.view' }),
    incident: { incident_id: 'INC-0071', trusted: true, symptoms: [], synthetic: true },
    added_to_knowledge_base: ['INC-0071'],
  })

describe('ReviewPanel', () => {
  it('lets a reviewer approve the top suggestion with a resolution', async () => {
    signIn('reviewer')
    const { calls } = mockApi({ 'POST /api/v1/reports/RPT-0001/approve': confirmed })
    const onReviewed = vi.fn()
    const user = userEvent.setup()
    renderApp(<ReviewPanel report={report()} onReviewed={onReviewed} />)
    expect(screen.getByText('r.view')).toBeInTheDocument()
    // the API requires a resolution to approve (ApproveRequest.resolution, min_length 1)
    expect(screen.getByRole('button', { name: /approve/i })).toBeDisabled()
    await user.type(screen.getByLabelText('Resolution (required to approve or edit)'), 'Replaced the disc spring stack')
    await user.click(screen.getByRole('button', { name: /approve/i }))
    expect(await screen.findByRole('status')).toHaveTextContent(
      'Saved: the report is now CONFIRMED. Trusted incident INC-0071 was added to the knowledge base.',
    )
    expect(calls[0].body).toEqual({ resolution: 'Replaced the disc spring stack', comment: '' }) // the API's types: strings, never null
    expect(calls[0].headers.get('Authorization')).toBe('Bearer token-reviewer')
    expect(onReviewed).toHaveBeenCalledWith(expect.objectContaining({ added_to_knowledge_base: ['INC-0071'] }))
  })

  it('shows engineers that a reviewer must decide, with no review controls', () => {
    signIn('engineer')
    renderApp(<ReviewPanel report={report()} onReviewed={() => {}} />)
    expect(screen.getByText(/Waiting for a reviewer/)).toBeInTheDocument()
    for (const name of [/approve/i, /^edit/i, /reject/i]) expect(screen.queryByRole('button', { name })).not.toBeInTheDocument()
  })

  it('requires a reason before rejecting', async () => {
    signIn('reviewer')
    const { calls } = mockApi({ 'POST /api/v1/reports/RPT-0001/reject': () => json({ report: report({ status: 'REJECTED' }), incident: null, added_to_knowledge_base: [] }) })
    const user = userEvent.setup()
    renderApp(<ReviewPanel report={report()} onReviewed={() => {}} />)
    await user.click(screen.getByRole('button', { name: /reject/i }))
    const confirm = screen.getByRole('button', { name: 'Confirm reject' })
    expect(confirm).toBeDisabled()
    await user.type(screen.getByLabelText('Reason for rejecting (required)'), 'Wrong machine')
    await user.click(confirm)
    expect(await screen.findByRole('status')).toHaveTextContent('Saved: the report is now REJECTED.')
    expect(calls[0].body).toEqual({ comment: 'Wrong machine' })
  })

  it('records an edited cause and validates its ID', async () => {
    signIn('reviewer')
    const { calls } = mockApi({ 'POST /api/v1/reports/RPT-0001/edit': confirmed })
    const user = userEvent.setup()
    renderApp(<ReviewPanel report={report()} onReviewed={() => {}} />)
    await user.type(screen.getByLabelText('Resolution (required to approve or edit)'), 'Replaced the air regulator')
    await user.click(screen.getByRole('button', { name: /^edit/i }))
    const id = screen.getByLabelText('Cause ID (optional)')
    await user.clear(id)
    await user.type(id, 'not an id')
    expect(screen.getByRole('button', { name: 'Save edited cause' })).toBeDisabled()
    await user.clear(id)
    await user.type(id, 'rc-pne-regulator-drift')
    await user.click(screen.getByRole('button', { name: 'Save edited cause' }))
    await screen.findByRole('status')
    expect(calls[0].body).toEqual({ resolution: 'Replaced the air regulator', comment: '', confirmed_cause_id: 'RC-PNE-REGULATOR-DRIFT', confirmed_cause: 'Fatigue of the disc spring stack' })
  })

  it('shows the API error when a decision is not saved', async () => {
    signIn('reviewer')
    mockApi({ 'POST /api/v1/reports/RPT-0001/approve': () => json({ detail: 'report RPT-0001 was already reviewed' }, 409) })
    const user = userEvent.setup()
    renderApp(<ReviewPanel report={report()} onReviewed={() => {}} />)
    await user.type(screen.getByLabelText('Resolution (required to approve or edit)'), 'Fixed')
    await user.click(screen.getByRole('button', { name: /approve/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent('report RPT-0001 was already reviewed')
  })

  it('offers no approval when there is no suggestion, and none for reviewed reports', () => {
    signIn('reviewer')
    const { unmount } = renderApp(<ReviewPanel report={report({ status: 'ABSTAINED', suggested_causes: [] })} onReviewed={() => {}} />)
    expect(screen.getByRole('button', { name: /approve/i })).toBeDisabled()
    expect(screen.getByText(/Use Edit to record the cause you found/)).toBeInTheDocument()
    unmount()
    renderApp(<ReviewPanel report={report({ status: 'CONFIRMED' })} onReviewed={() => {}} />)
    expect(screen.getByText('This report has been reviewed.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /approve/i })).not.toBeInTheDocument()
  })
})
