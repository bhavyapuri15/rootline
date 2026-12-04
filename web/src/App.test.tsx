import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { App } from './App'
import { json, mockApi, renderApp, signIn } from '@/test/utils'

const EMPTY = { 'GET /api/v1/*': () => json([]) }

describe('App', () => {
  it.each(['/diagnose', '/knowledge-base', '/runs', '/evaluation', '/login'])('shows the prototype banner on %s', async (route) => {
    signIn('reviewer')
    mockApi(EMPTY)
    renderApp(<App />, { route })
    const banner = await screen.findByRole('note', { name: 'Prototype notice' })
    expect(banner).toHaveTextContent('Prototype — decision support only')
  })

  it.each(['/diagnose', '/knowledge-base', '/runs', '/evaluation'])('labels synthetic data on %s', async (route) => {
    signIn('engineer')
    mockApi(EMPTY)
    renderApp(<App />, { route })
    expect(await screen.findByRole('heading', { level: 1 })).toBeInTheDocument()
    expect(within(screen.getByRole('main')).getAllByText(/Synthetic/).length).toBeGreaterThan(0)
  })

  it('sends signed-out users to the sign-in page and refuses bad passwords', async () => {
    mockApi({ 'POST /api/v1/auth/token': () => json({ detail: 'invalid username or password' }, 401) })
    const user = userEvent.setup()
    renderApp(<App />, { route: '/knowledge-base' })
    expect(await screen.findByRole('heading', { name: 'Sign in' })).toBeInTheDocument()
    expect(screen.queryByRole('navigation', { name: 'Primary' })).not.toBeInTheDocument()
    await user.type(screen.getByLabelText('Username'), 'r.view')
    await user.type(screen.getByLabelText('Password'), 'wrong-password')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid username or password.')
    expect(sessionStorage.getItem('rootline.session')).toBeNull()
  })

  it('signs in, returns to the requested page and shows the role', async () => {
    const { calls } = mockApi({
      'POST /api/v1/auth/token': () => json({ access_token: 'jwt-1', token_type: 'bearer', expires_in: 3600, username: 'r.view', role: 'reviewer' }),
      ...EMPTY,
    })
    const user = userEvent.setup()
    renderApp(<App />, { route: '/knowledge-base' })
    await user.type(await screen.findByLabelText('Username'), 'r.view')
    await user.type(screen.getByLabelText('Password'), 'reviewer-pass-1')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('heading', { name: 'Knowledge base' })).toBeInTheDocument()
    expect(screen.getByLabelText('role: reviewer')).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: 'Audit log' })).toBeInTheDocument()
    expect(calls.find((c) => c.path === '/api/v1/incidents')!.headers.get('Authorization')).toBe('Bearer jwt-1')
  })

  it('hides reviewer-only views from engineers', async () => {
    signIn('engineer')
    mockApi(EMPTY)
    renderApp(<App />, { route: '/knowledge-base' })
    expect(await screen.findByRole('heading', { name: 'Knowledge base' })).toBeInTheDocument()
    expect(screen.queryByRole('tab', { name: 'Audit log' })).not.toBeInTheDocument()
  })

  it('shows an error, not a crash, when the API cannot be reached', async () => {
    signIn('reviewer')
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))))
    renderApp(<App />, { route: '/knowledge-base' })
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Could not load incidents')
    expect(alert).toHaveTextContent('The Rootline API could not be reached.')
    expect(within(alert).getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })

  it('signs out when the API rejects the token', async () => {
    signIn('reviewer')
    mockApi({ 'GET /api/v1/*': () => json({ detail: 'token expired' }, 401) })
    renderApp(<App />, { route: '/runs' })
    expect(await screen.findByRole('heading', { name: 'Sign in' })).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent('Session ended')
  })

  it('moves between pages with the keyboard', async () => {
    signIn('engineer')
    mockApi(EMPTY)
    const user = userEvent.setup()
    renderApp(<App />, { route: '/diagnose' })
    await screen.findByRole('heading', { name: 'Diagnose an incident' })
    const nav = screen.getByRole('navigation', { name: 'Primary' })
    within(nav).getByRole('link', { name: 'Evaluation' }).focus()
    await user.keyboard('{Enter}')
    expect(await screen.findByRole('heading', { name: 'Evaluation' })).toBeInTheDocument()
    expect(screen.getByText('No logged evaluation runs')).toBeInTheDocument()
  })
})
