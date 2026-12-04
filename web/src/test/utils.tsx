import type { ReactElement } from 'react'
import { render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { vi } from 'vitest'
import type { Role } from '@/api/types'
import { AuthProvider } from '@/auth/AuthContext'
import { CitationProvider } from '@/components/citations/CitationDrawer'

export function signIn(role: Role, username = role === 'reviewer' ? 'r.view' : 'e.ng') {
  sessionStorage.setItem('rootline.session', JSON.stringify({ token: `token-${role}`, username, role, expiresAt: Date.now() + 3_600_000 }))
}

export function renderApp(ui: ReactElement, { route = '/' }: { route?: string } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[route]}>
        <AuthProvider>
          <CitationProvider>{ui}</CitationProvider>
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

export type Handler = (req: { method: string; path: string; url: URL; body: unknown; headers: Headers }) => Response | Promise<Response>

export function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

/** A server-sent event response from a list of [event, data] pairs (with a keep-alive comment). */
export function sse(events: [string, unknown][]): Response {
  const text = ': keep-alive\n\n' + events.map(([e, d]) => `event: ${e}\ndata: ${JSON.stringify(d)}\n\n`).join('')
  const bytes = new TextEncoder().encode(text)
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      // split mid-message to exercise the parser's buffering
      const cut = Math.floor(bytes.length / 2)
      c.enqueue(bytes.slice(0, cut))
      c.enqueue(bytes.slice(cut))
      c.close()
    },
  })
  return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
}

/** Replace fetch with a router over `routes` ("METHOD /path" -> handler); records every call. */
export function mockApi(routes: Record<string, Handler>) {
  const calls: { method: string; path: string; body: unknown; headers: Headers }[] = []
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const req = input instanceof Request ? input : new Request(new URL(String(input), window.location.origin), init)
    const url = new URL(req.url)
    let body: unknown = null
    const ctype = req.headers.get('content-type') ?? ''
    if (req.method !== 'GET') {
      if (ctype.includes('application/json')) body = await req.clone().json()
      else if (init?.body instanceof FormData) body = init.body
    }
    calls.push({ method: req.method, path: url.pathname, body, headers: req.headers })
    const key = `${req.method} ${url.pathname}`
    const handler = routes[key] ?? Object.entries(routes).find(([k]) => k.endsWith('*') && key.startsWith(k.slice(0, -1)))?.[1]
    if (!handler) return json({ detail: `no mock for ${key}` }, 404)
    return handler({ method: req.method, path: url.pathname, url, body, headers: req.headers })
  })
  vi.stubGlobal('fetch', fetchMock)
  return { calls, fetchMock }
}
