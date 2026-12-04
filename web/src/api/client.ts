/**
 * The typed /api/v1 client (openapi-fetch over the generated schema.d.ts). The bearer token comes from
 * the auth session; a 401 signs the user out. Same origin only: the dev server and the web
 * container's nginx proxy /api to the API.
 */
import createClient, { type Middleware } from 'openapi-fetch'
import type { paths } from './schema'

export const API_BASE = '/api/v1'

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

let token: string | null = null
let onUnauthorized: (() => void) | null = null

export function setSession(next: string | null, unauthorized?: () => void): void {
  token = next
  onUnauthorized = unauthorized ?? null
}

export function authHeaders(): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {}
}

/** Called for every response: a 401 while signed in ends the session (expired or revoked token). */
export function checkUnauthorized(status: number): void {
  if (status === 401 && token) onUnauthorized?.()
}

const auth: Middleware = {
  onRequest({ request }) {
    if (token) request.headers.set('Authorization', `Bearer ${token}`)
    return request
  },
  onResponse({ response }) {
    checkUnauthorized(response.status)
    return response
  },
}

// paths carry the /api/v1 prefix; fetch is looked up per call (tests replace globalThis.fetch)
export const api = createClient<paths>({ baseUrl: window.location.origin, fetch: (req) => globalThis.fetch(req) })
api.use(auth)

/** The message to show for an API error body ({detail: string | [{msg}]}) or a network failure. */
export function errorMessage(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null | undefined)?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (typeof d === 'object' && d && 'msg' in d ? String((d as { msg: unknown }).msg) : String(d)))
      .join('; ')
  }
  return status === 0 ? 'The Rootline API could not be reached.' : `Request failed (${status}).`
}

/** Unwrap an openapi-fetch result: the data, or an ApiError with the server's message. */
export async function unwrap<T>(
  call: Promise<{ data?: T; error?: unknown; response: Response }>,
): Promise<T> {
  let result: { data?: T; error?: unknown; response: Response }
  try {
    result = await call
  } catch {
    throw new ApiError(0, errorMessage(0, null))
  }
  const { data, error, response } = result
  if (!response.ok || data === undefined) throw new ApiError(response.status, errorMessage(response.status, error))
  return data
}
