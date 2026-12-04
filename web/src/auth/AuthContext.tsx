/**
 * Signed-in user (JWT from POST /auth/token). The token lives in sessionStorage: it survives a reload
 * of the tab but not closing it, and it expires on the server after its TTL. A 401 signs out.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { api, setSession, unwrap } from '@/api/client'
import { AuthContext, type Session } from './useAuth'

const KEY = 'rootline.session'

function load(): Session | null {
  try {
    const raw = sessionStorage.getItem(KEY)
    const s = raw ? (JSON.parse(raw) as Session) : null
    return s && s.expiresAt > Date.now() && (s.role === 'engineer' || s.role === 'reviewer') ? s : null
  } catch {
    return null
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient()
  const [session, setState] = useState<Session | null>(load)
  const [expired, setExpired] = useState(false)

  const signOut = useCallback(() => {
    sessionStorage.removeItem(KEY)
    setSession(null)
    setState(null)
    queryClient.clear()
  }, [queryClient])

  // set synchronously so the first queries of a restored session carry the token
  setSession(session?.token ?? null, () => {
    setExpired(true)
    signOut()
  })

  useEffect(() => {
    if (!session) return
    const left = session.expiresAt - Date.now()
    const timer = window.setTimeout(() => {
      setExpired(true)
      signOut()
    }, Math.max(0, Math.min(left, 2 ** 31 - 1)))
    return () => window.clearTimeout(timer)
  }, [session, signOut])

  const signIn = useCallback(async (username: string, password: string) => {
    const body = await unwrap(api.POST('/api/v1/auth/token', { body: { username, password } }))
    const next: Session = {
      token: body.access_token,
      username: body.username,
      role: body.role,
      expiresAt: Date.now() + body.expires_in * 1000,
    }
    sessionStorage.setItem(KEY, JSON.stringify(next))
    setExpired(false)
    setState(next)
  }, [])

  const value = useMemo(
    () => ({ session, isReviewer: session?.role === 'reviewer', signIn, signOut, expired }),
    [session, signIn, signOut, expired],
  )
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
