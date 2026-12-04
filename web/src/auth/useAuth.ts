import { createContext, useContext } from 'react'
import type { Role } from '@/api/types'

export interface Session {
  token: string
  username: string
  role: Role
  expiresAt: number
}

export interface AuthState {
  session: Session | null
  isReviewer: boolean
  signIn: (username: string, password: string) => Promise<void>
  signOut: () => void
  /** Set when the server ended the session (expired or revoked token). */
  expired: boolean
}

export const AuthContext = createContext<AuthState | null>(null)

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth outside AuthProvider')
  return ctx
}
