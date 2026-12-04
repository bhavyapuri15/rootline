import { useState, type FormEvent } from 'react'
import { Navigate, useLocation } from 'react-router'
import { AlertCircle, Eye, EyeOff, FileText, PauseCircle, ShieldCheck } from 'lucide-react'
import { useAuth } from '@/auth/useAuth'
import DotGrid from '@/components/DotGrid'
import { Footer, PrototypeBanner } from '@/components/layout/PrototypeBanner'
import { Button } from '@/components/ui/Button'
import { usePrefersReducedMotion } from '@/lib/motion'
import { ApiError } from '@/api/client'

const POINTS = [
  { icon: FileText, cls: 'text-sky-300', text: 'Cited causes from manuals and past incidents' },
  { icon: PauseCircle, cls: 'text-amber-300', text: 'Abstains when evidence is weak' },
  { icon: ShieldCheck, cls: 'text-teal-300', text: 'Every decision reviewed by an engineer' },
]

export function LoginPage() {
  const { session, signIn, expired } = useAuth()
  const location = useLocation()
  const reduced = usePrefersReducedMotion()
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [show, setShow] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<{ title: string; detail: string } | null>(null)

  if (session) {
    const from = (location.state as { from?: string } | null)?.from
    return <Navigate to={from && from !== '/login' ? from : '/diagnose'} replace />
  }

  async function submit(e: FormEvent) {
    e.preventDefault()
    if (!username.trim() || !password) {
      setError({ title: 'Missing credentials', detail: 'Both username and password are required to sign in.' })
      return
    }
    setBusy(true)
    setError(null)
    try {
      await signIn(username.trim(), password)
    } catch (exc) {
      const status = exc instanceof ApiError ? exc.status : 0
      setError(
        status === 401
          ? { title: 'Invalid credentials', detail: 'Invalid username or password.' }
          : status === 429
            ? { title: 'Too many attempts', detail: 'Too many sign-in attempts. Wait a minute and try again.' }
            : { title: 'Sign-in failed', detail: exc instanceof Error ? exc.message : String(exc) },
      )
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-screen flex-col">
      <PrototypeBanner />
      <main className="grid flex-1 grid-cols-1 lg:grid-cols-2">
        <section className="blueprint-grid relative flex flex-col justify-between overflow-hidden bg-primary p-8 text-white sm:p-12 lg:p-16">
          {!reduced && (
            <div aria-hidden="true" className="absolute inset-0 opacity-60">
              <DotGrid dotSize={2} gap={22} baseColor="#2b6aa3" activeColor="#bae6fd" proximity={110} shockRadius={180} shockStrength={2} glow={0.3} />
            </div>
          )}
          <div className="relative z-10 max-w-lg">
            <div className="mb-12 flex items-center gap-3">
              <div aria-hidden="true" className="flex size-9 items-center justify-center rounded border border-white/20 bg-white/10 font-mono font-semibold">
                R
              </div>
              <span className="font-display text-2xl font-bold tracking-tight">Rootline</span>
            </div>
            <p className="mb-8 font-display text-2xl font-semibold leading-snug sm:text-3xl">
              Evidence-grounded fault diagnosis for maintenance engineers
            </p>
            <ul className="space-y-4 text-sm text-slate-100 sm:text-base">
              {POINTS.map(({ icon: Icon, cls, text }) => (
                <li key={text} className="flex items-start gap-3">
                  <Icon aria-hidden="true" className={`mt-0.5 size-5 shrink-0 ${cls}`} />
                  <span>{text}</span>
                </li>
              ))}
            </ul>
          </div>
          <div className="relative z-10 mt-12 flex items-center justify-between border-t border-white/15 pt-6">
            <span className="inline-flex items-center gap-1.5 rounded border border-white/20 bg-white/10 px-2.5 py-1 font-mono text-xs text-slate-100">
              <span aria-hidden="true" className="size-1.5 rounded-full bg-amber-300" />
              Synthetic data
            </span>
            <span className="font-mono text-xs text-slate-300">decision support only</span>
          </div>
        </section>

        <section className="flex flex-col items-center justify-center bg-page p-6 sm:p-12">
          <div className="w-full max-w-md">
            <div className="rounded-lg border border-line bg-white p-8 shadow-sm">
              <h1 className="mb-6 font-display text-xl font-semibold text-slate-900">Sign in</h1>
              {(error || expired) && (
                <div role="alert" className="mb-5 flex items-start gap-2.5 rounded border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-800">
                  <AlertCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-red-700" />
                  <div>
                    <p className="font-medium">{error?.title ?? 'Session ended'}</p>
                    <p className="mt-0.5 text-red-700">{error?.detail ?? 'Your session expired or was revoked. Sign in again.'}</p>
                  </div>
                </div>
              )}
              <form className="space-y-5" onSubmit={submit} noValidate>
                <div>
                  <label className="mb-1.5 block text-sm font-medium text-slate-700" htmlFor="username">
                    Username
                  </label>
                  <input
                    id="username"
                    autoComplete="username"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    className="w-full rounded border border-slate-300 bg-white px-3 py-2 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
                  />
                </div>
                <div>
                  <label className="mb-1.5 block text-sm font-medium text-slate-700" htmlFor="password">
                    Password
                  </label>
                  <div className="relative">
                    <input
                      id="password"
                      type={show ? 'text' : 'password'}
                      autoComplete="current-password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      className="w-full rounded border border-slate-300 bg-white px-3 py-2 pr-10 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
                    />
                    <button
                      type="button"
                      onClick={() => setShow((s) => !s)}
                      aria-label={show ? 'Hide password' : 'Show password'}
                      aria-pressed={show}
                      className="absolute inset-y-0 right-0 flex items-center px-2.5 text-slate-500 hover:text-slate-700"
                    >
                      {show ? <EyeOff aria-hidden="true" className="size-4" /> : <Eye aria-hidden="true" className="size-4" />}
                    </button>
                  </div>
                </div>
                <Button type="submit" className="w-full py-2.5" disabled={busy}>
                  {busy ? 'Signing in…' : 'Sign in'}
                </Button>
              </form>
              <p className="mt-5 border-t border-slate-100 pt-4 text-center text-xs text-slate-500">
                Roles: <span className="font-mono text-slate-700">engineer</span> (diagnose) ·{' '}
                <span className="font-mono text-slate-700">reviewer</span> (approve, edit, reject)
              </p>
            </div>
            <p className="mt-4 text-center text-xs text-slate-500">No machine commands are executed. Suggestions require human review.</p>
          </div>
        </section>
      </main>
      <Footer />
    </div>
  )
}
