import type { ReactNode } from 'react'
import { NavLink } from 'react-router'
import { BookOpen, FileCheck2, LogOut, Network, Stethoscope } from 'lucide-react'
import { useAuth } from '@/auth/useAuth'
import { CitationProvider } from '@/components/citations/CitationDrawer'
import { cn } from '@/lib/utils'
import { Footer, PrototypeBanner } from './PrototypeBanner'

const NAV = [
  { to: '/diagnose', label: 'Diagnose', icon: Stethoscope },
  { to: '/knowledge-base', label: 'Knowledge Base', icon: BookOpen },
  { to: '/runs', label: 'Run Trace', icon: Network },
  { to: '/evaluation', label: 'Evaluation', icon: FileCheck2 },
]

export function AppShell({ children }: { children: ReactNode }) {
  const { session, signOut } = useAuth()
  return (
    <CitationProvider>
      <div className="flex min-h-screen flex-col">
        <a href="#main" className="sr-only z-50 rounded bg-white px-3 py-2 text-sm text-primary focus:not-sr-only focus:absolute focus:left-2 focus:top-2">
          Skip to content
        </a>
        <PrototypeBanner />
        <div className="flex min-h-0 flex-1 flex-col md:flex-row">
          <aside className="flex shrink-0 flex-col justify-between border-b border-line bg-white md:w-sidebar md:border-b-0 md:border-r">
            <div>
              <div className="flex h-header items-center gap-2.5 border-b border-line px-5">
                <div aria-hidden="true" className="flex size-7 items-center justify-center rounded bg-primary font-mono text-sm font-semibold text-white">
                  R
                </div>
                <span className="font-display text-base font-bold tracking-tight text-slate-900">Rootline</span>
              </div>
              <nav aria-label="Primary" className="flex gap-1 overflow-x-auto p-3 md:flex-col">
                {NAV.map(({ to, label, icon: Icon }) => (
                  <NavLink
                    key={to}
                    to={to}
                    className={({ isActive }) =>
                      cn(
                        'flex items-center gap-2.5 whitespace-nowrap rounded border px-3 py-2 text-sm font-medium transition-colors',
                        isActive
                          ? 'border-primary/20 bg-primary/10 text-primary'
                          : 'border-transparent text-slate-600 hover:bg-slate-100 hover:text-slate-900',
                      )
                    }
                  >
                    <Icon aria-hidden="true" className="size-5" />
                    {label}
                  </NavLink>
                ))}
              </nav>
            </div>
            {session && (
              <div className="border-t border-line p-3">
                <div className="flex items-center justify-between gap-2 rounded border border-line bg-slate-50 px-2 py-1.5">
                  <div className="flex min-w-0 items-center gap-2">
                    <div aria-hidden="true" className="flex size-6 shrink-0 items-center justify-center rounded-full bg-slate-200 text-xs font-semibold uppercase text-slate-700">
                      {session.username.slice(0, 2)}
                    </div>
                    <span className="truncate font-mono text-xs font-medium text-slate-800" title={session.username}>
                      {session.username}
                    </span>
                  </div>
                  <span className="rounded bg-slate-200/80 px-1.5 py-0.5 text-micro font-medium text-slate-700" aria-label={`role: ${session.role}`}>
                    {session.role}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={signOut}
                  className="mt-2 flex w-full items-center gap-2 rounded px-2 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                >
                  <LogOut aria-hidden="true" className="size-4" />
                  Sign out
                </button>
              </div>
            )}
          </aside>
          <div className="flex min-w-0 flex-1 flex-col">
            <main id="main" tabIndex={-1} className="mx-auto w-full max-w-content flex-1 px-6 py-6 focus:outline-none">
              {children}
            </main>
            <Footer />
          </div>
        </div>
      </div>
    </CitationProvider>
  )
}
