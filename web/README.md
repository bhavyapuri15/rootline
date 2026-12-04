# Rootline web client

React + TypeScript + Vite + Tailwind + Recharts client for the Rootline API (`/api/v1`). Prototype,
decision support only; every page shows synthetic or public research data and says so.

| Page | Route | API |
|---|---|---|
| Sign in | `/login` | `POST /auth/token` (JWT; role-aware UI) |
| Diagnose | `/diagnose` | `POST /diagnose/stream` (server-sent events), `/reports/{id}/approve·edit·reject`, `/chunks/{id}` |
| Knowledge base | `/knowledge-base` | `/incidents`, `/documents`, `/search`, `/audit` (reviewers) |
| Run trace | `/runs/:runId` | `/runs`, `/runs/{id}` |
| Evaluation | `/evaluation` | `/eval/runs`, `/eval/runs/{name}` (logged runs in `eval/results/` only) |

```bash
npm ci
npm run dev          # http://127.0.0.1:5173, proxies /api to the API on 127.0.0.1:8000 (`make up`)
npm run lint && npm run typecheck && npm test
npm run e2e          # Playwright against the running stack (see below)
```

**Typed client.** `src/api/schema.d.ts` is generated from `openapi.json`
(`python scripts/export_openapi.py` at the repo root, then `npm run gen:api`); `tests/test_api.py`
fails when `openapi.json` is out of date.

**Design.** Layout, spacing, colours and type follow the design exports in `design/mockups/`; the
tokens live in `tailwind.config.ts`. Deviations are listed in `docs/DECISIONS.md` (D43–D48).

**React Bits.** `src/components/CountUp.tsx`, `SpotlightCard.tsx` and `DotGrid.tsx` were added with
`npx shadcn@latest add @react-bits/<Name>-TS-TW` and are kept unmodified (MIT + Commons Clause; see
`docs/DECISIONS.md`). They are accents only: metric cards and the sign-in panel, never tables,
reports, citations or review controls, and they stop animating under `prefers-reduced-motion`.

**End-to-end test.** `e2e/approve.spec.ts` signs in as the reviewer, runs a diagnosis and approves it.
It needs the stack (`make up`, which serves this client on http://127.0.0.1:8080) and the local
model, and reads the reviewer password from `ROOTLINE_SEED_REVIEWER_PASSWORD` (`.env`):
`make e2e` from the repo root.
