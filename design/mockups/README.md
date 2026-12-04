# Design mock-ups (visual spec for the web client)

Design project "Rootline — industrial fault diagnosis console" (private), created on 2026-12-04 with one written brief per page and the design system in `design-system.md`.

| Page | Folder | Export |
|---|---|---|
| Login | `login/` | `screen.html` (HTML + Tailwind export), `screen.png` |
| Diagnose | `diagnose/` | `screen.html`, `screen.png` |
| Run Trace | `run-trace/` | `screen.html`, `screen.png` |
| Knowledge Base | — | screen exists in the design project, export not retrievable (see below) |
| Evaluation | — | screen exists in the design project, export not retrievable (see below) |

`screen.png` is the exported `screen.html` rendered at 1440 px width (full page, Chromium); the
example values in the exports (temperatures, run ids, token counts) are placeholder content of the
mock-up, not data. The web client takes only layout, spacing, colour and type from them.

The Knowledge Base and Evaluation screens were drawn in the project, but the design tool's export did
not list them, so their HTML could not be exported here. Those two pages are built from the design system
and the shared app shell of the three exported screens (docs/DECISIONS.md D44). Export them from the
design project into `knowledge-base/` and `evaluation/` to compare.
