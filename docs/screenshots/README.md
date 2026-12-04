# Web client screenshots

Taken with `make screenshots` (Playwright, Chromium, 1440 px wide, reduced motion) on the running
stack (`make up`) after a diagnosis of the synthetic example was run through the Diagnose page with
the local model. All data shown is synthetic or logged evaluation output.

| File | Page | Stitch design | How closely it matches |
|---|---|---|---|
| `login.png` | Sign in | `design/stitch/login/` | Same 50/50 split, blue blueprint panel, wordmark, tagline, three points, synthetic badge, sign-in card and roles note. Error box only after a failed sign-in; DotGrid accent (hidden under reduced motion); no placeholder footer links or version label. |
| `diagnose-report.png` | Diagnose | `design/stitch/diagnose/` | Same 4/3/5 column grid, card style, uppercase section titles, monospace citation chips, confidence meter and teal/neutral/red review buttons. Progress lists finished steps instead of a fixed "6/8"; review controls for reviewers only, with a required resolution; extra log-analysis and abstention sections. |
| `diagnose-citation.png` | Diagnose, cited evidence | (none: not in the export) | Side panel with the cited chunk, its source and provenance, labelled untrusted data. |
| `run-trace.png` | Run trace | `design/stitch/run-trace/` | Same header, five metric cards, 8/4 split, 12-column timeline with offset, step, latency bar and duration, nested tool rows and retrieved-ID chips. Details expand per row; a Components card replaces the usage card. |
| `knowledge-base.png` | Knowledge base | no export (K19) | Built from the design system and the shared shell: filter bar, compact table with 36 px rows and monospace IDs, detail card with provenance and audit history. |
| `evaluation.png` | Evaluation | no export (K19) | Built from the design system: metric cards, system and cost tables with CIs, ablation forest plots with tables, risk-coverage chart with tables. |

Design deviations and their reasons: `docs/DECISIONS.md` D44.
