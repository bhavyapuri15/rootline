# Rootline Console — Stitch design system (asset 13592164472615669031)

- Mode: light · roundness: 4 px · colour variant: fidelity
- Primary #0f4c81 (deep industrial blue) · secondary #0e7c66 (teal: confirmed, success) ·
  tertiary #b45309 (amber: warnings, abstention, prototype banner) · neutral #475569 · error #b91c1c
- Surfaces: page #f6f8fb (exports use #f6f7f8), cards white, borders #d9dee7 (exports use slate-200)
- Type: IBM Plex Sans (headlines, body), JetBrains Mono (labels, IDs, codes, numbers, log lines)

## Brief (design.md as given to Stitch)

An evidence-grounded decision-support console for maintenance engineers diagnosing industrial
faults (CNC spindles, hydraulic presses, conveyors). Users are engineers and reviewers working at a
desk; the UI is data-dense, calm and trustworthy, never playful.

- Evidence first: every suggested cause shows its citations (monospace chip IDs like DOC#3.1,
  INC-0001) and a confidence value.
- Honest uncertainty: abstention / escalation states are visually distinct (amber), errors red,
  confirmed green, suggested blue.
- A thin persistent amber banner at the very top of every page: "Prototype — decision support only".
  Data shown is labelled "Synthetic data" with a small badge.
- Accessible: WCAG AA contrast, visible focus rings, no information carried by colour alone.
- Layout: left sidebar navigation (Diagnose, Knowledge Base, Run Trace, Evaluation), product name at
  top, signed-in user + role badge at bottom; content max width ~1280 px, 24 px gutters, cards with
  1 px slate borders and 4 px radius, subtle shadow only on hover; compact tables (36 px rows),
  monospace IDs and numbers, right-aligned numerics.
