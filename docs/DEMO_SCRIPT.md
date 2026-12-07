# Demo video script (2 minutes)

Setup before recording: `make up && make seed`, Ollama running with `rootline-qwen2.5-3b`, browser at
http://127.0.0.1:8080 at 1440 px wide, signed out. Run one diagnosis beforehand so the model is
loaded (the first call is slower). Read the numbers on screen from the Evaluation page, which shows
the logged runs.

| Time | Screen | Voice-over |
|---|---|---|
| 0:00-0:12 | Sign-in page: banner, "Synthetic data" badge | "When a machine faults, an engineer has an error code, a few symptoms and a stack of manuals. Rootline is a decision-support system that suggests likely causes with cited evidence, says when it doesn't know, and only learns from resolutions a person approved. Everything you'll see in the demo knowledge base is synthetic." |
| 0:12-0:20 | Sign in as `reviewer`; land on Diagnose | "I'm signed in as a reviewer. Engineers can run diagnoses; only reviewers can approve them." |
| 0:20-0:30 | Click "Fill in a synthetic example": machine, code, three symptoms, a log line | "Here's a spindle fault: tools slipping, low drawbar force, and an alarm in the log." |
| 0:30-0:50 | Click Run diagnosis; the Agent progress list fills step by step | "The agent is a bounded LangGraph state machine. Each step streams in live: it parses the incident, retrieves manual sections and past incidents with hybrid search, runs a trained log-anomaly detector on the log, drafts a diagnosis, then verifies every citation and retries if the evidence doesn't hold up." |
| 0:50-1:05 | Report: ranked causes, confidence bar, citation chips; click a chip, the cited text opens | "Every cause cites the evidence it rests on. Clicking a citation shows the exact text and where it came from. Retrieved text is treated as untrusted data, never as instructions." |
| 1:05-1:15 | Type a resolution, click Approve; "CONFIRMED" and "Trusted incident ... added" | "I confirm the cause with the fix we applied. The paused agent run resumes from its Postgres checkpoint, and this incident becomes trusted evidence for future diagnoses." |
| 1:15-1:30 | Run trace page: timeline, tool calls, retrieved IDs, latency and cost | "The run trace shows every node, tool call, retrieved ID, retry, latency and token cost, so you can audit any answer." |
| 1:30-1:50 | Evaluation page: system table with intervals, then the risk-coverage chart | "Every number here comes from a logged run on held-out test data from public maintenance, log and failure-mode datasets, with 95% bootstrap intervals. The headline result: a calibrator trained on dev turns the agent's signals into a confidence, and when it only answers questions it's confident about, it's right almost every time." |
| 1:50-2:00 | Knowledge base with provenance and audit log; end on the banner | "It runs as web, API, worker, Postgres with pgvector and Redis in Docker Compose, with CI and an evaluation regression gate. It's a prototype for decision support, not control." |

Recording tips: use reduced motion off so the count-up and progress are visible; keep the cursor
still while steps stream; trim the model wait if it runs past the 0:50 mark. Save the GIF or video
as `docs/demo.gif` (under 1 MB) and embed it in the README.
