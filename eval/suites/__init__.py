"""Evaluation suites over the real-world datasets D1-D4 and the synthetic adversarial set D5.

Each suite writes eval/results/<suite>_<split>_<UTC time>/ (config.json, metrics.json, outputs/).
`python -m eval.run --suite all` runs them in order (systems and analysis summarise the runs before
them); see docs/EVALUATION.md for the definitions.
"""

SUITES = ("retrieval", "diagnosis", "extraction", "logs", "failure", "safety", "systems", "analysis")
