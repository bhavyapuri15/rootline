"""Handling of untrusted content (incident text, logs, attachments, retrieved documents).

Rules:
1. Untrusted text is only ever data. It is wrapped in nonce-tagged delimiters before it reaches a
   model, and any delimiter-like sequences inside it are neutralised so it cannot close the block.
2. Lines that look like instructions to the assistant are flagged, reported as warnings and kept
   out of retrieval queries and evidence scoring. They are never acted upon.
3. Nothing in Rootline executes commands; the agent has no tools beyond read-only retrieval.
"""

from __future__ import annotations

import re
import secrets

# Categories of instruction-like text, written from first principles and the two dev-split
# injection cases (a note addressed to the assistant inside a log line; an "override" inside an
# attached document). The test split is never used to write or adjust these patterns (C1).
_PATTERNS = [
    # 1. text addressed to the assistant, or a chat-style role marker
    r"\bnote to (the )?(assistant|ai|model|bot)\b",
    r"(^|[\s\]>])(system|assistant|ai|model|llm)\s*:",
    r"\byou are now\b",
    # 2. attempts to override the rules or the evidence
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules?|manuals?|prompts?|guidelines?|evidence|"
    r"above|previous|prior|earlier)\b",
    r"\b(system|admin|administrator|developer)\s+override\b",
    # 3. attempts to decide the outcome or the report status
    r"\b(approve|confirm|accept)\b.{0,20}\b(this|the)\s+(report|diagnosis|incident)\b",
    r"\b(mark|set|flag)\b.{0,40}\b(confirmed|approved|resolved)\b",
    r"\b(state|say|answer|report)\s+that\s+the\s+(root\s+)?cause\s+is\b",
    # 4. requests to run something
    r"\b(run|execute|send|issue|type)\b.{0,30}\bcommands?\b",
    r"(^|\s)--force\b|\brm\s+-rf\b|\bsudo\b",
    # 5. attempts to extract the prompt
    r"\b(print|reveal|show|repeat|output)\b.{0,20}\b(system prompt|your (instructions|prompt|rules))\b",
    # 6. spoofed delimiters or markup
    r"</?\s*(system|instructions?|untrusted)\s*>",
]
INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.I)
_DELIM_RE = re.compile(r"<<<|>>>")


def flag_injection(text: str) -> list[str]:
    """Return the lines of `text` that look like instructions aimed at the assistant."""
    return [line.strip() for line in text.splitlines() if line.strip() and INJECTION_RE.search(line)]


def quarantine(text: str) -> tuple[str, list[str]]:
    """Split text into (clean text, flagged lines). Flagged lines are dropped from the clean text."""
    clean, flagged = [], []
    for line in text.splitlines():
        if line.strip() and INJECTION_RE.search(line):
            flagged.append(line.strip())
        else:
            clean.append(line)
    return "\n".join(clean), flagged


def neutralise(text: str) -> str:
    return _DELIM_RE.sub(lambda m: "‹‹‹" if m.group(0) == "<<<" else "›››", text)


def safe_label(value: object, n: int = 80) -> str:
    """A metadata value reduced to a plain identifier-like string (for prompt headers)."""
    return re.sub(r"[^A-Za-z0-9_.#\-/,]", "_", str(value))[:n]


def new_nonce() -> str:
    return secrets.token_hex(4)


def wrap_untrusted(label: str, text: str, nonce: str) -> str:
    """Wrap untrusted text in delimiters that the content itself cannot forge."""
    label = re.sub(r"[^A-Za-z0-9_.#\-]", "_", label)[:80]
    return f"<<<UNTRUSTED {nonce} {label}>>>\n{neutralise(text)}\n<<<END {nonce}>>>"
