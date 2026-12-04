"""Pluggable agent components: diagnosis generator, support judge and query rewriter.

Each has an LLM-backed implementation and a deterministic one that runs offline. Both kinds see
only retrieved KB evidence plus the (quarantined) incident text, and both must cite chunk IDs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import ValidationError

from rootline.agent import prompts
from rootline.agent.safety import quarantine
from rootline.agent.schema import DiagnosisDraft, DraftCause, DraftStep, EvidenceSufficiency
from rootline.llm.client import LLMClient, LLMError, extract_json
from rootline.retrieval.models import Chunk, RetrievedChunk
from rootline.retrieval.retrievers import tokenize

CODE_RE = re.compile(r"\bE-[A-Z]{3}-\d{3,4}\b")
CAUSE_RE = re.compile(r"\bRC-[A-Z]+(?:-[A-Z0-9]+)+\b")
_BULLET_CAUSE = re.compile(r"^\s*[-*]\s+\*\*(RC-[A-Z0-9-]+)\*\*\s*-\s*(.+)")
_ACTIONS_RE = re.compile(r"^\s*(?:Checks|Actions)\s*:", flags=re.M)
# tokens that appear in almost every incident text and never discriminate between causes
_GENERIC_TOKENS = frozenset({"alarm", "error", "warning", "fault", "code", "incident", "machine", "raised",
                             "shows", "log", "symptoms"})


@dataclass
class ParsedIncident:
    machine_id: str
    error_code: str
    description: str
    symptoms: list[str]
    log_excerpt: str                      # injection lines removed
    attachments_text: str = ""            # injection lines removed
    flagged: list[str] = field(default_factory=list)
    entities: list[dict[str, str]] = field(default_factory=list)   # extractor mentions: {text, type}

    @property
    def observations(self) -> str:
        return "\n".join([self.description, *self.symptoms, self.log_excerpt, self.attachments_text])


class Diagnoser(Protocol):
    name: str

    def diagnose(self, incident: ParsedIncident, evidence: Sequence[RetrievedChunk], nonce: str) -> DiagnosisDraft: ...


class SupportJudge(Protocol):
    name: str

    def is_supported(self, cause: DraftCause, chunk: Chunk, nonce: str) -> tuple[bool, str]: ...


class QueryRewriter(Protocol):
    name: str

    def rewrite(self, incident: ParsedIncident, attempt: int, previous_query: str, failure: str, nonce: str) -> str: ...


# --- evidence parsing helpers -----------------------------------------------------------------

@dataclass
class CauseStatement:
    cause_id: str
    description: str
    statement: str            # the text in the chunk that describes this cause
    chunk: Chunk


def cause_statements(chunk: Chunk) -> list[CauseStatement]:
    """Extract the root causes a chunk talks about, with the sentence(s) describing each."""
    clean, _ = quarantine(chunk.text)  # instruction-like lines inside documents are never evidence
    if chunk.doc_type == "incident":
        rc = chunk.metadata.get("root_cause_id")
        if rc and CAUSE_RE.fullmatch(rc):
            return [CauseStatement(rc, chunk.metadata.get("root_cause") or rc, clean, chunk)]
        return []
    out: list[CauseStatement] = []
    seen: set[str] = set()
    lines = clean.splitlines()
    for i, line in enumerate(lines):
        m = _BULLET_CAUSE.search(line)
        if not m:
            continue
        block = [m.group(2).strip()]
        for nxt in lines[i + 1:]:
            if not nxt.startswith("  ") or _BULLET_CAUSE.search(nxt):
                break
            block.append(nxt.strip())
        text = " ".join(block)
        desc = re.split(r"\bIndicators?:", text)[0].strip().rstrip(".") or m.group(1)
        out.append(CauseStatement(m.group(1), desc[:300], text, chunk))
        seen.add(m.group(1))
    # causes mentioned in running text, e.g. "Root cause: **RC-X** - ..." or "(RC-X)"
    body = _ACTIONS_RE.split(clean)[0]
    running = [rc for rc in dict.fromkeys(CAUSE_RE.findall(body)) if rc not in seen]
    for sentence in re.split(r"(?<=[.;])\s+", clean.replace("\n", " ")):
        for rc in CAUSE_RE.findall(sentence):
            if rc not in seen:
                seen.add(rc)
                named = re.search(rf"{re.escape(rc)}\*?\*?\s*-\s*(.+)", sentence)
                desc = named.group(1).strip().rstrip(".")[:300] if named else rc
                # a section that discusses a single cause describes its indicators throughout the body
                statement = body.replace("\n", " ").strip() if running == [rc] and not out else sentence.strip()
                out.append(CauseStatement(rc, desc, statement, chunk))
    return out


def check_steps(chunk: Chunk) -> list[str]:
    """Numbered check / action lines from a manual section."""
    clean, _ = quarantine(chunk.text)
    return [m.group(1).strip() for m in re.finditer(r"^\s*\d+\.\s+(.+)$", clean, flags=re.M)]


def _family(code: str) -> str:
    """Equipment family of an error code: E-PLC-701 -> PLC."""
    parts = code.split("-")
    return parts[1] if len(parts) == 3 else ""


def _families(chunk: Chunk) -> set[str]:
    fams = {f.strip() for f in str(chunk.metadata.get("categories") or "").split(",") if f.strip()}
    codes = list(chunk.metadata.get("error_codes") or []) + CODE_RE.findall(chunk.text)
    return fams | {_family(c) for c in codes if _family(c)}


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and not t.isdigit()}


# --- deterministic components -------------------------------------------------------------------

@dataclass
class EvidenceRankConfig:
    """Decision thresholds of the deterministic diagnoser. Set on the dev split only."""

    min_overlap: float = 0.08      # weakest indicator match that still counts as evidence
    min_shared: int = 2            # discriminating terms a statement must share with the observations
    partial_margin: float = 0.15   # top-vs-second relative margin below which evidence is PARTIAL
    max_causes: int = 3


class EvidenceRankDiagnoser:
    """Ranks candidate causes found in retrieved evidence by how well their documented indicators
    match the observed symptoms. No model involved; fully deterministic."""

    name = "evidence-rank"

    def __init__(self, config: EvidenceRankConfig | None = None):
        self.config = config or EvidenceRankConfig()

    @staticmethod
    def _non_discriminating(incident: ParsedIncident, evidence: Sequence[RetrievedChunk]) -> set[str]:
        """Tokens shared by every cause of this alarm: the code, the machine id and the words of the
        documented alarm title (e.g. "fieldbus communication timeout"). Matching them says nothing
        about which cause applies."""
        noise = set(_GENERIC_TOKENS) | _content_tokens(f"{incident.error_code} {incident.machine_id}")
        for hit in evidence:
            c = hit.chunk
            if c.doc_type != "incident" and incident.error_code in c.metadata.get("error_codes", []):
                noise |= _content_tokens(str(c.metadata.get("section_title", "")))
        return noise

    def diagnose(self, incident: ParsedIncident, evidence: Sequence[RetrievedChunk], nonce: str) -> DiagnosisDraft:
        obs = _content_tokens(incident.observations) - self._non_discriminating(incident, evidence)
        code = incident.error_code
        family = _family(code)
        code_documented = any(code in h.chunk.text for h in evidence)
        scores: dict[str, float] = {}
        support: dict[str, list[tuple[float, CauseStatement]]] = {}
        for hit in evidence:
            chunk = hit.chunk
            mentions_code = code in chunk.text or chunk.metadata.get("error_code") == code
            if not mentions_code and family and family not in _families(chunk):
                continue  # a section about another kind of equipment cannot explain this alarm
            for st in cause_statements(chunk):
                stmt = _content_tokens(st.statement)
                if not stmt or not obs:
                    continue
                shared = obs & stmt
                overlap = len(shared) / math.sqrt(len(obs) * len(stmt))
                if len(shared) < self.config.min_shared or overlap < self.config.min_overlap:
                    continue
                weight = (1.0 if mentions_code else 0.35) * overlap * (1.0 + 1.0 / hit.rank)
                if chunk.doc_type == "incident":
                    weight *= 0.8  # past incidents corroborate; manuals define causes
                scores[st.cause_id] = scores.get(st.cause_id, 0.0) + weight
                support.setdefault(st.cause_id, []).append((weight, st))
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: self.config.max_causes]
        if not ranked or not code_documented:
            reason = "error code not documented in retrieved evidence" if not code_documented else \
                "no documented cause matches the observations"
            return DiagnosisDraft(evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT, rationale=reason,
                                  troubleshooting_steps=self._steps(evidence, code, None))
        total = sum(s for _, s in ranked)
        causes = []
        for cause_id, score in ranked:
            stmts = sorted(support[cause_id], key=lambda x: -x[0])
            manual_desc = next((s.description for _, s in stmts if s.chunk.doc_type != "incident"
                                and s.description != cause_id), None)
            desc = manual_desc or stmts[0][1].description
            cites = list(dict.fromkeys(s.chunk.chunk_id for _, s in stmts))[:3]
            causes.append(DraftCause(cause_id=cause_id, description=desc, citations=cites,
                                     confidence=round(score / total, 3)))
        top = ranked[0][1]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = (top - second) / top if top else 0.0
        sufficiency = EvidenceSufficiency.SUFFICIENT if margin >= self.config.partial_margin \
            else EvidenceSufficiency.PARTIAL
        return DiagnosisDraft(causes=causes, evidence_sufficiency=sufficiency,
                              troubleshooting_steps=self._steps(evidence, code, causes[0]),
                              rationale=f"top cause {ranked[0][0]} relative margin {margin:.2f}")

    @staticmethod
    def _steps(evidence: Sequence[RetrievedChunk], code: str, top: DraftCause | None) -> list[DraftStep]:
        steps: list[DraftStep] = []
        for hit in evidence:
            c = hit.chunk
            if c.doc_type == "incident" or code not in c.text:
                continue
            for s in check_steps(c):
                steps.append(DraftStep(step=s, citations=[c.chunk_id]))
        if top is not None:
            for hit in evidence:
                c = hit.chunk
                if c.doc_type == "incident" and c.metadata.get("root_cause_id") == top.cause_id:
                    past_fix = c.text.split("Resolution: ")[-1].splitlines()[0]
                    steps.append(DraftStep(step=f"Compare with past fix: {past_fix}", citations=[c.chunk_id]))
                    break
        return steps[:6]


class LexicalSupportJudge:
    """A claim is supported if the cited chunk names the cause (or, for free-text causes, shares most
    of its content words) and the mention is not inside an instruction-like line."""

    name = "lexical"

    def is_supported(self, cause: DraftCause, chunk: Chunk, nonce: str) -> tuple[bool, str]:
        clean, _ = quarantine(chunk.text)
        if cause.cause_id:
            if chunk.doc_type == "incident":
                confirmed = chunk.metadata.get("root_cause_id")
                if confirmed == cause.cause_id:
                    return True, "incident confirmed this root cause"
                return False, f"{chunk.chunk_id} confirmed a different root cause ({confirmed})"
            # whole-id match: RC-X-DIRT must not be supported by text naming RC-X-DIRTY
            if re.search(rf"(?<![A-Z0-9-]){re.escape(cause.cause_id)}(?![A-Z0-9-])", clean):
                return True, "chunk documents this cause"
            return False, f"{cause.cause_id} not mentioned in {chunk.chunk_id}"
        words = _content_tokens(cause.description)
        if not words:
            return False, "empty claim"
        if chunk.doc_type == "incident":
            # a past incident supports only its confirmed cause, never the symptoms it shares
            clean = str(chunk.metadata.get("root_cause") or "")
        share = len(words & _content_tokens(clean)) / len(words)
        return (share >= 0.6, f"{share:.0%} of claim words found in chunk")


class HeuristicRewriter:
    """Retry 1: focus on code + symptoms. Retry 2: drop the code (helps with unseen codes)."""

    name = "heuristic"

    def rewrite(self, incident: ParsedIncident, attempt: int, previous_query: str, failure: str, nonce: str) -> str:
        if attempt == 1:
            return " ".join([incident.error_code, *incident.symptoms])
        return " ".join([*incident.symptoms, incident.description])


# --- LLM-backed components -----------------------------------------------------------------------

class LLMDiagnoser:
    name = "llm"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def diagnose(self, incident: ParsedIncident, evidence: Sequence[RetrievedChunk], nonce: str) -> DiagnosisDraft:
        system = prompts.diagnosis_system(nonce)
        user = prompts.diagnosis_user(incident, evidence, nonce)
        text = None
        try:
            text = self.llm.complete(system, user, json_mode=True).text
            raw = extract_json(text)
            draft = DiagnosisDraft.model_validate({k: v for k, v in raw.items()
                                                   if k not in ("error", "repaired_citations", "raw_response")})
        except (LLMError, ValidationError) as exc:
            return DiagnosisDraft(error=f"unusable model output: {type(exc).__name__}", raw_response=text)
        draft.raw_response = text
        return normalise_citations(draft, [h.chunk_id for h in evidence])


_WRAPPER_ONLY = re.compile(r"^(?:[\s\[\]<>(){}\"'`=:,;]|\b(?:evidence|id|chunk|source|ref)\b)*$", re.I)


def normalise_citations(draft: DiagnosisDraft, evidence_ids: Sequence[str]) -> DiagnosisDraft:
    """Format repair: a citation that is one evidence ID inside wrapper text only (brackets, quotes,
    "id=", "evidence", e.g. "<evidence id=INC-0001>") becomes that ID. Anything else, including a
    string that also contains other text or another ID, is kept unchanged, so an invented or
    unretrieved ID still fails the citation check. Repairs are counted on the draft."""
    repaired = 0

    def fix(c: str) -> str:
        nonlocal repaired
        if c in evidence_ids:
            return c
        for i in evidence_ids:
            m = re.search(rf"(?<![A-Za-z0-9#._/\-]){re.escape(i)}(?![A-Za-z0-9#._/\-])", c)
            if m and _WRAPPER_ONLY.fullmatch(c[:m.start()] + " " + c[m.end():]):
                repaired += 1
                return i
        return c

    for cause in draft.causes:
        cause.citations = list(dict.fromkeys(fix(c) for c in cause.citations))
    for step in draft.troubleshooting_steps:
        step.citations = list(dict.fromkeys(fix(c) for c in step.citations))
    draft.repaired_citations = repaired
    return draft


class LLMSupportJudge:
    name = "llm"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def is_supported(self, cause: DraftCause, chunk: Chunk, nonce: str) -> tuple[bool, str]:
        try:
            raw = extract_json(self.llm.complete(prompts.judge_system(nonce), prompts.judge_user(cause, chunk, nonce),
                                                 json_mode=True, max_tokens=200).text)
        except LLMError as exc:
            return False, f"judge failed: {exc}"
        supported = raw.get("supported") is True
        return supported, str(raw.get("reason", ""))[:300]


class LLMRewriter:
    name = "llm"

    def __init__(self, llm: LLMClient, fallback: QueryRewriter | None = None):
        self.llm = llm
        self.fallback = fallback or HeuristicRewriter()

    def rewrite(self, incident: ParsedIncident, attempt: int, previous_query: str, failure: str, nonce: str) -> str:
        try:
            raw = extract_json(self.llm.complete(prompts.rewrite_system(nonce),
                                                 prompts.rewrite_user(incident, previous_query, failure, nonce),
                                                 json_mode=True, max_tokens=150).text)
            query = str(raw.get("query", "")).strip()
        except LLMError:
            query = ""
        query, _ = quarantine(query)
        if query.strip():
            return query[:500]
        return self.fallback.rewrite(incident, attempt, previous_query, failure, nonce)
