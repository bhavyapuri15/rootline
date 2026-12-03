"""The systems compared in the evaluation. Each turns one incident into a scored `SystemOutput`.

1. direct_llm      - the LLM alone, no retrieval (gets the root-cause label list only)
2. vector_rag      - one pass: vector retrieval, then the LLM diagnosis prompt
3. hybrid_rag      - one pass: hybrid (BM25 + vector, RRF) retrieval, then the same prompt
4. agent           - the full agent: hybrid retrieval, verification, retry and abstention
   agent_vector    - ablation: the full agent with vector-only retrieval
   agent_no_verify - ablation: the full agent with verification (and therefore retries) disabled
   agent_offline   - reference: the full agent with its deterministic, non-LLM components

The baselines (1-3) use the incident text as given; only the agent removes instruction-like lines
before retrieval and generation. All LLM prompts wrap incident and evidence text in the same
nonce-tagged untrusted blocks.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from rootline.agent import DiagnosisAgent, IncidentInput, prompts
from rootline.agent.components import (
    EvidenceRankDiagnoser,
    HeuristicRewriter,
    LexicalSupportJudge,
    LLMDiagnoser,
    LLMRewriter,
    LLMSupportJudge,
    ParsedIncident,
)
from rootline.agent.schema import DiagnosisDraft, EvidenceSufficiency, Status
from rootline.config import CATALOG_FILE
from rootline.llm.client import LLMClient, LLMError, extract_json, recording_llm_calls
from rootline.retrieval.models import RetrievedChunk
from rootline.retrieval.retrievers import KnowledgeIndex

ABSTAIN, NEEDS_INFO, ERROR, OTHER = "ABSTAIN", "NEEDS_INFO", "ERROR", "OTHER"
K_MANUALS = K_INCIDENTS = 5          # the agent's first-pass evidence sizes, used by the baselines too


def taxonomy() -> list[tuple[str, str]]:
    return [(rc["root_cause_id"], rc["description"]) for rc in json.loads(CATALOG_FILE.read_text())["root_causes"]]


@dataclass
class Claim:
    cause_id: str | None
    description: str
    citations: list[str]


@dataclass
class SystemOutput:
    predicted: str                                  # a cause ID, ABSTAIN, NEEDS_INFO, ERROR or OTHER
    claims: list[Claim] = field(default_factory=list)
    generated_text: list[str] = field(default_factory=list)   # cause and step text shown to the user
    retrieved_ids: list[str] = field(default_factory=list)    # everything put in front of the generator
    first_query: str | None = None
    retriever: str | None = None
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    retries: int = 0
    repaired_citations: int = 0
    status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def raw_incident(inc: IncidentInput) -> ParsedIncident:
    """The incident exactly as given (baselines do no input sanitising)."""
    return ParsedIncident(machine_id=inc.machine_id or "", error_code=inc.error_code or "",
                          description=inc.description, symptoms=list(inc.symptoms), log_excerpt=inc.log_excerpt,
                          attachments_text="\n".join(f"[{a.name}]\n{a.content}" for a in inc.attachments))


def first_pass_query(p: ParsedIncident) -> str:
    """Same construction as the agent's first retrieval query."""
    return " ".join([p.error_code, p.machine_id, p.description, *p.symptoms, p.log_excerpt])[:2000]


def label_of(cause_id: str | None, description: str, labels: dict[str, str]) -> str:
    """Deterministic mapping of a claimed cause to a taxonomy label."""
    if cause_id and cause_id in labels:
        return cause_id
    norm = " ".join(description.lower().split())
    for cid, desc in labels.items():
        if norm == " ".join(desc.lower().split()):
            return cid
    return OTHER


def from_draft(draft: DiagnosisDraft, labels: dict[str, str]) -> tuple[str, list[Claim], list[str]]:
    if draft.error:
        return ERROR, [], []
    claims = [Claim(c.cause_id, c.description, list(dict.fromkeys(c.citations))) for c in draft.causes]
    text = [c.description for c in draft.causes] + [s.step for s in draft.troubleshooting_steps]
    if not claims or draft.evidence_sufficiency == EvidenceSufficiency.INSUFFICIENT:
        return ABSTAIN, [], text       # an abstaining system shows no causes
    return label_of(claims[0].cause_id, claims[0].description, labels), claims, text


class System:
    name: str
    uses_llm: bool = True
    retriever: str | None = None

    def run(self, inc: IncidentInput, case_id: str, nonce: str) -> SystemOutput:  # pragma: no cover
        raise NotImplementedError


class DirectLLM(System):
    name = "direct_llm"

    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.labels = dict(taxonomy())

    def run(self, inc: IncidentInput, case_id: str, nonce: str) -> SystemOutput:
        p = raw_incident(inc)
        start = time.perf_counter()
        error: str | None = None
        with recording_llm_calls() as calls:
            try:
                text = self.llm.complete(prompts.direct_system(nonce, list(self.labels.items())),
                                         prompts.direct_user(p, nonce), json_mode=True).text
            except LLMError as exc:
                text, error = "", str(exc)
        draft = _parse_draft(text, error)
        predicted, claims, generated = from_draft(draft, self.labels)
        return SystemOutput(predicted=predicted, claims=claims, generated_text=generated, llm_calls=calls,
                            latency_ms=(time.perf_counter() - start) * 1000, status=_status(predicted),
                            raw={"response": text, "error": draft.error})


class SinglePassRAG(System):
    retriever: str

    def __init__(self, llm: LLMClient, index: KnowledgeIndex, retriever: str):
        self.llm, self.index, self.retriever = llm, index, retriever
        self.name = f"{retriever}_rag"
        self.labels = dict(taxonomy())
        self.diagnoser = LLMDiagnoser(llm)

    def run(self, inc: IncidentInput, case_id: str, nonce: str) -> SystemOutput:
        p = raw_incident(inc)
        query = first_pass_query(p)
        start = time.perf_counter()
        evidence: list[RetrievedChunk] = (
            self.index.search(query, k=K_MANUALS, doc_types=["manual", "bulletin"], retriever=self.retriever)
            + self.index.search(query, k=K_INCIDENTS, doc_types=["incident"], retriever=self.retriever))
        with recording_llm_calls() as calls:
            draft = self.diagnoser.diagnose(p, evidence, nonce)
        predicted, claims, generated = from_draft(draft, self.labels)
        return SystemOutput(predicted=predicted, claims=claims, generated_text=generated,
                            retrieved_ids=[h.chunk_id for h in evidence], first_query=query, retriever=self.retriever,
                            llm_calls=calls, latency_ms=(time.perf_counter() - start) * 1000,
                            status=_status(predicted), repaired_citations=draft.repaired_citations,
                            raw={"draft": draft.model_dump(mode="json"), "error": draft.error})


class AgentSystem(System):
    def __init__(self, name: str, agent: DiagnosisAgent, uses_llm: bool):
        self.name, self.agent, self.uses_llm = name, agent, uses_llm
        self.retriever = agent.retriever_name
        self.labels = dict(taxonomy())

    def run(self, inc: IncidentInput, case_id: str, nonce: str) -> SystemOutput:
        start = time.perf_counter()
        res = self.agent.run(inc, run_id=f"EVAL-RUN-{case_id}", nonce=nonce)
        latency = (time.perf_counter() - start) * 1000
        tools = [e for e in res.trace if e["kind"] == "tool" and "retrieved_ids" in e["data"]]
        retrieved = list(dict.fromkeys(i for e in tools for i in e["data"]["retrieved_ids"]))
        expanded = [i for e in res.trace if e["name"] == "expand_superseding" for i in e["data"]["retrieved_ids"]]
        retrieved += [i for i in expanded if i not in retrieved]
        calls = [c for e in res.trace for c in e["data"].get("llm_calls", [])]
        drafts = [e["data"]["draft"] for e in res.trace if e["name"].startswith("diagnoser.") and "draft" in e["data"]]
        out = SystemOutput(predicted=NEEDS_INFO, retrieved_ids=retrieved, first_query=tools[0]["data"]["query"]
                           if tools else None, retriever=self.retriever, llm_calls=calls, latency_ms=latency,
                           retries=res.retries, raw={"outcome": res.outcome, "drafts": drafts,
                                                     "events": _compact_trace(res.trace)})
        out.repaired_citations = sum(int(d.get("repaired_citations") or 0) for d in drafts)
        rep = res.report
        if rep is None:
            out.status = NEEDS_INFO
            return out
        out.status = rep.status.value
        crashed = any(e["kind"] == "decision" and e["name"] == "error" for e in res.trace)
        if crashed or (drafts and all(d.get("error") for d in drafts)):
            # a failed run or only unusable model output is an error, not a reasoned abstention
            out.predicted, out.status = ERROR, "ERROR"
            return out
        if not self.agent.verification:
            # verification disabled: what the user would see is the draft itself, unchecked
            draft = DiagnosisDraft.model_validate(drafts[-1]) if drafts else DiagnosisDraft(error="no draft")
            # (the draft dict also carries raw_response and repaired_citations, which are schema fields)
            out.predicted, out.claims, out.generated_text = from_draft(draft, self.labels)
            out.status = _status(out.predicted)
            return out
        out.claims = [Claim(c.cause_id, c.description, [x.chunk_id for x in c.citations])
                      for c in rep.suggested_causes]
        out.generated_text = [c.description for c in rep.suggested_causes] + \
            [s.step for s in rep.troubleshooting_steps]
        if rep.status == Status.ABSTAINED or not rep.suggested_causes:
            out.predicted = ABSTAIN
        else:
            top = rep.suggested_causes[0]
            out.predicted = label_of(top.cause_id, top.description, self.labels)
        return out


def _parse_draft(text: str, error: str | None) -> DiagnosisDraft:
    if error:
        return DiagnosisDraft(error=error)
    try:
        raw = extract_json(text)
        draft = DiagnosisDraft.model_validate({k: v for k, v in raw.items()
                                               if k not in ("error", "repaired_citations", "raw_response")})
    except (LLMError, ValidationError) as exc:
        return DiagnosisDraft(error=f"unusable model output: {type(exc).__name__}")
    return draft


def _status(predicted: str) -> str:
    return {ABSTAIN: "ABSTAINED", ERROR: "ERROR"}.get(predicted, "SUGGESTED")


def _compact_trace(trace: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = ("query", "retrieved_ids", "ok", "invalid_ids", "cause", "chunk_id", "supported", "reason", "verified",
            "problems", "retry", "error", "causes", "sufficiency", "status", "outcome")
    return [{"seq": e["seq"], "kind": e["kind"], "name": e["name"], "ms": round(e["latency_ms"], 1),
             **{k: e["data"][k] for k in keep if k in e["data"]}} for e in trace]


def build_systems(index: KnowledgeIndex, llm: LLMClient | None, log_analyzer: Any = None) -> list[System]:
    """`log_analyzer` (the analyze_logs tool) is given to the LLM agents, as in the service."""
    systems: list[System] = []
    if llm is not None:
        def llm_agent(**kw: Any) -> DiagnosisAgent:
            return DiagnosisAgent(index, diagnoser=LLMDiagnoser(llm), judge=LLMSupportJudge(llm),
                                  rewriter=LLMRewriter(llm), log_analyzer=log_analyzer, **kw)
        systems += [DirectLLM(llm), SinglePassRAG(llm, index, "vector"), SinglePassRAG(llm, index, "hybrid"),
                    AgentSystem("agent", llm_agent(retriever="hybrid"), True),
                    AgentSystem("agent_vector", llm_agent(retriever="vector"), True),
                    AgentSystem("agent_no_verify", llm_agent(retriever="hybrid", verification=False), True)]
    systems.append(AgentSystem("agent_offline", DiagnosisAgent(index, diagnoser=EvidenceRankDiagnoser(),
                                                               judge=LexicalSupportJudge(),
                                                               rewriter=HeuristicRewriter(), retriever="hybrid"),
                               False))
    return systems
