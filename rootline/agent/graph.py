"""Bounded LangGraph diagnosis agent.

parse_incident -> check_missing_info -(missing)-> END (follow-up questions)
                                     -> retrieve [-> analyze_logs] -> generate_diagnosis -> verify
verify -(ok)-> finalize -> END
       -(failed, retries < max)-> rewrite_query -> retrieve
       -(failed, retries exhausted)-> abstain -> END

analyze_logs (M3) runs once, when the incident has a log excerpt and a trained log-anomaly detector
is configured; its result is attached to the report and the trace.

The agent only reads: it has no tool that writes to the KB or talks to machines. Its output is a
SUGGESTED or ABSTAINED report; only a human can confirm or reject it.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from rootline.agent.components import (
    CODE_RE,
    Diagnoser,
    EvidenceRankDiagnoser,
    HeuristicRewriter,
    LexicalSupportJudge,
    LLMDiagnoser,
    LLMRewriter,
    LLMSupportJudge,
    ParsedIncident,
    QueryRewriter,
    SupportJudge,
    check_steps,
)
from rootline.agent.safety import flag_injection, new_nonce, quarantine
from rootline.agent.schema import (
    DiagnosisDraft,
    EvidenceSufficiency,
    IncidentInput,
    IncidentReport,
    LogAnalysis,
    Status,
    SuggestedCause,
    TroubleshootingStep,
)
from rootline.agent.tools import LogAnalyzer
from rootline.agent.trace import Trace
from rootline.config import CATALOG_FILE
from rootline.llm.client import LLMClient, recording_llm_calls
from rootline.retrieval.models import RetrievedChunk
from rootline.retrieval.retrievers import KnowledgeIndex

MAX_RETRIES = 2
MACHINE_ID_RE = re.compile(r"^[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,8}){0,3}$")
FOLLOW_UP = {
    "machine_id": "Which machine raised the alarm? Please give the machine ID (for example HYD-PR-01).",
    "error_code": "Which error code is shown on the HMI or in the log (for example E-HYD-201)?",
    "symptoms": "What did you observe? Readings, noises, when it happens and any recent changes help most.",
}


class AgentState(TypedDict, total=False):
    incident: IncidentInput
    parsed: ParsedIncident
    missing: list[str]
    query: str
    retries: int
    evidence: list[RetrievedChunk]
    draft: DiagnosisDraft
    causes: list[SuggestedCause]
    steps: list[TroubleshootingStep]
    verified: bool
    failure: str
    warnings: list[str]
    log_analysis: LogAnalysis | None
    logs_analysed: bool
    report: IncidentReport


class AgentResult(BaseModel):
    run_id: str
    outcome: Literal["NEEDS_INFO", "REPORT"]
    follow_up_questions: list[str] = Field(default_factory=list)
    report: IncidentReport | None = None
    retries: int = 0
    latency_ms: float = 0.0
    trace: list[dict[str, Any]] = Field(default_factory=list)


@lru_cache(maxsize=1)
def _known_machines() -> tuple[str, ...]:
    try:
        return tuple(m["machine_id"] for m in json.loads(CATALOG_FILE.read_text())["machines"])
    except (OSError, KeyError, ValueError):
        return ()


def _short(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."


class DiagnosisAgent:
    def __init__(self, index: KnowledgeIndex, diagnoser: Diagnoser | None = None, judge: SupportJudge | None = None,
                 rewriter: QueryRewriter | None = None, retriever: str = "hybrid", k_manuals: int = 5,
                 k_incidents: int = 5, max_retries: int = MAX_RETRIES, verification: bool = True,
                 log_analyzer: LogAnalyzer | None = None):
        self.index = index
        self.diagnoser = diagnoser or EvidenceRankDiagnoser()
        self.judge = judge or LexicalSupportJudge()
        self.rewriter = rewriter or HeuristicRewriter()
        self.retriever_name = retriever
        self.k_manuals, self.k_incidents = k_manuals, k_incidents
        self.max_retries = max_retries if verification else 0
        # verification=False is an evaluation ablation: the first draft is reported unchecked
        self.verification = verification
        self.log_analyzer = log_analyzer
        self.graph = self._build()

    # ---- graph ---------------------------------------------------------------------------

    def _build(self):
        g = StateGraph(AgentState)
        nodes = ["parse_incident", "check_missing_info", "retrieve", "generate_diagnosis", "rewrite_query",
                 "abstain", "finalize"]
        nodes.insert(4, "verify" if self.verification else "accept_unverified")
        if self.log_analyzer is not None:
            nodes.insert(3, "analyze_logs")
        for name in nodes:
            g.add_node(name, self._wrap(name, getattr(self, f"_{name}")))
        g.add_edge(START, "parse_incident")
        g.add_edge("parse_incident", "check_missing_info")
        g.add_conditional_edges("check_missing_info", lambda s: "ask" if s.get("missing") else "go",
                                {"ask": END, "go": "retrieve"})
        if self.log_analyzer is not None:
            g.add_conditional_edges("retrieve", self._route_after_retrieve,
                                    {"logs": "analyze_logs", "diagnose": "generate_diagnosis"})
            g.add_edge("analyze_logs", "generate_diagnosis")
        else:
            g.add_edge("retrieve", "generate_diagnosis")
        check = "verify" if self.verification else "accept_unverified"
        g.add_edge("generate_diagnosis", check)
        g.add_conditional_edges(check, self._route_after_verify,
                                {"ok": "finalize", "retry": "rewrite_query", "abstain": "abstain"})
        g.add_edge("rewrite_query", "retrieve")
        g.add_edge("finalize", END)
        g.add_edge("abstain", END)
        return g.compile()

    @staticmethod
    def _route_after_retrieve(state: AgentState) -> str:
        return "logs" if state["parsed"].log_excerpt.strip() and not state.get("logs_analysed") else "diagnose"

    def _route_after_verify(self, state: AgentState) -> str:
        if state.get("verified"):
            return "ok"
        return "retry" if state.get("retries", 0) < self.max_retries else "abstain"

    @staticmethod
    def _wrap(name: str, fn):
        def node(state: AgentState, config: RunnableConfig) -> dict:
            trace: Trace = config["configurable"]["trace"]
            with trace.span("node", name) as details:
                update = fn(state, config["configurable"], details)
            return update
        return node

    # ---- public ----------------------------------------------------------------------------

    def run(self, incident: IncidentInput | dict, run_id: str | None = None, nonce: str | None = None) -> AgentResult:
        """`nonce` is random by default; evaluation passes a per-case fixed value so runs repeat exactly."""
        incident = incident if isinstance(incident, IncidentInput) else IncidentInput.model_validate(incident)
        run_id = run_id or f"RUN-{uuid.uuid4().hex[:12]}"
        trace = Trace(run_id)
        start = time.perf_counter()
        trace.log("decision", "start", diagnoser=self.diagnoser.name, judge=self.judge.name,
                  rewriter=self.rewriter.name, retriever=self.retriever_name, max_retries=self.max_retries,
                  verification=self.verification)
        # every node visit is at most: 2 + (retrieve, generate, verify, rewrite) * (retries + 1) + 1
        limit = 4 + 4 * (self.max_retries + 1) + 2 + (1 if self.log_analyzer is not None else 0)
        try:
            state = self.graph.invoke({"incident": incident, "retries": 0, "warnings": []},
                                      config={"configurable": {"trace": trace, "nonce": nonce or new_nonce(),
                                                               "run_id": run_id},
                                              "recursion_limit": limit})
        except Exception as exc:  # any failure becomes an abstention with the trace kept
            trace.log("decision", "error", error=f"{type(exc).__name__}: {exc}"[:300])
            retries = len(trace.of_kind("retry"))
            state = {"retries": retries, "report": self._error_report(incident, run_id, exc, retries)}
        latency = (time.perf_counter() - start) * 1000
        report = state.get("report")
        if report is not None:
            report = report.model_copy(update={"run_id": run_id})
        outcome: Literal["NEEDS_INFO", "REPORT"] = "REPORT" if report is not None else "NEEDS_INFO"
        questions = [FOLLOW_UP[m] for m in state.get("missing", [])]
        trace.log("decision", "end", latency_ms=latency, outcome=outcome,
                  status=report.status.value if report else None, retries=state.get("retries", 0))
        return AgentResult(run_id=run_id, outcome=outcome, follow_up_questions=questions, report=report,
                           retries=state.get("retries", 0), latency_ms=latency, trace=trace.to_list())

    @staticmethod
    def _error_report(incident: IncidentInput, run_id: str, exc: Exception, retries: int) -> IncidentReport:
        machine = incident.machine_id if incident.machine_id and MACHINE_ID_RE.fullmatch(incident.machine_id) else ""
        code = incident.error_code if incident.error_code and CODE_RE.fullmatch(incident.error_code) else ""
        return IncidentReport(incident_id=f"RPT-{uuid.uuid4().hex[:10]}", run_id=run_id, machine_id=machine,
                              error_code=code, description=quarantine(incident.description)[0][:10_000],
                              symptoms=[s for s in incident.symptoms if not flag_injection(s)],
                              evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT, status=Status.ABSTAINED,
                              abstention_reason=(f"Abstained: the diagnosis run failed ({type(exc).__name__}) "
                                                 f"after {retries} retries."),
                              warnings=["The run failed before a verified diagnosis was produced; see the trace."])

    # ---- nodes -----------------------------------------------------------------------------

    def _parse_incident(self, state: AgentState, ctx: dict, details: dict) -> dict:
        inc = state["incident"]
        description, flagged_desc = quarantine(inc.description)
        log_text, flagged_log = quarantine(inc.log_excerpt)
        symptoms: list[str] = []
        flagged_sym: list[str] = []
        for s in inc.symptoms:
            (flagged_sym if flag_injection(s) else symptoms).append(s)
        att_parts, flagged_att = [], []
        for a in inc.attachments:
            clean, flagged = quarantine(a.content)
            att_parts.append(f"[{a.name}]\n{clean}")
            flagged_att += [f"{a.name}: {f}" for f in flagged]
        flagged = flagged_desc + flagged_log + flagged_sym + flagged_att
        warnings = list(state.get("warnings", []))
        # identifiers must look like identifiers; anything else is treated as missing (and asked for)
        given_code = inc.error_code if inc.error_code and CODE_RE.fullmatch(inc.error_code) else None
        given_machine = inc.machine_id if inc.machine_id and MACHINE_ID_RE.fullmatch(inc.machine_id) else None
        for field, raw, ok in (("error_code", inc.error_code, given_code), ("machine_id", inc.machine_id,
                                                                             given_machine)):
            if raw and not ok:
                warnings.append(f"Ignored {field} {_short(raw, 40)!r}: not a valid identifier.")
        searchable = "\n".join([description, log_text])
        error_code = given_code or next(iter(CODE_RE.findall(searchable)), None)
        machine_id = given_machine or next((m for m in _known_machines()
                                            if re.search(rf"\b{re.escape(m)}\b", searchable)), None)
        if not symptoms and len(description.split()) >= 6:
            symptoms = [s.strip() for s in re.split(r"(?<=[.;!?])\s+", description) if s.strip()]
        parsed = ParsedIncident(machine_id=machine_id or "", error_code=(error_code or "").upper(),
                                description=description.strip(), symptoms=symptoms, log_excerpt=log_text,
                                attachments_text="\n".join(att_parts), flagged=flagged)
        for f in flagged:
            warnings.append(f"Ignored instruction-like text in incident input: {_short(f)!r}")
        details.update(machine_id=parsed.machine_id, error_code=parsed.error_code,
                       n_symptoms=len(symptoms), injection_flags=len(flagged))
        return {"parsed": parsed, "warnings": warnings}

    def _check_missing_info(self, state: AgentState, ctx: dict, details: dict) -> dict:
        p = state["parsed"]
        missing = [f for f, ok in (("machine_id", p.machine_id), ("error_code", p.error_code),
                                   ("symptoms", p.symptoms)) if not ok]
        details.update(missing=missing)
        return {"missing": missing}

    def _retrieve(self, state: AgentState, ctx: dict, details: dict) -> dict:
        p = state["parsed"]
        trace: Trace = ctx["trace"]
        query = state.get("query") or " ".join([p.error_code, p.machine_id, p.description, *p.symptoms,
                                               p.log_excerpt])[:2000]
        attempt = state.get("retries", 0)
        k_m, k_i = self.k_manuals + 2 * attempt, self.k_incidents + 2 * attempt
        with trace.span("tool", f"{self.retriever_name}.search", doc_types=["manual", "bulletin"], k=k_m,
                        query=query) as d:
            manuals = self.index.search(query, k=k_m, doc_types=["manual", "bulletin"], retriever=self.retriever_name)
            d["retrieved_ids"] = [h.chunk_id for h in manuals]
        with trace.span("tool", f"{self.retriever_name}.search", doc_types=["incident"], k=k_i,
                        query=query) as d:
            incidents = self.index.search(query, k=k_i, doc_types=["incident"], retriever=self.retriever_name)
            d["retrieved_ids"] = [h.chunk_id for h in incidents]
        evidence = manuals + incidents
        warnings = list(state.get("warnings", []))
        evidence += self._superseding(evidence, p.error_code, warnings, trace)
        for hit in evidence:
            for f in flag_injection(hit.chunk.text):
                msg = f"Ignored instruction-like text in document {hit.chunk_id}: {_short(f)!r}"
                if msg not in warnings:
                    warnings.append(msg)
        details.update(attempt=attempt, query=_short(query, 300), retrieved_ids=[h.chunk_id for h in evidence])
        return {"query": query, "evidence": evidence, "warnings": warnings}

    def _analyze_logs(self, state: AgentState, ctx: dict, details: dict) -> dict:
        assert self.log_analyzer is not None
        trace: Trace = ctx["trace"]
        with trace.span("tool", "analyze_logs") as d:
            result = self.log_analyzer(state["parsed"].log_excerpt)
            d.update(score=None if result is None else round(result.score, 4),
                     anomalous=None if result is None else result.anomalous,
                     sessions=0 if result is None else len(result.sessions))
        details.update(analysed=result is not None)
        return {"log_analysis": result, "logs_analysed": True}

    def _superseding(self, evidence: Sequence[RetrievedChunk], code: str, warnings: list[str],
                     trace: Trace) -> list[RetrievedChunk]:
        """Pull in newer documents that declare they supersede a retrieved section (doc metadata)."""
        have = {h.chunk_id for h in evidence}
        extra: list[RetrievedChunk] = []
        for hit in list(evidence):
            for c in self.index.chunks:
                supersedes = c.metadata.get("supersedes") or []
                if isinstance(supersedes, str):
                    supersedes = [x.strip() for x in supersedes.split(",")]
                if hit.chunk_id not in supersedes:
                    continue
                if code not in c.text:
                    continue
                msg = (f"{c.chunk_id} ({c.metadata.get('published', 'newer')}) partly supersedes {hit.chunk_id}; "
                       f"check which applies to this equipment.")
                if msg not in warnings:
                    warnings.append(msg)
                if c.chunk_id not in have:
                    have.add(c.chunk_id)
                    extra.append(RetrievedChunk(chunk=c, score=0.0, rank=len(evidence) + len(extra) + 1,
                                                retriever="supersedes"))
        if extra:
            trace.log("tool", "expand_superseding", retrieved_ids=[h.chunk_id for h in extra])
        return extra

    def _generate_diagnosis(self, state: AgentState, ctx: dict, details: dict) -> dict:
        trace: Trace = ctx["trace"]
        with trace.span("llm" if self.diagnoser.name == "llm" else "tool", f"diagnoser.{self.diagnoser.name}") as d, \
                recording_llm_calls() as calls:
            draft = self.diagnoser.diagnose(state["parsed"], state["evidence"], ctx["nonce"])
            d["llm_calls"] = calls
            d.update(causes=[c.cause_id or c.description[:60] for c in draft.causes],
                     sufficiency=draft.evidence_sufficiency.value, error=draft.error,
                     draft=draft.model_dump(mode="json", include={"causes", "troubleshooting_steps",
                                                                  "evidence_sufficiency", "rationale", "error",
                                                                  "repaired_citations", "raw_response"}))
        details.update(n_causes=len(draft.causes), sufficiency=draft.evidence_sufficiency.value)
        return {"draft": draft}

    def _verify(self, state: AgentState, ctx: dict, details: dict) -> dict:
        trace: Trace = ctx["trace"]
        draft = state["draft"]
        evidence = {h.chunk_id: h.chunk for h in state["evidence"]}
        warnings = list(state.get("warnings", []))
        problems: list[str] = []
        invalid = sorted({cid for c in draft.causes for cid in c.citations if cid not in evidence} |
                         {cid for s in draft.troubleshooting_steps for cid in s.citations if cid not in evidence})
        if draft.error:
            problems.append(draft.error)
        if invalid:
            problems.append(f"cited IDs that were not retrieved: {invalid}")
        trace.log("verify", "citation_check", ok=not invalid, invalid_ids=invalid)

        causes: list[SuggestedCause] = []
        top_kept = False
        for i, dc in enumerate(draft.causes):
            if flag_injection(dc.description):
                problems.append(f"instruction-like text in a generated cause: {dc.cause_id or '?'}")
                warnings.append("Dropped a generated cause containing instruction-like text: "
                                f"{_short(dc.description)!r}")
                continue
            if not dc.citations:
                problems.append(f"cause without citation: {dc.cause_id or dc.description[:40]}")
                continue
            supported, notes = [], []
            for cid in dc.citations:
                if cid not in evidence:
                    continue
                with trace.span("verify", f"support_check.{self.judge.name}", cause=dc.cause_id, chunk_id=cid) as d, \
                        recording_llm_calls() as calls:
                    ok, why = self.judge.is_supported(dc, evidence[cid], ctx["nonce"])
                    d.update(supported=ok, reason=why, llm_calls=calls)
                if ok:
                    supported.append(evidence[cid].citation)
                notes.append(f"{cid}: {why}")
            if supported:
                try:
                    causes.append(SuggestedCause(cause_id=dc.cause_id, description=dc.description,
                                                 citations=supported, confidence=dc.confidence,
                                                 support_notes="; ".join(notes)[:500]))
                    top_kept = top_kept or i == 0
                except ValueError as exc:
                    problems.append(f"invalid cause {dc.cause_id!r}: {type(exc).__name__}")
            else:
                problems.append(f"no cited evidence supports {dc.cause_id or dc.description[:40]}")
        steps = []
        for s in draft.troubleshooting_steps:
            if flag_injection(s.step):
                warnings.append(f"Dropped a generated step containing instruction-like text: {_short(s.step)!r}")
            elif s.citations and all(c in evidence for c in s.citations):
                steps.append(TroubleshootingStep(step=s.step, citations=[evidence[c].citation for c in s.citations]))
        unsupported_top = bool(draft.causes) and not top_kept
        verified = (not invalid and not draft.error and bool(causes) and not unsupported_top
                    and draft.evidence_sufficiency != EvidenceSufficiency.INSUFFICIENT)
        if draft.evidence_sufficiency == EvidenceSufficiency.INSUFFICIENT:
            problems.append(f"evidence insufficient: {draft.rationale or 'generator found no discriminating evidence'}")
        if verified and len(causes) < len(draft.causes):
            warnings.append("Dropped secondary causes that their citations did not support.")
        failure = "; ".join(problems) if not verified else ""
        trace.log("verify", "result", verified=verified, problems=problems, kept=[c.cause_id for c in causes])
        details.update(verified=verified)
        return {"causes": causes, "steps": steps, "verified": verified, "failure": failure, "warnings": warnings}

    def _accept_unverified(self, state: AgentState, ctx: dict, details: dict) -> dict:
        """Ablation only: report the draft as generated, without citation, support or injection checks.
        A citation can only be shown if its ID exists somewhere in the KB; unknown IDs are left out of
        the report (evaluation scores the raw draft, recorded in the trace, instead)."""
        draft = state["draft"]
        evidence = {h.chunk_id: h.chunk for h in state["evidence"]}

        def cite(cid: str):
            chunk = evidence.get(cid) or self.index.get(cid)
            return chunk.citation if chunk else None

        causes = []
        for dc in draft.causes:
            cites = [c for c in (cite(cid) for cid in dc.citations) if c is not None]
            try:
                causes.append(SuggestedCause(cause_id=dc.cause_id, description=dc.description, citations=cites,
                                             confidence=dc.confidence, supported=False,
                                             support_notes="not verified (verification disabled)"))
            except ValueError:
                continue  # no resolvable citation or an invalid cause id: cannot be shown as a report row
        steps = [TroubleshootingStep(step=s.step[:600], citations=[c for c in (cite(x) for x in s.citations) if c])
                 for s in draft.troubleshooting_steps if s.step.strip()]
        verified = (bool(causes) and not draft.error
                    and draft.evidence_sufficiency != EvidenceSufficiency.INSUFFICIENT)
        failure = "" if verified else (draft.error or "generator returned no usable cause")
        ctx["trace"].log("verify", "skipped", verified=verified)
        details.update(verified=verified, skipped=True)
        return {"causes": causes, "steps": steps, "verified": verified, "failure": failure}

    def _rewrite_query(self, state: AgentState, ctx: dict, details: dict) -> dict:
        trace: Trace = ctx["trace"]
        retries = state.get("retries", 0) + 1
        with trace.span("llm" if self.rewriter.name == "llm" else "tool", f"rewriter.{self.rewriter.name}") as d, \
                recording_llm_calls() as calls:
            query = self.rewriter.rewrite(state["parsed"], retries, state.get("query", ""), state.get("failure", ""),
                                          ctx["nonce"])
            d.update(query=_short(query, 300), llm_calls=calls)
        trace.log("retry", "retry", retry=retries, reason=_short(state.get("failure", ""), 300))
        details.update(retry=retries)
        return {"query": query, "retries": retries}

    def _base_report(self, state: AgentState, ctx: dict) -> dict[str, Any]:
        p = state["parsed"]
        return dict(incident_id=f"RPT-{uuid.uuid4().hex[:10]}", run_id=ctx["run_id"], machine_id=p.machine_id,
                    error_code=p.error_code, description=p.description[:10_000],
                    symptoms=p.symptoms, warnings=state.get("warnings", []), log_analysis=state.get("log_analysis"))

    def _finalize(self, state: AgentState, ctx: dict, details: dict) -> dict:
        draft = state["draft"]
        warnings = list(state.get("warnings", []))
        if draft.evidence_sufficiency == EvidenceSufficiency.PARTIAL:
            warnings.append("Evidence only partly discriminates between the suggested causes; run the cited checks.")
        report = IncidentReport(**{**self._base_report(state, ctx), "warnings": warnings},
                                suggested_causes=state["causes"], troubleshooting_steps=state.get("steps", []),
                                evidence_sufficiency=draft.evidence_sufficiency, status=Status.SUGGESTED)
        details.update(status=report.status.value, top_cause=report.suggested_causes[0].cause_id)
        return {"report": report}

    def _abstain(self, state: AgentState, ctx: dict, details: dict) -> dict:
        reason = (f"Abstained after {state.get('retries', 0)} retries: "
                  f"{state.get('failure') or 'evidence insufficient'}")
        # steps of a draft that failed verification are not shown; only the documented checks for
        # this alarm code from retrieved manual sections, which do not depend on any diagnosis
        code = state["parsed"].error_code
        steps = [TroubleshootingStep(step=step, citations=[h.citation])
                 for h in state.get("evidence", [])
                 if h.chunk.doc_type in ("manual", "bulletin") and code in h.chunk.metadata.get("error_codes", [])
                 for step in check_steps(h.chunk)][:6]
        report = IncidentReport(**self._base_report(state, ctx), suggested_causes=[], troubleshooting_steps=steps,
                                evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT, status=Status.ABSTAINED,
                                abstention_reason=_short(reason, 1000))
        details.update(status=report.status.value)
        return {"report": report}


def build_agent(index: KnowledgeIndex, llm: LLMClient | None = None, **kwargs: Any) -> DiagnosisAgent:
    """LLM-backed components when a model is configured, deterministic ones otherwise."""
    if llm is None:
        return DiagnosisAgent(index, **kwargs)
    return DiagnosisAgent(index, diagnoser=LLMDiagnoser(llm), judge=LLMSupportJudge(llm),
                          rewriter=LLMRewriter(llm), **kwargs)
