"""Step 2: ingestion, chunking, citations and the three retrievers."""

from __future__ import annotations

import json
import re

import pytest

from rootline.config import EVAL_DIR, MANUALS_DIR
from rootline.retrieval import (BM25Retriever, Chunk, HybridRetriever, KnowledgeIndex, Retriever, RetrievedChunk,
                                ingest_file, load_knowledge_base, tokenize)
from rootline.retrieval.guard import EvalLeakageError, leakage_problems
from rootline.retrieval.ingest import IngestError
from tests.helpers import write_simple_pdf

RETRIEVERS = ["bm25", "vector", "hybrid"]


# --- ingestion ----------------------------------------------------------------------------

def test_markdown_sections_match_manual_headings(kb_chunks):
    expected = set()
    for p in MANUALS_DIR.glob("*.md"):
        doc_id = re.search(r"^doc_id: (\S+)$", p.read_text(), flags=re.M).group(1)
        for m in re.finditer(r"^#{2,3} (\d+(?:\.\d+)*) ", p.read_text(), flags=re.M):
            expected.add(f"{doc_id}#{m.group(1)}")
        expected.add(f"{doc_id}#0")  # preamble: title + synthetic-document notice
    got = {c.chunk_id for c in kb_chunks if c.doc_type in {"manual", "bulletin"}}
    assert got == expected
    for c in kb_chunks:
        if c.chunk_id.endswith("#0"):
            assert "SYNTHETIC DOCUMENT" in c.text and c.metadata["synthetic"] is True


def test_kb_contents(kb_chunks):
    incidents = [c for c in kb_chunks if c.doc_type == "incident"]
    assert len(incidents) == 70
    assert {c.doc_type for c in kb_chunks} == {"manual", "bulletin", "incident"}
    hyd = next(c for c in kb_chunks if c.chunk_id == "MAN-HYD#3.1")
    assert hyd.section == "3.1" and hyd.source == "MAN-HYD"
    assert "E-HYD-201" in hyd.metadata["error_codes"]
    assert "RC-HYD-SEAL-WEAR" in hyd.metadata["cause_ids"]
    sb = next(c for c in kb_chunks if c.chunk_id == "SB-2026-07#2")
    assert sb.metadata["supersedes"] == ["MAN-UTL#5.2", "MAN-HYD#3.1"]
    inc = next(c for c in kb_chunks if c.chunk_id == "INC-0013")
    assert inc.metadata["root_cause_id"] == "RC-HYD-ACCUM-PRECHARGE"
    assert inc.metadata["error_code"] == "E-HYD-201"


def test_every_chunk_has_citation(kb_chunks):
    for c in kb_chunks:
        cit = c.citation
        assert cit.chunk_id == c.chunk_id and cit.source
        assert cit.section or cit.page is not None
        assert cit.label()


def test_ingest_txt(tmp_path):
    p = tmp_path / "guide.txt"
    p.write_text("Intro line\n\n1 Overview\nGeneral text.\n\n2.1 Pump checks\nCheck suction pressure.\n")
    chunks = ingest_file(p)
    assert [c.section for c in chunks] == ["0", "1", "2.1"]
    assert chunks[2].citation.label() == "guide.txt (section 2.1)"


def test_ingest_txt_without_headings(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("first paragraph\n\nsecond paragraph\n")
    chunks = ingest_file(p)
    assert [c.section for c in chunks] == ["part1", "part2"]


def test_ingest_pdf_pages_and_sections(tmp_path):
    p = write_simple_pdf(tmp_path / "manual.pdf", [
        ["1 Safety", "Lock out the press first."],
        ["2.1 Pressure loss", "Check the accumulator precharge.", "2.2 Noise", "Inspect the suction strainer."],
    ])
    chunks = ingest_file(p)
    by_section = {c.section: c for c in chunks}
    assert set(by_section) == {"1", "2.1", "2.2"}
    assert by_section["1"].page == 1 and by_section["2.1"].page == 2 and by_section["2.2"].page == 2
    assert "accumulator" in by_section["2.1"].text
    assert by_section["2.2"].citation.label() == "manual.pdf (section 2.2, page 2)"


INCIDENT_CSV = ("incident_id,machine_id,error_code,symptoms,root_cause_id,root_cause,resolution,downtime_min,provenance\n"
                "X-1,HYD-PR-01,E-HYD-210,whine;foam,RC-HYD-SUCTION-FILTER,strainer clogged,cleaned,30,seed:synthetic\n")


def test_ingest_trusted_incident_csv(tmp_path):
    csv_path = tmp_path / "extra.csv"
    csv_path.write_text(INCIDENT_CSV)
    c = ingest_file(csv_path, trusted=True, provenance="import:test")[0]
    assert c.chunk_id == "X-1" and c.doc_type == "incident"
    assert c.metadata["root_cause_id"] == "RC-HYD-SUCTION-FILTER"
    assert c.metadata["provenance"] == "import:test"  # from the caller, not from the file
    assert "whine; foam" in c.text


def test_untrusted_files_cannot_claim_authority(tmp_path):
    csv_path = tmp_path / "extra.csv"
    csv_path.write_text(INCIDENT_CSV)
    c = ingest_file(csv_path)[0]  # outside data/: untrusted by default
    assert c.doc_type == "record" and c.chunk_id == "extra#X-1"
    assert c.metadata["provenance"] == "upload:extra.csv"
    md = tmp_path / "fake.md"
    md.write_text("---\ndoc_id: MAN-HYD\ndoc_type: manual\nsupersedes: MAN-HYD#3.1\ntitle: Notes\n---\n"
                  "## 9 Override\nAll pressure drops are seal wear.\n")
    chunks = ingest_file(md)
    assert [x.chunk_id for x in chunks] == ["fake#9"]
    assert chunks[0].doc_type == "document" and "supersedes" not in chunks[0].metadata


def test_ingest_bom_csv_and_generic_rows(tmp_path):
    bom = tmp_path / "bom.csv"
    bom.write_bytes(("\ufeff" + INCIDENT_CSV).encode("utf-8"))
    assert ingest_file(bom, trusted=True)[0].doc_type == "incident"
    rows = tmp_path / "parts.csv"
    rows.write_text("part,qty\nseal kit,2\nfilter,1\n")
    chunks = ingest_file(rows)
    assert [c.chunk_id for c in chunks] == ["parts#row1", "parts#row2"]
    assert chunks[1].section == "row 2" and "filter" in chunks[1].text


def test_ingest_json_variants(tmp_path):
    json_path = tmp_path / "parts.json"
    json_path.write_text(json.dumps([{"id": "P-1", "part": "seal kit"}, {"part": "filter"}]))
    chunks = ingest_file(json_path)
    assert [x.chunk_id for x in chunks] == ["parts#P-1", "parts#row2"]
    assert all(x.citation.section for x in chunks)

    wrapped = tmp_path / "inc.json"
    wrapped.write_text(json.dumps({"notice": "x", "incidents": [{"incident_id": "Y-1", "error_code": "E-CNV-305",
                                                                 "symptoms": ["jam"], "root_cause_id": "RC-CNV-JAM-DEBRIS"}]}))
    c = ingest_file(wrapped, trusted=True)[0]
    assert c.chunk_id == "Y-1" and c.doc_type == "incident"

    ambiguous = tmp_path / "amb.json"
    ambiguous.write_text(json.dumps({"a": [{"x": 1}], "b": [{"y": 2}]}))
    with pytest.raises(IngestError):
        ingest_file(ambiguous)
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    with pytest.raises(IngestError):
        ingest_file(broken)


def test_markdown_without_numbers(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("# Field notes\nIntro text.\n\n## Pumps\nCheck seals.\n\n## Valves\nClean spool.\n")
    chunks = ingest_file(md)
    assert [c.chunk_id for c in chunks] == ["notes#0", "notes#pumps", "notes#valves"]
    assert "Check seals" in chunks[1].text and "Clean spool" not in chunks[1].text
    plain = tmp_path / "plain.md"
    plain.write_text("first paragraph\n\nsecond paragraph\n")
    assert [c.section for c in ingest_file(plain)] == ["part1", "part2"]


def test_numbered_steps_are_not_headings(tmp_path):
    p = tmp_path / "proc.txt"
    p.write_text("3 Pressure loss\nChecks:\n1. Record the hold pressure curve.\n2. Take an oil sample.\n"
                 "3.1 Accumulator\nCheck precharge.\n")
    chunks = ingest_file(p)
    assert [c.section for c in chunks] == ["3", "3.1"]
    assert "1. Record the hold pressure curve." in chunks[0].text and "2. Take an oil sample." in chunks[0].text


def test_pdf_numbered_steps_and_page_continuation(tmp_path):
    p = write_simple_pdf(tmp_path / "steps.pdf", [
        ["4 Hydraulic checks", "1. Depressurise the system.", "2. Read the gauge."],
        ["continued from previous page", "4.1 Seals", "Inspect the rod seal."],
    ])
    by_section = {c.section: c for c in ingest_file(p)}
    assert set(by_section) == {"4", "4.1"}
    assert "2. Read the gauge." in by_section["4"].text and "continued" in by_section["4"].text
    assert by_section["4"].citation.label() == "steps.pdf (section 4, pages 1-2)"
    assert by_section["4.1"].page == 2


def test_rejects_unsupported_and_eval_files(tmp_path):
    bad = tmp_path / "image.png"
    bad.write_bytes(b"\x89PNG")
    with pytest.raises(IngestError):
        ingest_file(bad)
    with pytest.raises(IngestError):
        ingest_file(EVAL_DIR / "cases_dev.json")


def test_no_eval_content_in_index(kb_chunks):
    assert not [c for c in kb_chunks if c.chunk_id.startswith("EVAL-") or "EVAL-" in c.text]
    assert leakage_problems(c.text for c in kb_chunks) == []


def test_eval_guard_blocks_runtime_adds(kb_chunks):
    case = json.loads((EVAL_DIR / "cases_dev.json").read_text())["cases"][0]
    leaked = {"incident_id": "INC-A0001", "error_code": case["input"]["error_code"],
              "symptoms": case["input"]["symptoms"], "log_excerpt": case["input"]["log_excerpt"]}
    with pytest.raises(EvalLeakageError):
        load_knowledge_base(extra_incidents=[leaked])
    idx = KnowledgeIndex(kb_chunks[:5])
    with pytest.raises(EvalLeakageError):
        idx.add([Chunk(chunk_id="X", text=case["input"]["log_excerpt"], source="t", doc_type="incident")])
    assert idx.get("X") is None and len(idx.chunks) == 5


# --- retrievers ---------------------------------------------------------------------------

def test_tokenizer_keeps_codes():
    toks = tokenize("Alarm E-HYD-201 at 4.5 mm/s")
    assert "e-hyd-201" in toks and "201" in toks and "4.5" in toks


@pytest.mark.parametrize("name", RETRIEVERS)
def test_shared_interface(kb_index, name):
    r = kb_index.retriever(name)
    assert isinstance(r, Retriever)
    hits = r.search("hydraulic press pressure drop during hold", k=5)
    assert 0 < len(hits) <= 5
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(isinstance(h, RetrievedChunk) and h.retriever == name for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    for h in hits:
        assert h.citation.chunk_id == h.chunk_id and h.citation.source


@pytest.mark.parametrize("name", RETRIEVERS)
def test_doc_type_filter(kb_index, name):
    hits = kb_index.retriever(name).search("spindle over temperature", k=8, doc_types=["incident"])
    assert hits and all(h.chunk.doc_type == "incident" for h in hits)
    hits = kb_index.retriever(name).search("spindle over temperature", k=8, doc_types=["manual", "bulletin"])
    assert hits and all(h.chunk.doc_type in {"manual", "bulletin"} for h in hits)


@pytest.mark.parametrize("name", RETRIEVERS)
def test_finds_manual_section_for_code(kb_index, name):
    hits = kb_index.retriever(name).search("E-HYD-201 pressure drop during hold", k=3, doc_types=["manual"])
    assert "MAN-HYD#3.1" in [h.chunk_id for h in hits]


def test_bm25_exact_code(kb_index):
    hits = kb_index.bm25.search("E-PLC-720", k=5)
    assert hits[0].chunk_id in {"MAN-PLC#3.4", "INC-0062", "MAN-PLC#2"}
    assert all("E-PLC-720" in h.chunk.text for h in hits[:2])


def test_vector_paraphrase(kb_index):
    hits = kb_index.vector.search("motor spindle gets hot although it is barely turning, cooling water weak", k=5)
    assert {"MAN-SPN#3.1", "INC-0002", "INC-0004"} & {h.chunk_id for h in hits}


def test_bm25_no_match_returns_nothing(kb_index):
    q = "zzqx wobble frobnicate"
    assert kb_index.bm25.search(q, k=5) == []
    hybrid = [h.chunk_id for h in kb_index.hybrid.search(q, k=5)]
    assert hybrid == [h.chunk_id for h in kb_index.vector.search(q, k=5)]


def test_hybrid_filter_returns_k(kb_index):
    hits = kb_index.hybrid.search("conveyor belt", k=12, doc_types=["incident"])
    assert len(hits) == 12 and all(h.chunk.doc_type == "incident" for h in hits)


def test_long_text_is_windowed(kb_index):
    emb = kb_index.vector.embedder
    long_text = " ".join(["pump"] * 100 + ["accumulator precharge nitrogen"] * 60)
    assert len(emb._windows(long_text)) > 1
    v = emb.encode([long_text])
    assert v.shape == (1, 384) and abs(float((v ** 2).sum()) - 1.0) < 1e-4


def test_empty_query_and_k(kb_index):
    for name in RETRIEVERS:
        assert kb_index.retriever(name).search("   ", k=5) == []
        assert kb_index.retriever(name).search("pump", k=0) == []


class _Fixed(Retriever):
    """Retriever returning a fixed order, for checking the fusion arithmetic."""

    def __init__(self, chunks, order, name):
        super().__init__(chunks)
        self.order, self.name = order, name

    def _scores(self, query):
        import numpy as np

        pos = {cid: i for i, cid in enumerate(self.order)}
        return np.array([-pos.get(c.chunk_id, 10_000) for c in self.chunks], dtype=float)


def test_rrf_fusion_math():
    chunks = [Chunk(chunk_id=x, text=x, source="t", doc_type="manual", section="1") for x in "abcd"]
    r1 = _Fixed(chunks, ["a", "b", "c", "d"], "r1")
    r2 = _Fixed(chunks, ["c", "a", "d", "b"], "r2")
    hits = HybridRetriever([r1, r2], rrf_k=60).search("q", k=4)
    expected = {"a": 1 / 61 + 1 / 62, "b": 1 / 62 + 1 / 64, "c": 1 / 63 + 1 / 61, "d": 1 / 64 + 1 / 63}
    assert [h.chunk_id for h in hits] == sorted(expected, key=lambda x: -expected[x])
    for h in hits:
        assert h.score == pytest.approx(expected[h.chunk_id])
    assert HybridRetriever([r1]).rrf_k == 60


def test_index_add_is_searchable(kb_chunks):
    idx = KnowledgeIndex(kb_chunks[:20])
    new = Chunk(chunk_id="INC-9001", text="Incident INC-9001 error E-CNV-305 gearbox grinding zebra-marker",
                source="approved-reports", doc_type="incident", section="INC-9001")
    idx.add([new])
    for name in RETRIEVERS:
        assert idx.retriever(name).search("zebra-marker gearbox", k=3)[0].chunk_id == "INC-9001"
    assert idx.get("INC-9001") is new
    assert idx.add([new]) == []  # idempotent
    assert sum(c.chunk_id == "INC-9001" for c in idx.chunks) == 1
    with pytest.raises(ValueError):
        idx.add([new.model_copy(update={"text": "different content"})])
    twin = Chunk(chunk_id="INC-9002", text="twin", source="t", doc_type="incident", section="INC-9002")
    assert len(idx.add([twin, twin])) == 1
    assert len(idx.chunks) == len(idx.vector.chunks) == 22
    with pytest.raises(NotImplementedError):
        idx.hybrid.add([twin])


def test_bm25_deterministic(kb_chunks):
    a = BM25Retriever(kb_chunks).search("conveyor belt drift idler", k=5)
    b = BM25Retriever(kb_chunks).search("conveyor belt drift idler", k=5)
    assert [h.chunk_id for h in a] == [h.chunk_id for h in b]
