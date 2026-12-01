"""Ingest PDF / TXT / MD / CSV / JSON files into section-level chunks with citation metadata.

Document content is untrusted data: ingestion only parses text, it never interprets it. Trust-bearing
metadata (doc_id, doc_type, supersedes, incident status, provenance) is only taken from files under
the curated `data/` directory; for any other file it is set by the caller, never by the content.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rootline.config import DATA_DIR, EVAL_DIR, INCIDENTS_FILE, MANUALS_DIR, is_within
from rootline.retrieval.guard import assert_no_eval_leakage
from rootline.retrieval.models import Chunk

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".csv", ".json"}
TRUSTED_DOC_TYPES = {"manual", "bulletin"}
JSON_LIST_KEYS = ("incidents", "records", "items", "rows", "data")

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\s+(.+)$")
# a plain-text heading: "3 Title" or "3.1 Title" (not "1. step"), short, no closing sentence punctuation
_TXT_HEADING = re.compile(r"^(\d+(?:\.\d+){0,3})\s+([A-Z][^.!?:;]{1,78})$")
_CODE_RE = re.compile(r"\bE-[A-Z]{3}-\d{3,4}\b")
_CAUSE_RE = re.compile(r"\bRC-[A-Z]+(?:-[A-Z0-9]+)+\b")

Section = tuple[str, str, list[str], int | None, int | None]  # number, heading, lines, page, page_end


class IngestError(ValueError):
    pass


def _annotate(text: str) -> dict[str, list[str]]:
    return {
        "error_codes": sorted(set(_CODE_RE.findall(text))),
        "cause_ids": sorted(set(_CAUSE_RE.findall(text))),
    }


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "section"


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Parse a minimal `key: value` front-matter block delimited by '---' lines."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[3:end].strip().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[end + 4:].lstrip("\n")


def _section_chunks(doc_id: str, sections: Iterable[Section], base_meta: dict[str, Any], doc_type: str,
                    source: str) -> list[Chunk]:
    chunks = []
    seen: Counter[str] = Counter()
    for number, heading, lines, page, page_end in sections:
        body = "\n".join(lines).strip()
        if not body and not heading.strip():
            continue
        cid = f"{doc_id}#{number}"
        seen[cid] += 1
        if seen[cid] > 1:  # duplicate numbering: keep ids unique
            cid = f"{cid}-{seen[cid]}"
        text = f"{doc_id} {number} {heading}".strip() + (f"\n{body}" if body else "")
        meta = {**base_meta, "section_title": heading, **_annotate(text)}
        if page_end is not None and page_end != page:
            meta["page_end"] = page_end
        chunks.append(Chunk(chunk_id=cid, text=text, source=source, doc_type=doc_type, section=number,
                            page=page, page_end=page_end if page_end != page else None,
                            title=base_meta.get("title"), metadata=meta))
    return chunks


def _paragraph_sections(text: str) -> list[Section]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [(f"part{i}", f"Part {i}", [p], None, None) for i, p in enumerate(paras, 1)]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestError(f"{path.name}: not valid UTF-8 text") from exc


def ingest_markdown(path: Path, text: str | None = None, trusted: bool = False) -> list[Chunk]:
    raw = text if text is not None else _read_text(path)
    meta, body = parse_front_matter(raw)
    if not trusted:  # content may not claim an identity, a document type or authority
        meta = {k: v for k, v in meta.items() if k in {"title", "revision", "published"}}
    doc_id = meta.get("doc_id") or path.stem
    doc_type = meta.get("doc_type", "document") if trusted else "document"
    sections: list[Section] = []
    preamble: list[str] = []
    current: Section | None = None
    for line in body.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            level, heading = len(m.group(1)), m.group(2)
            num = _NUMBERED.match(heading)
            if num:
                current = (num.group(1), num.group(2), [], None, None)
            elif level == 1 and not sections and current is None:
                preamble.append(line)  # document title belongs to the preamble
                continue
            else:
                current = (_slug(heading), heading, [], None, None)
            sections.append(current)
        elif current is not None:
            current[2].append(line)
        else:
            preamble.append(line)
    if not sections:
        sections = _paragraph_sections(body)
    elif "\n".join(preamble).strip():
        sections.insert(0, ("0", "Preamble", preamble, None, None))
    base: dict[str, Any] = {"doc_id": doc_id, "title": meta.get("title", path.stem),
                            **{k: v for k, v in meta.items() if k not in {"doc_id", "title"}}}
    if "supersedes" in base:
        base["supersedes"] = [s.strip() for s in str(base["supersedes"]).split(",") if s.strip()]
    if "synthetic" in base:
        base["synthetic"] = str(base["synthetic"]).lower() == "true"
    return _section_chunks(doc_id, sections, base, doc_type, source=doc_id if trusted else path.name)


def _text_sections(lines: list[str], page: int | None) -> list[Section]:
    sections: list[Section] = []
    current: Section | None = None
    for line in lines:
        m = _TXT_HEADING.match(line.strip())
        if m:
            current = (m.group(1), m.group(2).strip(), [], page, page)
            sections.append(current)
        elif current is not None:
            current[2].append(line)
        elif line.strip():
            current = ("0" if page is None else f"p{page}", "Preamble", [line], page, page)
            sections.append(current)
    return sections


def ingest_text(path: Path, text: str | None = None) -> list[Chunk]:
    raw = text if text is not None else _read_text(path)
    sections = _text_sections(raw.splitlines(), page=None)
    if not any(s[0] != "0" for s in sections):  # no numbered headings: paragraph groups
        sections = _paragraph_sections(raw)
    return _section_chunks(path.stem, sections, {"doc_id": path.stem, "title": path.stem}, "document",
                           source=path.name)


def ingest_pdf(path: Path) -> list[Chunk]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise IngestError(f"{path.name}: encrypted PDF")
        pages = [(page.extract_text() or "").splitlines() for page in reader.pages]
    except IngestError:
        raise
    except (PyPdfError, OSError, ValueError) as exc:
        raise IngestError(f"{path.name}: unreadable PDF ({type(exc).__name__})") from exc
    sections: list[Section] = []
    for pno, lines in enumerate(pages, start=1):
        page_sections = _text_sections(lines, page=pno)
        if page_sections and page_sections[0][1] == "Preamble" and sections and sections[-1][1] != "Preamble":
            # text before the first heading on a page continues the previous section
            prev = sections[-1]
            sections[-1] = (prev[0], prev[1], prev[2] + page_sections[0][2], prev[3], pno)
            page_sections = page_sections[1:]
        sections.extend(page_sections)
    return _section_chunks(path.stem, sections, {"doc_id": path.stem, "title": path.stem}, "document",
                           source=path.name)


def _record_text(rec: dict[str, Any]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in rec.items() if v not in (None, "", []))


def incident_chunk(inc: dict[str, Any], source: str = "incidents.json", provenance: str = "seed:synthetic") -> Chunk:
    """Format one confirmed incident as a retrievable chunk. `provenance` comes from the caller."""
    symptoms = inc.get("symptoms") or []
    if isinstance(symptoms, str):
        symptoms = [s.strip() for s in re.split(r"[;\n]", symptoms) if s.strip()]
    parts = [
        f"Incident {inc['incident_id']} ({inc.get('date', '')}) machine {inc.get('machine_id', '')}, "
        f"error {inc.get('error_code', '')}",
        "Symptoms: " + "; ".join(symptoms),
        "Log:\n" + str(inc.get("log_excerpt", "")).strip(),
        f"Confirmed root cause: {inc.get('root_cause_id', '')} - {inc.get('root_cause', '')}",
        f"Resolution: {inc.get('resolution', '')}",
    ]
    if inc.get("investigation_notes"):
        parts.append(f"Investigation notes: {inc['investigation_notes']}")
    text = "\n".join(parts)
    meta = {
        "incident_id": inc["incident_id"],
        "machine_id": inc.get("machine_id"),
        "error_code": inc.get("error_code"),
        "root_cause_id": inc.get("root_cause_id"),
        "root_cause": inc.get("root_cause"),
        "date": inc.get("date"),
        "downtime_min": inc.get("downtime_min"),
        "provenance": provenance,
        **_annotate(text),
    }
    return Chunk(chunk_id=str(inc["incident_id"]), text=text, source=source, doc_type="incident",
                 section=str(inc["incident_id"]), title=f"Incident {inc['incident_id']}", metadata=meta)


def _records_to_chunks(records: list[Any], path: Path, trusted: bool, provenance: str) -> list[Chunk]:
    chunks = []
    for n, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            raise IngestError(f"{path.name}: record {n} is not an object")
        if trusted and rec.get("incident_id"):
            chunks.append(incident_chunk(rec, source=path.name, provenance=provenance))
            continue
        rid = rec.get("id", rec.get("incident_id"))
        cid = f"{path.stem}#{rid}" if rid not in (None, "") else f"{path.stem}#row{n}"
        text = _record_text(rec)
        chunks.append(Chunk(chunk_id=cid, text=text, source=path.name, doc_type="record", section=f"row {n}",
                            title=path.stem, metadata={"row": n, "provenance": provenance, **_annotate(text)}))
    return chunks


def ingest_json(path: Path, text: str | None = None, trusted: bool = False, provenance: str = "") -> list[Chunk]:
    try:
        data = json.loads(text if text is not None else _read_text(path))
    except json.JSONDecodeError as exc:
        raise IngestError(f"{path.name}: invalid JSON ({exc.msg})") from exc
    if isinstance(data, dict):
        known = [k for k in JSON_LIST_KEYS if isinstance(data.get(k), list)]
        lists = [k for k, v in data.items() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        if known:
            data = data[known[0]]
        elif len(lists) == 1:
            data = data[lists[0]]
        elif len(lists) > 1:
            raise IngestError(f"{path.name}: ambiguous JSON, several record lists: {lists}")
        else:
            data = [data]
    if not isinstance(data, list):
        raise IngestError(f"{path.name}: expected a list of records")
    return _records_to_chunks(data, path, trusted, provenance or f"upload:{path.name}")


def ingest_csv(path: Path, text: str | None = None, trusted: bool = False, provenance: str = "") -> list[Chunk]:
    raw = text if text is not None else _read_text(path)
    try:
        rows: list[dict[str, Any]] = list(csv.DictReader(io.StringIO(raw.lstrip("﻿"))))
    except csv.Error as exc:
        raise IngestError(f"{path.name}: invalid CSV ({exc})") from exc
    for row in rows:
        if isinstance(row.get("symptoms"), str):
            row["symptoms"] = [s.strip() for s in row["symptoms"].split(";") if s.strip()]
        if str(row.get("downtime_min", "")).isdigit():
            row["downtime_min"] = int(row["downtime_min"])
    return _records_to_chunks(rows, path, trusted, provenance or f"upload:{path.name}")


def ingest_file(path: str | Path, trusted: bool | None = None, provenance: str = "") -> list[Chunk]:
    """Ingest one file. `trusted` defaults to True only for files inside the curated data/ directory."""
    path = Path(path)
    if is_within(path, EVAL_DIR):
        raise IngestError("evaluation files must never be ingested into the knowledge base")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise IngestError(f"unsupported file type: {suffix or '(none)'}")
    if not path.is_file():
        raise IngestError(f"no such file: {path.name}")
    if trusted is None:
        trusted = is_within(path, DATA_DIR)
    provenance = provenance or ("seed:synthetic" if trusted else f"upload:{path.name}")
    if suffix in {".md", ".markdown"}:
        return ingest_markdown(path, trusted=trusted)
    if suffix == ".txt":
        return ingest_text(path)
    if suffix == ".pdf":
        return ingest_pdf(path)
    if suffix == ".csv":
        return ingest_csv(path, trusted=trusted, provenance=provenance)
    return ingest_json(path, trusted=trusted, provenance=provenance)


def load_knowledge_base(manuals_dir: Path = MANUALS_DIR, incidents_file: Path = INCIDENTS_FILE,
                        extra_incidents: Iterable[dict[str, Any]] = ()) -> list[Chunk]:
    """Load the default KB: curated manuals, seed incidents, and human-approved incidents."""
    chunks: list[Chunk] = []
    for p in sorted(manuals_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES:
            chunks.extend(ingest_file(p))
    chunks.extend(ingest_file(incidents_file))
    approved = [incident_chunk(inc, source="approved-reports", provenance=inc.get("provenance") or "approved")
                for inc in extra_incidents]
    assert_no_eval_leakage(approved)
    chunks.extend(approved)
    dupes = {cid for cid, n in Counter(c.chunk_id for c in chunks).items() if n > 1}
    if dupes:
        raise IngestError(f"duplicate chunk ids: {sorted(dupes)}")
    return chunks
