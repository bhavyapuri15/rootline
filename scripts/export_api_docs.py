"""Write docs/API.md from the API's OpenAPI schema (the same schema as web/openapi.json).
tests/test_api.py checks that the committed file is current.

    python scripts/export_api_docs.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "API.md"

INTRO = """# API reference

Generated from the OpenAPI schema by `python scripts/export_api_docs.py`; do not edit by hand.
The running API serves the same schema at `/openapi.json` and interactive docs at `/docs`
(`make up`, then http://127.0.0.1:8000/docs).

- **Base path:** `/api/v1` (versioned); `/health` and `/metrics` (Prometheus text format, not in the
  schema) sit outside it.
- **Auth:** `POST /api/v1/auth/token` with a user name and password returns a JWT; send it as
  `Authorization: Bearer <token>`. Roles: `engineer` (diagnose, read) and `reviewer` (also approve,
  edit, reject). Missing or invalid tokens get 401, a wrong role 403.
- **Limits:** request rate limits per address and per user name (429 with `Retry-After`); uploads are
  checked for type and size (413/415/422).
- **Content:** every document, log and upload is untrusted data. The API returns suggestions for a
  person to check and never runs a machine command. The demo knowledge base is synthetic.
"""


def _type(s: dict[str, Any]) -> str:
    if "$ref" in s:
        name = s["$ref"].rsplit("/", 1)[-1]
        return f"[`{name}`](#{name.lower()})"
    if "anyOf" in s:
        return " or ".join(_type(x) for x in s["anyOf"])
    if "allOf" in s and len(s["allOf"]) == 1:
        return _type(s["allOf"][0])
    t = s.get("type")
    if t == "array":
        return f"array of {_type(s.get('items', {}))}"
    if "enum" in s:
        return " \\| ".join(f"`{v}`" for v in s["enum"])
    if "const" in s:
        return f"`{s['const']}`"
    if t == "object" and "additionalProperties" in s and isinstance(s["additionalProperties"], dict):
        return f"object of {_type(s['additionalProperties'])}"
    return str(t or "any")


def _cell(text: str | None) -> str:
    return " ".join((text or "").split()).replace("|", "\\|")


def _body_schema(content: dict[str, Any]) -> str:
    parts = []
    for mime, c in content.items():
        parts.append(f"`{mime}`: {_type(c.get('schema', {}))}")
    return "; ".join(parts)


def render(spec: dict[str, Any]) -> str:
    out = [INTRO, f"Schema version {spec['info']['version']}.\n", "## Endpoints\n"]
    index = []
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            index.append(f"| `{method.upper()}` | `{path}` | {_cell(op.get('summary'))} |")
    out += ["| Method | Path | Summary |", "|---|---|---|", *index, ""]
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            out.append(f"### `{method.upper()} {path}`\n")
            if op.get("description"):
                out.append(op["description"].strip() + "\n")
            params = op.get("parameters", [])
            if params:
                out += ["| Parameter | In | Type | Required | Description |", "|---|---|---|---|---|"]
                for p in params:
                    out.append(f"| `{p['name']}` | {p['in']} | {_type(p.get('schema', {}))} | "
                               f"{'yes' if p.get('required') else 'no'} | {_cell(p.get('description'))} |")
                out.append("")
            if "requestBody" in op:
                out.append(f"**Request body:** {_body_schema(op['requestBody'].get('content', {}))}\n")
            out.append("| Status | Meaning | Body |")
            out.append("|---|---|---|")
            for code, r in op.get("responses", {}).items():
                out.append(f"| {code} | {_cell(r.get('description'))} | {_body_schema(r.get('content', {}))} |")
            out.append("")
    out.append("## Schemas\n")
    for name, s in sorted(spec.get("components", {}).get("schemas", {}).items()):
        out.append(f"### {name}\n")
        if s.get("description"):
            out.append(_cell(s["description"]) + "\n")
        props = s.get("properties", {})
        if props:
            req = set(s.get("required", []))
            out += ["| Field | Type | Required | Description |", "|---|---|---|---|"]
            for f, fs in props.items():
                out.append(f"| `{f}` | {_type(fs)} | {'yes' if f in req else 'no'} | {_cell(fs.get('description'))} |")
            out.append("")
        elif "enum" in s:
            out.append(f"One of {_type(s)}.\n")
    return "\n".join(out).rstrip() + "\n"


def document() -> str:
    from rootline.api.app import create_app
    return render(create_app().openapi())


if __name__ == "__main__":
    OUT.write_text(document())
    print(f"wrote {OUT.relative_to(ROOT)}")
