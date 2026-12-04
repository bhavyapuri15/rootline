"""Shared UI pieces: the synthetic-data banner, the API client and report rendering.

The UI talks to the Rootline API (/api/v1) only, signed in with a user's token (engineer or
reviewer; only reviewers see the review controls). By default the API runs in-process; set
ROOTLINE_API_URL (e.g. http://localhost:8000) to use a separately started API (`make up`).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BANNER = ("**Synthetic data — prototype.** Every machine, manual, incident and evaluation case shown here is "
          "synthetic. Rootline suggests causes for a human to check; it never executes machine commands.")
STATUS_ICON = {"SUGGESTED": "🟡", "CONFIRMED": "✅", "REJECTED": "⛔", "ABSTAINED": "⚪"}
# categorical series colours, validated for colour-vision deficiency against the light (#ffffff) and
# dark (#191919) surfaces; light-mode contrast is below 3:1, so every chart also has a table view
SERIES_LIGHT = ["#257de0", "#f47230", "#00b894"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888"]


_MD_INLINE = re.compile(r"([\\`*_{}\[\]()!|<>~:$])")                # links, images, emphasis, code, HTML
_MD_LINE_START = re.compile(r"^(\s*\d*)([-+#>=.])", re.MULTILINE)  # lists, headings, quotes ("1." -> "1\\.")


def md(value: Any) -> str:
    """Escape text from documents, uploads, users or the model before it goes into markdown (C8)."""
    text = _MD_INLINE.sub(r"\\\1", "" if value is None else str(value))
    text = _MD_LINE_START.sub(lambda m: m.group(1) + "\\" + m.group(2), text)
    return re.sub(r"(?i)\bwww\.", "www\\.", text)                         # bare-domain autolinks


def code(value: Any) -> str:
    """An inline code span that untrusted text cannot break out of."""
    return "`" + ("" if value is None else str(value)).replace("`", "'").replace("\n", " ") + "`"


def series() -> list[str]:
    theme = getattr(getattr(st.context, "theme", None), "type", None)
    return SERIES_DARK if theme == "dark" else SERIES_LIGHT


def banner() -> None:
    """The synthetic-data banner, then the sign-in gate: pages stop here until a user signs in."""
    st.warning(BANNER, icon="🧪")
    sign_in()


def sign_in() -> None:
    ss = st.session_state
    if ss.get("token"):
        with st.sidebar:
            st.caption(f"Signed in as **{md(ss['username'])}** ({md(ss['role'])})")
            if st.button("Sign out", key="sign_out"):
                for k in ("token", "username", "role"):
                    ss.pop(k, None)
                st.rerun()
        return
    st.subheader("Sign in")
    with st.form("sign_in_form"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        status, body = call("POST", "/auth/token", json={"username": username, "password": password})
        if status == 200:
            ss.token, ss.username, ss.role = body["access_token"], body["username"], body["role"]
            st.rerun()
        st.error(error_text(body) if status != 401 else "Invalid username or password.")
    st.stop()


def is_reviewer() -> bool:
    return st.session_state.get("role") == "reviewer"


class Api:
    """Minimal JSON client over HTTP or the in-process ASGI app."""

    def __init__(self) -> None:
        url = os.getenv("ROOTLINE_API_URL", "").strip()
        if url:
            import httpx
            self._client: Any = httpx.Client(base_url=url, timeout=120)
            self.mode = f"remote API at {url}"
        else:
            from fastapi.testclient import TestClient

            from rootline.api.app import create_app
            # server errors come back as 500 responses instead of exceptions in the page
            self._client = TestClient(create_app(), raise_server_exceptions=False)
            self.mode = "in-process API"

    def request(self, method: str, path: str, **kwargs: Any) -> tuple[int, Any]:
        if path.startswith("/") and not path.startswith(("/health", "/metrics", "/api/")):
            path = "/api/v1" + path
        token = st.session_state.get("token")
        if token:
            kwargs["headers"] = {**(kwargs.get("headers") or {}), "Authorization": f"Bearer {token}"}
        try:
            r = self._client.request(method, path, **kwargs)
        except Exception as exc:  # noqa: BLE001 - transport errors (API down, timeout) become a 503
            return 503, {"detail": f"the API could not be reached ({type(exc).__name__})"}
        try:
            body = r.json()
        except (ValueError, json.JSONDecodeError):
            body = {"detail": r.text}
        if r.status_code == 401 and token:          # expired or revoked: sign in again
            for k in ("token", "username", "role"):
                st.session_state.pop(k, None)
            body = {"detail": "your session has ended; please sign in again"}
        return r.status_code, body

    def get(self, path: str, **params: Any) -> Any:
        code, body = self.request("GET", path, params={k: v for k, v in params.items() if v not in (None, "")})
        if code != 200:
            raise RuntimeError(error_text(body))
        return body


@st.cache_resource(show_spinner="Loading the knowledge base and building indexes...")
def api() -> Api:
    a = Api()
    a.get("/health")  # build the index once at start-up
    return a


def call(method: str, path: str, **kwargs: Any) -> tuple[int, Any]:
    """A request that never raises: start-up failures are reported like any other API error."""
    try:
        return api().request(method, path, **kwargs)
    except RuntimeError as exc:
        return 503, {"detail": str(exc)}


def fetch(path: str, **params: Any) -> Any:
    """GET for page-level data: on an error, show it and stop the page instead of a traceback."""
    try:
        return api().get(path, **params)
    except RuntimeError as exc:
        st.error(f"Could not load {code(path)}: {md(exc)}")
        st.stop()


def error_text(body: Any) -> str:
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg')}" for d in detail)
    return str(detail)


@st.cache_data(show_spinner=False)
def catalog() -> dict[str, Any]:
    return json.loads((ROOT / "data" / "catalog.json").read_text())


def citation_list(citations: list[dict[str, Any]], key: str) -> None:
    """Citations with the cited KB text one click away."""
    for c in citations:
        label = c["source"] + (f" § {c['section']}" if c.get("section") else "") + \
            (f", p. {c['page']}" if c.get("page") else "")
        with st.expander(f"📎 {code(c['chunk_id'])} — {md(label)}", expanded=False):
            try:
                chunk = api().get(f"/chunks/{c['chunk_id'].replace('#', '%23')}")
                st.code(chunk["text"], language=None, wrap_lines=True)
                if chunk.get("provenance"):
                    st.caption(f"Provenance: {chunk['provenance']}")
            except RuntimeError as exc:
                st.error(md(exc))


def render_report(rep: dict[str, Any], key: str) -> None:
    status = rep["status"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Status", f"{STATUS_ICON.get(status, '')} {status}")
    c2.metric("Evidence", rep["evidence_sufficiency"])
    c3.metric("Report", rep["incident_id"])
    st.caption(f"{md(rep['machine_id'])} · {md(rep['error_code'])} · run {md(rep.get('run_id') or '-')} · "
               f"{rep['timestamp'][:19].replace('T', ' ')} UTC · synthetic data")
    for w in rep.get("warnings", []):
        st.warning(md(w), icon="⚠️")
    if status == "ABSTAINED":
        st.info(f"**No cause suggested.** {md(rep.get('abstention_reason'))}", icon="⚪")
    if rep.get("confirmed_cause_id") or rep.get("confirmed_cause"):
        st.success(f"**Confirmed by {md(rep.get('reviewed_by'))}:** {md(rep.get('confirmed_cause_id'))} "
                   f"{md(rep.get('confirmed_cause'))}\n\n**Resolution:** {md(rep.get('human_resolution') or '-')}",
                   icon="✅")
    if rep["suggested_causes"]:
        st.subheader("Suggested causes")
        st.caption("Suggestions from the evidence below. They are not confirmed until a person approves them.")
        for n, cause in enumerate(rep["suggested_causes"], start=1):
            st.markdown(f"**{n}. {md(cause.get('cause_id') or 'Free-text cause')}** — {md(cause['description'])}")
            st.progress(float(cause["confidence"]), text=f"confidence {cause['confidence']:.2f}")
            if cause.get("support_notes"):
                st.caption(f"Verification: {md(cause['support_notes'])}")
            citation_list(cause["citations"], key=f"{key}-c{n}")
    if rep["troubleshooting_steps"]:
        st.subheader("Troubleshooting checks")
        st.caption("For qualified staff only. Follow lockout/tagout. Rootline does not run any of these.")
        for n, step in enumerate(rep["troubleshooting_steps"], start=1):
            cites = ", ".join(code(c["chunk_id"]) for c in step["citations"])
            st.markdown(f"{n}\\. {md(step['step'])}" + (f" — source: {cites}" if cites else ""))
