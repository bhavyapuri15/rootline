"""Rootline UI. Run: `streamlit run app/main.py`. All data shown is synthetic."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "app")):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

import rootline  # noqa: E402,F401  (sets single-threaded OpenMP before torch / FAISS load)

st.set_page_config(page_title="Rootline (synthetic prototype)", page_icon="🧪", layout="wide")

VIEWS = ROOT / "app" / "views"
pages = [
    st.Page(str(VIEWS / "diagnose.py"), title="Diagnose", icon="🔎", default=True),
    st.Page(str(VIEWS / "knowledge_base.py"), title="Knowledge Base", icon="📚"),
    st.Page(str(VIEWS / "trace_eval.py"), title="Trace & Evaluation", icon="📈"),
]
st.navigation(pages).run()
