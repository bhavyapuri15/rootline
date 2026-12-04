"""Phase 4: a run paused for approval resumes correctly after the API process is killed and restarted.

The API runs as a real `uvicorn` process on a test database. A diagnosis pauses in await_approval
(LangGraph interrupt, Postgres checkpoint); the process is killed (SIGKILL, nothing is flushed on
exit) and a new one is started; the reviewer's approval then resumes the stored run.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest

from rootline.auth import create_user
from rootline.config import ROOT
from rootline.db.store import Store

SPRING = {"machine_id": "CNC-SP-02", "error_code": "E-SPN-115",
          "description": "Tool pulled out of the taper while face milling on CNC-SP-02.",
          "symptoms": ["clamp force measured at 14.5 kN on the force gauge", "tool pulled out while face milling",
                       "unclamp completes normally"]}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Api:
    def __init__(self, db_url: str, port: int):
        env = {**os.environ, "ROOTLINE_DB_URL": db_url, "LLM_API_KEY": "", "LLM_BASE_URL": "", "LLM_MODEL": "",
               "OTEL_EXPORTER_OTLP_ENDPOINT": "", "LOG_LEVEL": "WARNING"}
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "rootline.api.app:app", "--host", "127.0.0.1",
                                      "--port", str(port)], cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE)
        self.url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"API exited: {self.proc.stderr.read().decode()[-2000:]}")  # type: ignore[union-attr]
            try:
                if httpx.get(f"{self.url}/health", timeout=30).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.5)
        raise TimeoutError("API did not start")

    def kill(self) -> None:
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait(timeout=30)


@pytest.fixture()
def db(pg_url):
    store = Store(pg_url)
    create_user(store, "r.view", "reviewer", "reviewer-pass-1")
    yield pg_url, store
    store.engine.dispose()


def test_a_paused_run_resumes_after_the_api_process_restarts(db):
    url, store = db
    port = free_port()
    api = Api(url, port)
    try:
        token = httpx.post(f"{api.url}/api/v1/auth/token", json={"username": "r.view", "password": "reviewer-pass-1"},
                           timeout=30).json()["access_token"]
        auth = {"Authorization": f"Bearer {token}"}
        out = httpx.post(f"{api.url}/api/v1/diagnose", json=SPRING, headers=auth, timeout=120).json()
        run_id, report_id = out["run_id"], out["report"]["incident_id"]
        assert out["awaiting_approval"] is True and out["report"]["status"] == "SUGGESTED"
    finally:
        api.kill()

    assert store.run_awaiting_approval(run_id)                     # the pause outlived the process
    api = Api(url, port)                                            # a new process, same database
    try:
        run = httpx.get(f"{api.url}/api/v1/runs/{run_id}", headers=auth, timeout=30).json()
        assert run["awaiting_approval"] is True
        r = httpx.post(f"{api.url}/api/v1/reports/{report_id}/approve", headers=auth, timeout=60,
                       json={"resolution": "Replaced the disc spring stack; clamp force back to 20 kN."})
        assert r.status_code == 200, r.text
        assert r.json()["report"]["status"] == "CONFIRMED" and r.json()["report"]["reviewed_by"] == "r.view"
        run = httpx.get(f"{api.url}/api/v1/runs/{run_id}", headers=auth, timeout=30).json()
        assert run["awaiting_approval"] is False
        resumed = [e for e in run["trace"] if e["kind"] == "node" and e["name"] == "await_approval"]
        assert len(resumed) == 1 and resumed[0]["data"]["resumed"] is True
        assert resumed[0]["data"]["action"] == "approve" and resumed[0]["data"]["reviewer"] == "r.view"
        assert [e["seq"] for e in run["trace"]] == list(range(1, len(run["trace"]) + 1))
        audit = [a["action"] for a in httpx.get(f"{api.url}/api/v1/audit", params={"entity_id": run_id},
                                                 headers=auth, timeout=30).json()]
        assert "resume_run" in audit and "resume_run_failed" not in audit
    finally:
        api.kill()
