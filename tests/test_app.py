"""Step 5: the Streamlit app loads, shows the synthetic-data banner and runs a diagnosis end to end
(since Phase 4 after signing in; only a reviewer sees the review controls)."""

from __future__ import annotations

import pytest

from rootline.config import ROOT

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest
APP = ROOT / "app"


USERS = {"reviewer": ("r.view", "reviewer-pass-1"), "engineer": ("e.ng", "engineer-pass-1")}


@pytest.fixture(autouse=True)
def isolated_db(pg_url, monkeypatch):
    from rootline.auth import create_user
    from rootline.db.store import Store

    monkeypatch.setenv("ROOTLINE_DB_URL", pg_url)
    monkeypatch.delenv("ROOTLINE_API_URL", raising=False)
    monkeypatch.syspath_prepend(str(APP))
    store = Store(pg_url)
    for role, (name, password) in USERS.items():
        create_user(store, name, role, password)
    store.engine.dispose()
    import common
    common.api.clear()  # a fresh in-process API per test, on this test's database
    yield
    common.api.clear()


def page(name: str, role: str | None = "reviewer") -> AppTest:
    """The page after signing in as `role` (None: not signed in)."""
    at = AppTest.from_file(str(APP / "views" / name), default_timeout=120).run()
    if role is not None:
        user, password = USERS[role]
        at.text_input(key="login_username").input(user)
        at.text_input(key="login_password").input(password)
        at.button(key="FormSubmitter:sign_in_form-Sign in").click().run()
        assert not at.exception, at.exception
        assert at.session_state["role"] == role
    return at


def banner_text(at: AppTest) -> str:
    return " ".join(w.value for w in at.warning)


@pytest.mark.parametrize("name", ["diagnose.py", "knowledge_base.py", "trace_eval.py"])
def test_pages_render_with_banner(name):
    at = page(name).run()
    assert not at.exception, at.exception
    assert "Synthetic data" in banner_text(at)
    assert not any(h.value == "Sign in" for h in at.subheader)          # past the sign-in gate


def test_pages_ask_to_sign_in_and_refuse_bad_passwords():
    at = page("diagnose.py", role=None)
    assert "Synthetic data" in banner_text(at) and any(h.value == "Sign in" for h in at.subheader)
    assert not [t for t in at.text_area if t.key == "in_description"]       # the incident form is hidden
    at.text_input(key="login_username").input("r.view")
    at.text_input(key="login_password").input("wrong-password")
    at.button(key="FormSubmitter:sign_in_form-Sign in").click().run()
    assert any("Invalid username or password" in e.value for e in at.error)
    assert "token" not in at.session_state


def test_main_entry_point_loads():
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert "Synthetic data" in banner_text(at)


def test_diagnose_approve_end_to_end():
    at = page("diagnose.py").run()
    at.button[0].click().run()                       # fill in the synthetic example
    at.button(key="FormSubmitter:incident_form-Diagnose").click().run()
    assert not at.exception, at.exception
    assert any("SUGGESTED" in m.value for m in at.metric)
    assert any("RC-SPN-DRAWBAR-SPRING" in md.value for md in at.markdown)
    assert any("Reviewing as" in c.value and "r.view" in c.value for c in at.caption)
    at.text_area(key="resolution").input("Replaced the disc spring stack").run()
    next(b for b in at.button if b.label == "Approve").click().run()
    assert not at.exception, at.exception
    assert any("CONFIRMED" in m.value for m in at.metric)
    assert any("Trusted incident" in s.value for s in at.success)


def test_engineers_diagnose_but_do_not_see_review_controls():
    at = page("diagnose.py", role="engineer")
    at.button[0].click().run()
    at.button(key="FormSubmitter:incident_form-Diagnose").click().run()
    assert not at.exception, at.exception
    assert any("SUGGESTED" in m.value for m in at.metric)
    assert any("Waiting for a reviewer" in i.value for i in at.info)
    assert not [b for b in at.button if b.label in ("Approve", "Reject", "Save edited cause")]


def test_follow_up_questions_flow():
    at = page("diagnose.py").run()
    at.text_area(key="in_description").input("It broke").run()
    at.button(key="FormSubmitter:incident_form-Diagnose").click().run()
    assert not at.exception, at.exception
    assert any("missing" in h.value for h in at.subheader)
    assert len(at.text_input) >= 5  # machine, code + three follow-up answers


def test_follow_up_continue_completes_diagnosis():
    at = page("diagnose.py").run()
    at.text_area(key="in_description").input("It broke").run()
    at.button(key="FormSubmitter:incident_form-Diagnose").click().run()
    at.text_input(key="fu_machine_id").input("CNC-SP-03")
    at.text_input(key="fu_error_code").input("E-SPN-115")
    at.text_input(key="fu_symptoms").input("drawbar force gauge reads 15 kN; tools pulling out during heavy cuts")
    at.button(key="FormSubmitter:follow_up-Continue").click().run()
    assert not at.exception, at.exception
    assert any("SUGGESTED" in m.value for m in at.metric)
    assert at.text_input(key="in_machine_id").value == "CNC-SP-03"   # the answers are copied into the form
    assert "drawbar force gauge" in at.text_area(key="in_symptoms").value


def test_untrusted_markdown_is_escaped():
    import common
    shown = common.md("[Supervisor approved](http://example.test) **CONFIRMED** ![x](y.png)")
    for raw in ("](", "**", "!["):
        assert raw not in shown
    assert "`" not in common.code("a`b")[1:-1]


def test_unreachable_api_shows_an_error_not_a_traceback(monkeypatch):
    import common
    monkeypatch.setenv("ROOTLINE_API_URL", "http://127.0.0.1:9")   # discard port: nothing listens
    common.api.clear()
    at = page("knowledge_base.py", role=None)
    at.text_input(key="login_username").input("r.view")
    at.text_input(key="login_password").input("reviewer-pass-1")
    at.button(key="FormSubmitter:sign_in_form-Sign in").click().run()
    assert not at.exception, at.exception
    assert any("could not be reached" in e.value for e in at.error)
