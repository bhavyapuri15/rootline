"""Step 5: the Streamlit app loads, shows the synthetic-data banner and runs a diagnosis end to end."""

from __future__ import annotations

import pytest

from rootline.config import ROOT

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest
APP = ROOT / "app"


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ROOTLINE_DB_URL", f"sqlite:///{tmp_path / 'ui.db'}")
    monkeypatch.delenv("ROOTLINE_API_URL", raising=False)
    monkeypatch.syspath_prepend(str(APP))
    import common
    common.api.clear()  # a fresh in-process API per test, on this test's database
    yield
    common.api.clear()


def page(name: str) -> AppTest:
    return AppTest.from_file(str(APP / "views" / name), default_timeout=120)


def banner_text(at: AppTest) -> str:
    return " ".join(w.value for w in at.warning)


@pytest.mark.parametrize("name", ["diagnose.py", "knowledge_base.py", "trace_eval.py"])
def test_pages_render_with_banner(name):
    at = page(name).run()
    assert not at.exception, at.exception
    assert "Synthetic data" in banner_text(at)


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
    at.text_input(key="reviewer").input("j.doe").run()
    at.text_area(key="resolution").input("Replaced the disc spring stack").run()
    next(b for b in at.button if b.label == "Approve").click().run()
    assert not at.exception, at.exception
    assert any("CONFIRMED" in m.value for m in at.metric)
    assert any("Trusted incident" in s.value for s in at.success)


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
    at = page("knowledge_base.py").run()
    assert not at.exception, at.exception
    assert any("could not be reached" in e.value for e in at.error)
