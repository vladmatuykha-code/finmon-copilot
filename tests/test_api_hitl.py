"""HTTP API людини в контурі: пауза, стан, рішення аналітика, відновлення — з фейковою моделлю."""
from fastapi.testclient import TestClient

from finmon import api
from finmon.agents.graph import Copilot
from finmon.checkpoint import make_checkpointer

from .fakes import ScriptedLLM, SimulatedCrash, r03_alert


def test_api_hitl_flow(monkeypatch, tmp_path):
    aid, tx = r03_alert(api.copilot.bank)
    llm = ScriptedLLM(tx)
    monkeypatch.setattr(api, "copilot", Copilot("eval", llm=llm, checkpointer=make_checkpointer(f"sqlite:///{tmp_path}/cp.sqlite")))
    c = TestClient(api.app)

    r = c.post(f"/alerts/{aid}/investigate", params={"config": "haiku", "hitl": True}).json()
    assert r["status"] == "awaiting_analyst" and r["proposal"]["proposed_decision"] == "ESCALATE"
    tid = r["thread_id"]
    assert c.get(f"/investigations/{tid}").json()["status"] == "awaiting_analyst"
    assert c.post(f"/investigations/{tid}/resume").status_code == 409
    assert c.post(f"/investigations/{tid}/decision", json={"action": "override"}).status_code == 422

    fin = c.post(f"/investigations/{tid}/decision", json={"action": "override", "decision": "CLOSE", "analyst": "Петренко", "comment": "хибне"}).json()
    assert fin["status"] == "done" and fin["decision"] == "CLOSE" and fin["model_decision"] == "ESCALATE"
    assert fin["decided_by"] == "analyst" and fin["override"] is True and fin["analyst"] == "Петренко"
    assert c.get(f"/investigations/{tid}").json()["decision"] == "CLOSE"
    assert c.post(f"/investigations/{tid}/decision", json={"action": "approve"}).status_code == 409
    assert c.get("/investigations/A000:none").status_code == 404

    # без hitl — як раніше: одразу звіт, рішення моделі прийнято автоматично
    fin = c.post(f"/alerts/{aid}/investigate", params={"config": "haiku"}).json()
    assert fin["status"] == "done" and fin["decided_by"] == "model" and "trace" in fin


def test_api_resume_after_crash(monkeypatch, tmp_path):
    aid, tx = r03_alert(api.copilot.bank)
    db = f"sqlite:///{tmp_path}/cp.sqlite"
    cp = Copilot("eval", llm=ScriptedLLM(tx, crash_at=4), checkpointer=make_checkpointer(db))
    try:
        cp.start(aid, "haiku", thread_id=f"{aid}:api")
    except SimulatedCrash:
        pass
    llm = ScriptedLLM(tx)
    monkeypatch.setattr(api, "copilot", Copilot("eval", llm=llm, checkpointer=make_checkpointer(db)))
    c = TestClient(api.app)
    assert c.get(f"/investigations/{aid}:api").json()["status"] == "interrupted"
    fin = c.post(f"/investigations/{aid}:api/resume").json()
    assert fin["status"] == "done" and fin["llm_calls"] == 7 and llm.calls == ["reviewer", "investigator", "investigator", "reviewer"]
