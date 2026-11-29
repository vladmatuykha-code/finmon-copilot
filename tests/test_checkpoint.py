"""Контрольні точки, відновлення після збою і людина в контурі — без звернень до API.

Кожен «новий процес» — новий Copilot з новим з'єднанням до того самого файлу SQLite і новою
фейковою моделлю: нічого не переживає збій, крім того, що граф записав у checkpointer.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from finmon import tools as tools_mod
from finmon.agents.graph import Copilot, normalize_answer
from finmon.checkpoint import make_checkpointer
from finmon.store import get_bank

from .fakes import ScriptedLLM, SimulatedCrash, r03_alert

ROOT = Path(__file__).resolve().parents[1]
FULL_RUN = ["triage", "investigator", "investigator", "reviewer", "investigator", "investigator", "reviewer"]
VOLATILE = {"latency_s", "thread_id", "human_wait_s"}


def _copilot(db: Path, llm) -> Copilot:
    """«Новий процес»: окреме з'єднання з базою, власна модель, жодного спільного стану в пам'яті."""
    return Copilot("eval", llm=llm, checkpointer=make_checkpointer(f"sqlite:///{db}"))


def _stable(fin: dict) -> dict:
    return {k: v for k, v in fin.items() if k not in VOLATILE}


@pytest.fixture
def alert():
    return r03_alert(get_bank("eval"))


@pytest.fixture
def reference(alert, tmp_path):
    """Прогін без збою: з ним порівнюємо відновлені."""
    aid, tx = alert
    llm = ScriptedLLM(tx)
    res = _copilot(tmp_path / "ref.sqlite", llm).run(aid, "haiku")
    assert llm.calls == FULL_RUN
    return res["final"]


@pytest.fixture
def tool_runs(monkeypatch):
    """Лічильник реальних виконань інструментів (у межах поточного «процесу»)."""
    runs: list[str] = []
    orig = tools_mod.ToolBox.run

    def run(self, name, args):
        runs.append(name)
        return orig(self, name, args)
    monkeypatch.setattr(tools_mod.ToolBox, "run", run)
    return runs


# ---------------------------------------------------------------- відновлення після збою
def test_resume_after_crash_skips_finished_nodes(alert, reference, tmp_path, tool_runs):
    aid, tx = alert
    db = tmp_path / "cp.sqlite"
    first = ScriptedLLM(tx, crash_at=5)  # падає на 5-му виклику: розслідувач після повернення на доопрацювання
    cp1 = _copilot(db, first)
    with pytest.raises(SimulatedCrash):
        cp1.start(aid, "haiku", thread_id=f"{aid}:crash")
    assert first.calls == FULL_RUN[:4]
    st = cp1.status(f"{aid}:crash")
    assert st["status"] == "interrupted" and st["next"] == ["investigator"] and st["llm_calls_done"] == 4
    tool_runs.clear()

    second = ScriptedLLM(tx)
    res = _copilot(db, second).resume(f"{aid}:crash")
    assert res["status"] == "done"
    # triage, перший прохід розслідувача і перша рецензія не повторювались
    assert second.calls == ["investigator", "investigator", "reviewer"]
    assert tool_runs == ["search_regulations"]  # лише пошук другого проходу
    fin = res["final"]
    assert fin["llm_calls"] == len(FULL_RUN) and fin["tool_calls"] == 3
    assert _stable(fin) == _stable(reference)


def test_resume_mid_react_loop(alert, reference, tmp_path, tool_runs):
    """Збій між викликом інструмента і наступним ходом моделі: інструмент не перезапускається."""
    aid, tx = alert
    db = tmp_path / "cp.sqlite"
    with pytest.raises(SimulatedCrash):
        _copilot(db, ScriptedLLM(tx, crash_at=3)).start(aid, "haiku", thread_id=f"{aid}:react")
    assert tool_runs == ["search_regulations", "get_transactions"]
    tool_runs.clear()
    second = ScriptedLLM(tx)
    res = _copilot(db, second).resume(f"{aid}:react")
    assert second.calls == FULL_RUN[2:]
    assert tool_runs == ["search_regulations"]  # лише другий прохід; результати першого — з контрольної точки
    assert _stable(res["final"]) == _stable(reference)
    # verify бачить знайдене до збою: транзакції і посилання першого проходу перевірені, вигадане — ні
    v = res["final"]["verification"]
    assert v["legal_refs_not_from_search"] == ["fake-chunk"] and v["legal_refs_total"] == 3
    assert v["nonexistent_or_foreign_tx"] == ["T999999"]
    assert res["final"]["legal_basis"] and all(b["chunk_id"] != "fake-chunk" for b in res["final"]["legal_basis"])


def test_resume_after_hard_kill(alert, reference, tmp_path):
    """Процес убито (os._exit, як kill -9) на 4-му виклику моделі; інший процес завершує розбір."""
    aid, tx = alert
    db = tmp_path / "cp.sqlite"
    script = textwrap.dedent(f"""
        from finmon.agents.graph import Copilot
        from finmon.checkpoint import make_checkpointer
        from tests.fakes import ScriptedLLM
        cp = Copilot("eval", llm=ScriptedLLM({tx!r}, crash_at=4, crash_mode="exit"), checkpointer=make_checkpointer({f"sqlite:///{db}"!r}))
        cp.start({aid!r}, "haiku", thread_id={aid + ":kill"!r})
        print("НЕ МАЛО ДІЙТИ СЮДИ")
    """)
    p = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 137, p.stderr[-2000:]
    assert "НЕ МАЛО" not in p.stdout
    second = ScriptedLLM(tx)
    cp2 = _copilot(db, second)
    assert cp2.status(f"{aid}:kill")["next"] == ["reviewer"]
    res = cp2.resume(f"{aid}:kill")
    assert second.calls == FULL_RUN[3:]
    assert _stable(res["final"]) == _stable(reference)


def test_resume_unknown_thread(tmp_path):
    with pytest.raises(KeyError):
        _copilot(tmp_path / "cp.sqlite", ScriptedLLM("T1")).resume("A000:nope")


# ---------------------------------------------------------------- людина в контурі
def test_hitl_pauses_before_finalize_and_analyst_approves(alert, reference, tmp_path):
    aid, tx = alert
    llm = ScriptedLLM(tx)
    cp = _copilot(tmp_path / "cp.sqlite", llm)
    st = cp.start(aid, "haiku", hitl=True, thread_id=f"{aid}:ok")
    assert st["status"] == "awaiting_analyst" and "final" not in st
    p = st["proposal"]
    assert p["proposed_decision"] == "ESCALATE" and p["confidence"] == "high"
    assert [b["chunk_id"] for b in p["legal_basis"]] != [] and all(b["chunk_id"] != "fake-chunk" for b in p["legal_basis"])
    assert p["indicators"] and p["verification"]["nonexistent_or_foreign_tx"] == ["T999999"]
    assert llm.calls == FULL_RUN
    with pytest.raises(ValueError):
        cp.resume(f"{aid}:ok")  # без рішення аналітика не продовжуємо

    res = cp.resume(f"{aid}:ok", {"action": "approve", "analyst": "Іваненко О."})
    assert llm.calls == FULL_RUN  # рішення людини не викликає модель
    fin = res["final"]
    assert fin["decided_by"] == "analyst" and fin["analyst"] == "Іваненко О." and fin["override"] is False
    assert fin["decision"] == fin["model_decision"] == "ESCALATE"
    assert {k: v for k, v in _stable(fin).items() if k not in ("decided_by", "analyst")} == \
           {k: v for k, v in _stable(reference).items() if k not in ("decided_by", "analyst")}
    assert cp.resume(f"{aid}:ok")["status"] == "done"  # повторне продовження завершеного розбору нічого не змінює


def test_hitl_override_survives_restart(alert, tmp_path):
    aid, tx = alert
    db = tmp_path / "cp.sqlite"
    st = _copilot(db, ScriptedLLM(tx)).start(aid, "haiku", hitl=True, thread_id=f"{aid}:ovr")
    assert st["status"] == "awaiting_analyst"
    # сервіс перезапущено: інший Copilot бачить ту саму пропозицію і приймає рішення аналітика
    llm2 = ScriptedLLM(tx)
    cp2 = _copilot(db, llm2)
    assert cp2.status(f"{aid}:ovr")["proposal"] == st["proposal"]
    fin = cp2.resume(f"{aid}:ovr", {"action": "override", "decision": "REQUEST_INFO", "analyst": "Петренко", "comment": "клієнт надав договір"})["final"]
    assert llm2.calls == []
    assert fin["decision"] == "REQUEST_INFO" and fin["model_decision"] == "ESCALATE"
    assert fin["override"] is True and fin["decided_by"] == "analyst" and fin["analyst_comment"] == "клієнт надав договір"
    assert fin["llm_calls"] == len(FULL_RUN)


def test_auto_approve_same_as_without_checkpointer(alert, reference):
    """Пакетна оцінка: hitl вимкнено, рішення моделі приймається автоматично — результат як без контрольних точок."""
    aid, tx = alert
    fin = Copilot("eval", llm=ScriptedLLM(tx), checkpointer=None).run(aid, "haiku")["final"]
    assert fin["decided_by"] == "model" and fin["override"] is False and fin["analyst"] is None
    assert _stable(fin) == _stable(reference)
    with pytest.raises(RuntimeError):
        Copilot("eval", llm=ScriptedLLM(tx), checkpointer=None).start(aid, "haiku", hitl=True)


def test_normalize_answer():
    assert normalize_answer("approve")["action"] == "approve"
    assert normalize_answer("close") == {"action": "override", "decision": "CLOSE", "analyst": "analyst", "comment": ""}
    with pytest.raises(ValueError):
        normalize_answer({"action": "override", "decision": "MAYBE"})
    with pytest.raises(ValueError):
        normalize_answer({"action": "delete"})


# ---------------------------------------------------------------- бекенди і серіалізація
def test_checkpoint_backends(tmp_path):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.sqlite import SqliteSaver
    assert make_checkpointer("none") is None
    assert isinstance(make_checkpointer("memory"), InMemorySaver)
    assert isinstance(make_checkpointer(f"sqlite:///{tmp_path}/x/cp.sqlite"), SqliteSaver)
    assert (tmp_path / "x" / "cp.sqlite").exists()
    with pytest.raises(ValueError):
        make_checkpointer("redis://localhost")


def test_gemini_blocks_roundtrip_through_state():
    """Історія з блоками Gemini після контрольної точки: thought_signature і виклик інструмента не губляться."""
    from google.genai import types

    from finmon.llm import Block, dump_blocks, load_messages, to_gemini
    part = types.Part(function_call=types.FunctionCall(name="get_client_profile", args={"client_id": "C1"}, id="g1"), thought_signature=b"\x00sig")
    blocks = [Block("tool_use", id="g1", name="get_client_profile", input={"client_id": "C1"}, raw=part)]
    stored = [{"role": "user", "content": "розслідуй"}, {"role": "assistant", "content": dump_blocks(blocks)}]
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    serde = JsonPlusSerializer()
    restored = load_messages(serde.loads_typed(serde.dumps_typed(stored)))
    b = restored[1]["content"][0]
    assert isinstance(b, Block) and b.raw.thought_signature == b"\x00sig"
    assert to_gemini(restored)[1].parts[0].function_call.name == "get_client_profile"
