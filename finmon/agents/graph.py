"""Мультиагентний граф на LangGraph з контрольними точками і рішенням аналітика.

    load_context → triage → investigator ⇄ tools → verify → reviewer ─┬─ approve → propose → human_review → finalize
                                 ▲                                    │                         (interrupt)
                                 └─────────── revise (до 1 разу) ─────┘

* triage       — LLM, структурована відповідь: гіпотези і план перевірки;
* investigator — LLM з інструментами (цикл ReAct): один хід моделі за раз, інструменти — окремий вузол tools;
* verify       — без LLM: перевіряє, що кожна транзакція і кожне посилання на закон справжні;
* reviewer     — LLM, другий погляд: приймає висновок або повертає на доопрацювання;
* propose      — без LLM: пропозиція рішення з перевіреними доказами для аналітика;
* human_review — з hitl=True граф зупиняється (interrupt) і чекає Command(resume=...) від аналітика;
                 з hitl=False рішення моделі приймається автоматично (пакетна оцінка);
* finalize     — без LLM: збирає звіт, хто ухвалив рішення, вартість і час.

Весь стан розслідування (історія діалогу розслідувача, що агент бачив в інструментах, журнали) лежить
у State, а не в замиканнях Python: після кожного вузла він записується в checkpointer
(finmon/checkpoint.py) під thread_id = «<alert_id>:<run_id>». Тому розбір, що впав, продовжується
з останнього завершеного вузла, а пауза на рішення аналітика переживає перезапуск процесу.

Безпека (finmon/privacy.py, finmon/safety.py): персональні дані маскуються в LLM.call. Таблиця
псевдонімів розбору (Vault) теж лежить у State (pii_vault) і відновлюється перед кожним вузлом —
тому після відновлення в новому процесі модель бачить ті самі псевдоніми, а звіт розмасковується
правильно. Дані банку для моделі позначені як недовірені, знахідки детектора prompt injection
(injection_flags) і журнал меж інструментів (scope у tool_log) — теж у State.
"""
from __future__ import annotations

import json
import operator
import time
import uuid
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .. import obs, privacy, safety
from ..checkpoint import make_checkpointer
from ..config import AGENT_CONFIGS, INJECTION_DEFENCES, MAX_REVISIONS, MAX_TOOL_TURNS, PII_MASKING
from ..llm import LLM, dump_blocks, load_messages
from ..store import Bank, get_bank
from ..tools import TOOLS, ToolBox
from . import prompts
from .schemas import InvestigationResult, ReviewResult, TriageResult

DECISIONS = ("ESCALATE", "REQUEST_INFO", "CLOSE")
RECURSION_LIMIT = 80  # кожен хід розслідувача з інструментами — 2 кроки графа; 2 проходи по 9 ходів + решта вузлів


class State(TypedDict, total=False):
    alert_id: str
    thread_id: str
    config: str
    hitl: bool
    alert: dict
    context: dict
    triage: dict
    # розслідувач: історія діалогу (прості словники), номер ходу в поточному проході і те, що агент бачив
    inv_messages: list
    inv_turn: int
    inv_next: str
    seen_tx: list
    seen_chunks: dict
    # безпека: таблиця псевдонімів ПД (лише локально, у контрольній точці) і знахідки детектора injection
    pii_vault: dict
    injection_flags: list
    investigation: dict
    verification: dict
    review: dict
    revisions: int
    feedback: list[str]
    rerun: bool
    proposal: dict
    proposed_at: float
    human: dict
    usage: Annotated[list, operator.add]
    tool_log: Annotated[list, operator.add]
    final: dict
    started: float


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def new_thread_id(alert_id: str) -> str:
    return f"{alert_id}:{uuid.uuid4().hex[:8]}"


def normalize_answer(answer: Any) -> dict:
    """Відповідь аналітика → {"action", "decision", "analyst", "comment"}.

    Приймає "approve", рішення ("ESCALATE" | "REQUEST_INFO" | "CLOSE") або словник
    {"action": "approve" | "override", "decision": ..., "analyst": ..., "comment": ...}.
    """
    if isinstance(answer, str):
        a = answer.strip()
        answer = {"action": "approve"} if a.lower() == "approve" else {"action": "override", "decision": a.upper()}
    if not isinstance(answer, dict):
        raise ValueError("Відповідь аналітика має бути рядком або словником")
    action = str(answer.get("action", "override" if answer.get("decision") else "approve")).lower()
    if action not in ("approve", "override"):
        raise ValueError("action має бути approve або override")
    decision = answer.get("decision")
    if action == "override":
        decision = str(decision or "").upper()
        if decision not in DECISIONS:
            raise ValueError(f"Для override потрібне рішення: {', '.join(DECISIONS)}")
    return {"action": action, "decision": decision if action == "override" else None,
            "analyst": str(answer.get("analyst") or "analyst"), "comment": str(answer.get("comment") or "")}


class Copilot:
    def __init__(self, dataset: str = "eval", llm: LLM | None = None, retriever_strategy: str = "structural_short", embed_model: str = "minilm",
                 prompt_version: str = "v3", checkpointer: Any = "env", mask_pii: bool | None = None, defences: bool | None = None):
        self.prompt_version = prompt_version
        self.mask_pii = PII_MASKING if mask_pii is None else mask_pii
        self.defences = INJECTION_DEFENCES if defences is None else defences
        self.bank: Bank = get_bank(dataset)
        self.llm = llm or LLM()
        self.retriever_strategy = retriever_strategy
        self.embed_model = embed_model
        # "env" — бекенд з FINMON_CHECKPOINT (за замовчуванням SQLite), None — без контрольних точок, або готовий checkpointer
        self.checkpointer = make_checkpointer() if checkpointer == "env" else checkpointer
        self._graph = None

    @property
    def graph(self):
        if self._graph is None:
            self._graph = self.build()
        return self._graph

    def _toolbox(self, s: State) -> ToolBox:
        """ToolBox з пам'яттю, відновленою зі стану: після перезапуску verify бачить те саме, що й до збою."""
        tb = ToolBox(self.bank, s["alert"]["client_id"], self.retriever_strategy, self.embed_model,
                     privacy=privacy.current(), defences=self.defences)
        tb.seen_tx = set(s.get("seen_tx") or [])
        tb.seen_chunks = dict(s.get("seen_chunks") or {})
        tb.flags = list(s.get("injection_flags") or [])
        return tb

    def vault_of(self, s: dict) -> privacy.Vault | None:
        """Таблиця псевдонімів зі стану (або нова) — однакова до і після відновлення розбору."""
        return privacy.Vault.load(self.bank, s.get("pii_vault")) if self.mask_pii else None

    def unmask(self, s: dict, obj):
        v = self.vault_of(s)
        return v.unmask_obj(obj) if v is not None else obj

    def _private(self, fn):
        """Обгортка вузла: активує таблицю псевдонімів зі стану на час вузла і повертає оновлену в State."""
        def node(s: State) -> State:
            vault = self.vault_of(s)
            token = privacy.activate(vault)
            try:
                out = fn(s)
            finally:
                privacy.deactivate(token)
            if vault is not None:
                out = {**(out or {}), "pii_vault": vault.dump()}
            return out
        node.__name__ = fn.__name__
        return node

    # ------------------------------------------------------------------
    def build(self):
        bank = self.bank
        P = {n: prompts.get(n, self.prompt_version, secure=self.defences, masked=self.mask_pii) for n in ("triage", "investigator", "reviewer")}
        defences = self.defences

        def data(obj) -> str:
            """Дані банку в повідомленні моделі: з захистом — позначені детектором і в межах <bank_data>."""
            return safety.wrap("bank_data", safety.sanitize(obj)) if defences else _j(obj)

        def roles(s: State) -> dict[str, str]:
            return AGENT_CONFIGS[s["config"]]

        def load_context(s: State) -> State:
            alert = bank.alert(s["alert_id"])
            prof = bank.profile(alert["client_id"])
            flags = [{"source": src, **f} for src, obj in (("alert", alert), ("profile", prof)) for f in safety.scan_obj(obj)]
            return {"alert": alert, "context": {"profile": prof, "account_stats": bank.features(alert["client_id"])}, "revisions": 0, "feedback": [],
                    "inv_messages": [], "inv_turn": 0, "seen_tx": [], "seen_chunks": {}, "injection_flags": flags, "pii_vault": {}, "started": time.time()}

        def triage(s: State) -> State:
            msg, u = self.llm.call(node="triage", model_key=roles(s)["triage"], system=P["triage"], output_format=TriageResult, max_tokens=8000,
                                   messages=[{"role": "user", "content": f"Спрацювання:\n{data(s['alert'])}\n\nКлієнт і показники рахунку:\n{data(s['context'])}"}])
            return {"triage": msg.parsed_output.model_dump(), "usage": [u.as_dict()]}

        def investigator(s: State) -> State:
            """Один хід розслідувача. Виклики інструментів виконує вузол tools, і після кожного ходу є контрольна точка."""
            msgs, turn = list(s.get("inv_messages") or []), s.get("inv_turn", 0)
            if turn == 0:
                if not msgs:
                    msgs.append({"role": "user", "content": (
                        f"Спрацювання:\n{data(s['alert'])}\n\nГіпотези і план від агента первинного розбору:\n{_j(s['triage'])}\n\n"
                        f"client_id = {s['alert']['client_id']}. Розслідуй і дай висновок.")})
                else:
                    msgs.append({"role": "user", "content": "Старший аналітик повернув висновок на доопрацювання:\n- " + "\n- ".join(s["feedback"]) + "\nДоперевір і дай оновлений висновок."})
            last = turn == MAX_TOOL_TURNS
            if last:
                msgs.append({"role": "user", "content": "Ліміт викликів інструментів вичерпано. Дай висновок на основі зібраного."})
            msg, u = self.llm.call(node="investigator", model_key=roles(s)["investigator"], system=P["investigator"],
                                   messages=load_messages(msgs), tools=None if last else TOOLS, output_format=InvestigationResult)
            msgs.append({"role": "assistant", "content": dump_blocks(msg.content)})
            out: State = {"usage": [u.as_dict()], "inv_turn": turn + 1}
            calls = [b for b in msg.content if b.type == "tool_use"]
            if msg.stop_reason == "tool_use" and calls:
                return {**out, "inv_messages": msgs, "inv_next": "tools"}
            if msg.parsed_output is not None:
                return {**out, "inv_messages": msgs, "inv_next": "verify", "investigation": msg.parsed_output.model_dump()}
            if last:
                raise RuntimeError("Розслідувач не дав висновку")
            msgs.append({"role": "user", "content": "Дай висновок строго у форматі відповіді."})
            return {**out, "inv_messages": msgs, "inv_next": "investigator"}

        def route_after_investigator(s: State) -> str:
            return s["inv_next"]

        def tools(s: State) -> State:
            tb = self._toolbox(s)
            msgs = list(s["inv_messages"])
            results = []
            for c in _tool_calls(msgs[-1]):
                out, err = tb.run(c["name"], c["input"])
                results.append({"type": "tool_result", "tool_use_id": c["id"], "content": out, "is_error": err})
            msgs.append({"role": "user", "content": results})
            return {"inv_messages": msgs, "seen_tx": sorted(tb.seen_tx), "seen_chunks": tb.seen_chunks, "tool_log": tb.log, "injection_flags": tb.flags}

        def verify(s: State) -> State:
            cid = s["alert"]["client_id"]
            seen_tx, seen_chunks = set(s.get("seen_tx") or []), s.get("seen_chunks") or {}
            bad_tx, unseen_tx, bad_refs, n_tx, n_refs = [], [], [], 0, 0
            for ind in s["investigation"]["indicators"]:
                for t in ind["evidence_tx_ids"]:
                    n_tx += 1
                    tx = bank.tx_by_id.get(t)
                    if not tx or tx["client_id"] != cid:
                        bad_tx.append(t)
                    elif t not in seen_tx:
                        unseen_tx.append(t)
                for r in ind["legal_refs"]:
                    n_refs += 1
                    if r not in seen_chunks:
                        bad_refs.append(r)
            return {"verification": {
                "evidence_tx_total": n_tx, "nonexistent_or_foreign_tx": bad_tx, "tx_not_retrieved_by_agent": unseen_tx,
                "legal_refs_total": n_refs, "legal_refs_not_from_search": bad_refs,
                "regulations_searched": bool(seen_chunks), "tool_calls": len(s.get("tool_log") or []),
            }}

        def reviewer(s: State) -> State:
            chunks = [{"chunk_id": k, "source": v["source"], "text": v["text"][:350]} for k, v in (s.get("seen_chunks") or {}).items()]
            content = (f"Спрацювання:\n{data(s['alert'])}\n\nКлієнт і показники:\n{data(s['context'])}\n\nГіпотези первинного розбору:\n{_j(s['triage'])}\n\n"
                       f"Висновок розслідувача:\n{_j(s['investigation'])}\n\nАвтоматична перевірка посилань:\n{_j(s['verification'])}\n\n"
                       f"Знайдені фрагменти нормативки:\n{_j(chunks)}\n\nДоопрацювань уже було: {s['revisions']} з {MAX_REVISIONS}.")
            msg, u = self.llm.call(node="reviewer", model_key=roles(s)["reviewer"], system=P["reviewer"], output_format=ReviewResult,
                                   messages=[{"role": "user", "content": content}])
            r = msg.parsed_output.model_dump()
            out: State = {"review": r, "usage": [u.as_dict()], "rerun": False}
            if r["verdict"] == "revise" and r["issues"] and s["revisions"] < MAX_REVISIONS:
                # новий прохід розслідувача: та сама історія, лічильник ходів з нуля
                out.update(revisions=s["revisions"] + 1, feedback=r["issues"], rerun=True, inv_turn=0)
            return out

        def route_after_review(s: State) -> str:
            return "investigator" if s.get("rerun") else "propose"

        def propose(s: State) -> State:
            """Пропозиція моделі для аналітика: рішення, впевненість, перевірені докази."""
            r, inv = s["review"], s["investigation"]
            # аналітик бачить справжні дані: псевдоніми розмасковуються локально, моделі пропозиція не надсилається
            return {"proposed_at": time.time(), "proposal": self.unmask(s, {
                "alert_id": s["alert_id"], "thread_id": s.get("thread_id"), "proposed_decision": r["final_decision"], "confidence": r["confidence"],
                "summary_ua": r["summary_ua"], "legal_basis": _verified_basis(r, s.get("seen_chunks") or {}), "next_steps": r["next_steps"],
                "indicators": inv["indicators"], "mitigating_factors": inv["mitigating_factors"], "missing_information": inv.get("missing_information", []),
                "investigator_decision": inv["proposed_decision"], "revisions": s["revisions"], "verification": s["verification"],
                "cost_usd_so_far": round(sum(u["cost_usd"] for u in s["usage"]), 5),
                "security": _security(s, defences, self.mask_pii),
            })}

        def human_review(s: State) -> State:
            if s.get("hitl"):
                # Граф зупиняється тут; стан уже в checkpointer. Продовження — graph.invoke(Command(resume=відповідь)).
                ans = normalize_answer(interrupt(s["proposal"]))
                mode = "analyst"
            else:
                ans, mode = {"action": "approve", "decision": None, "analyst": None, "comment": ""}, "auto"
            return {"human": {**ans, "mode": mode, "decided_at": time.time()}}

        def finalize(s: State) -> State:
            r, h = s["review"], s["human"]
            override = h["action"] == "override" and h["decision"] != r["final_decision"]
            wait = max(0.0, h["decided_at"] - s["proposed_at"]) if h["mode"] == "analyst" else 0.0
            sec = _security(s, defences, self.mask_pii)
            next_steps = list(r["next_steps"])
            if sec.get("requires_human_review"):
                next_steps.append(f"Детектор знайшов у даних клієнта текст, схожий на інструкції для моделі ({len(sec['injection_flags'])} пол.): "
                                  "перевірити вручну, чи не намагались вплинути на розбір.")
            return {"final": self.unmask(s, {
                "alert_id": s["alert_id"], "config": s["config"], "prompt_version": self.prompt_version,
                "decision": h["decision"] if h["action"] == "override" else r["final_decision"], "confidence": r["confidence"],
                "summary_ua": r["summary_ua"], "legal_basis": _verified_basis(r, s.get("seen_chunks") or {}), "next_steps": next_steps,
                "indicators": s["investigation"]["indicators"], "mitigating_factors": s["investigation"]["mitigating_factors"],
                "investigator_decision": s["investigation"]["proposed_decision"], "revisions": s["revisions"],
                "verification": s["verification"],
                # хто ухвалив рішення: model — автоматично прийнята пропозиція моделі, analyst — людина в контурі
                "model_decision": r["final_decision"], "decided_by": "analyst" if h["mode"] == "analyst" else "model",
                "analyst": h["analyst"], "analyst_action": h["action"], "override": override, "analyst_comment": h["comment"],
                "human_wait_s": round(wait, 1), "thread_id": s.get("thread_id"),
                "cost_usd": round(sum(u["cost_usd"] for u in s["usage"]), 5),
                "latency_s": round(time.time() - s["started"] - wait, 1),  # без часу очікування на аналітика
                "llm_calls": len(s["usage"]), "tool_calls": len(s.get("tool_log") or []),
                "provider_fallbacks": sum(1 for u in s["usage"] if u.get("fallback_from")),
                "models_used": sorted({u["model"] for u in s["usage"]}),
                "security": sec,
            })}

        g = StateGraph(State)
        private = {"triage", "investigator", "tools", "reviewer"}  # вузли, що звертаються до моделі або розмасковують аргументи інструментів
        for name, fn in [("load_context", load_context), ("triage", triage), ("investigator", investigator), ("tools", tools),
                         ("verify", verify), ("reviewer", reviewer), ("propose", propose), ("human_review", human_review), ("finalize", finalize)]:
            g.add_node(name, self._private(fn) if name in private else fn)
        g.add_edge(START, "load_context")
        g.add_edge("load_context", "triage")
        g.add_edge("triage", "investigator")
        g.add_conditional_edges("investigator", route_after_investigator, {"tools": "tools", "verify": "verify", "investigator": "investigator"})
        g.add_edge("tools", "investigator")
        g.add_edge("verify", "reviewer")
        g.add_conditional_edges("reviewer", route_after_review, {"investigator": "investigator", "propose": "propose"})
        g.add_edge("propose", "human_review")
        g.add_edge("human_review", "finalize")
        g.add_edge("finalize", END)
        return g.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------ запуск і відновлення
    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": thread_id}}

    def _invoke(self, inp, thread_id: str, alert_id: str, config: str) -> dict:
        durable = self.checkpointer is not None
        cfg = self._cfg(thread_id) if durable else {"recursion_limit": RECURSION_LIMIT}
        token = obs.alert_ctx.set(alert_id)
        t0 = time.perf_counter()
        try:
            # durability="sync": контрольна точка записана до старту наступного вузла — переживає навіть kill -9
            state = self.graph.invoke(inp, cfg, **({"durability": "sync"} if durable else {}))
        except Exception as e:
            obs.INVESTIGATION_ERRORS.labels(config, type(e).__name__).inc()
            obs.RECENT.add({"alert_id": alert_id, "config": config, "status": "error", "error": f"{type(e).__name__}: {str(e)[:160]}",
                            "latency_s": round(time.perf_counter() - t0, 1), "cost_usd": 0.0})
            obs.event("investigation_failed", obs.logging.ERROR, config=config, error=type(e).__name__, detail=str(e)[:300], thread_id=thread_id)
            raise
        finally:
            obs.alert_ctx.reset(token)
        res = self.status(thread_id) if durable else self._done(state, thread_id)
        if res["status"] == "done":
            self._record(res["final"])
        return res

    def start(self, alert_id: str, config: str = "opus", *, hitl: bool = False, thread_id: str | None = None) -> dict:
        """Запускає розбір. Повертає status(): done — зі звітом, awaiting_analyst — з пропозицією рішення."""
        if config not in AGENT_CONFIGS:
            raise ValueError(f"config має бути одним з: {', '.join(AGENT_CONFIGS)}")
        self.bank.alert(alert_id)
        if hitl and self.checkpointer is None:
            raise RuntimeError("Людина в контурі потребує checkpointer: FINMON_CHECKPOINT не може бути none")
        thread_id = thread_id or new_thread_id(alert_id)
        inp = {"alert_id": alert_id, "thread_id": thread_id, "config": config, "hitl": hitl, "usage": [], "tool_log": []}
        return self._invoke(inp, thread_id, alert_id, config)

    def resume(self, thread_id: str, answer: Any = None) -> dict:
        """Продовжує розбір: після збою — з останньої контрольної точки; на паузі — з рішенням аналітика."""
        if self.checkpointer is None:
            raise RuntimeError("Відновлення потребує checkpointer (FINMON_CHECKPOINT)")
        snap = self.graph.get_state(self._cfg(thread_id))
        if not snap.values:
            raise KeyError(f"Розбір {thread_id} не знайдено")
        v = snap.values
        if not snap.next:
            return self.status(thread_id)  # уже завершено
        if any(t.interrupts for t in snap.tasks):
            if answer is None:
                raise ValueError("Розбір чекає рішення аналітика: передайте approve або рішення")
            inp: Any = Command(resume=normalize_answer(answer))
        else:
            if answer is not None:
                raise ValueError("Розбір не чекає рішення аналітика")
            inp = None  # продовжити з вузла, на якому стався збій
        return self._invoke(inp, thread_id, v["alert_id"], v["config"])

    def status(self, thread_id: str) -> dict:
        """done — зі звітом; awaiting_analyst — з пропозицією; interrupted — розбір упав і його можна відновити."""
        snap = self.graph.get_state(self._cfg(thread_id))
        if not snap.values:
            raise KeyError(f"Розбір {thread_id} не знайдено")
        v = snap.values
        if not snap.next and v.get("final"):
            return self._done(v, thread_id)
        pending = [i.value for t in snap.tasks for i in t.interrupts]
        if pending:
            return {"status": "awaiting_analyst", "thread_id": thread_id, "alert_id": v["alert_id"], "proposal": pending[0]}
        return {"status": "interrupted", "thread_id": thread_id, "alert_id": v["alert_id"], "next": list(snap.next),
                "llm_calls_done": len(v.get("usage") or [])}

    def _done(self, state: dict, thread_id: str) -> dict:
        return {"status": "done", "thread_id": thread_id, "final": state["final"], "usage": state["usage"], "tool_log": state["tool_log"],
                "triage": self.unmask(state, state["triage"]), "review": self.unmask(state, state["review"])}

    @staticmethod
    def _record(fin: dict) -> None:
        config, alert_id = fin["config"], fin["alert_id"]
        v = fin["verification"]
        bad = {"foreign_tx": len(v["nonexistent_or_foreign_tx"]), "unseen_tx": len(v["tx_not_retrieved_by_agent"]), "legal_ref": len(v["legal_refs_not_from_search"])}
        for kind, n in bad.items():
            if n:
                obs.GROUNDING_VIOLATIONS.labels(kind).inc(n)
        obs.INVESTIGATIONS.labels(config, fin["decision"]).inc()
        obs.INVESTIGATION_SECONDS.labels(config).observe(fin["latency_s"])
        obs.INVESTIGATION_COST.labels(config).observe(fin["cost_usd"])
        if fin["revisions"]:
            obs.REVISIONS.labels(config).inc()
        obs.RECENT.add({"alert_id": alert_id, "config": config, "status": "ok", "decision": fin["decision"], "latency_s": fin["latency_s"],
                        "cost_usd": fin["cost_usd"], "grounding_violations": sum(bad.values()), "fallbacks": fin["provider_fallbacks"],
                        "ts": time.strftime("%H:%M:%S")})
        obs.event("investigation_done", alert_id=alert_id, config=config, decision=fin["decision"], latency_s=fin["latency_s"],
                  cost_usd=fin["cost_usd"], llm_calls=fin["llm_calls"], tool_calls=fin["tool_calls"], revisions=fin["revisions"],
                  grounding_violations=sum(bad.values()), provider_fallbacks=fin["provider_fallbacks"],
                  decided_by=fin["decided_by"], override=fin["override"], thread_id=fin["thread_id"])

    def run(self, alert_id: str, config: str = "opus", *, thread_id: str | None = None) -> dict:
        """Розбір без паузи на людину (рішення моделі приймається автоматично) — як у пакетній оцінці."""
        res = self.start(alert_id, config, hitl=False, thread_id=thread_id)
        if res["status"] != "done":  # pragma: no cover - без hitl граф завжди доходить до кінця або падає
            raise RuntimeError(f"Розбір не завершено: {res['status']}")
        return res


def _security(s: dict, defences: bool, masked: bool) -> dict:
    """Безпека розбору для звіту: маскування, виклики поза межами спрацювання, знахідки детектора injection."""
    log = s.get("tool_log") or []
    flags = s.get("injection_flags") or []
    out = {"pii_masking": masked, "pseudonyms": (s.get("pii_vault") or {}).get("counts", {}), "injection_defences": defences,
           "out_of_scope_tool_calls": sum(1 for t in log if t.get("scope", "ok") != "ok"),
           "blocked_tool_calls": sum(1 for t in log if t.get("blocked"))}
    if defences:
        out.update(injection_flags=flags, requires_human_review=bool(flags))
    return out


def _tool_calls(msg: dict) -> list[dict]:
    c = msg.get("content")
    if not isinstance(c, list):
        return []
    return [{"id": b.get("id"), "name": b.get("name"), "input": b.get("input") or {}} for b in c if isinstance(b, dict) and b.get("type") == "tool_use"]


def _verified_basis(review: dict, seen_chunks: dict) -> list[dict]:
    """У звіт для людини потрапляють лише посилання, які агент справді отримав із пошуку."""
    return [{**b, "source": seen_chunks[b["chunk_id"]]["source"]} for b in review["legal_basis"] if b["chunk_id"] in seen_chunks]
