"""Детермінована фейкова модель для тестів контрольних точок і людини в контурі.

На відміну від FakeLLM у test_core, вона не тримає стан розслідування в собі: кожну відповідь
виводить з історії повідомлень. Тому її можна створити заново в «новому процесі» після збою,
і відновлений граф отримає ті самі відповіді, що й без збою.

Сценарій (7 викликів моделі і 3 інструменти):
    triage → investigator (search_regulations + get_transactions) → investigator (висновок) → reviewer (revise)
           → investigator (search_regulations, інший запит) → investigator (висновок) → reviewer (approve)
"""
from __future__ import annotations

import json
import os
import re
from types import SimpleNamespace

from finmon.agents.schemas import InvestigationResult, ReviewResult, TriageResult
from finmon.llm import Usage


class SimulatedCrash(RuntimeError):
    pass


class ScriptedLLM:
    def __init__(self, tx_id: str, decision: str = "ESCALATE", crash_at: int | None = None, crash_mode: str = "raise"):
        self.tx_id, self.decision = tx_id, decision
        self.crash_at, self.crash_mode = crash_at, crash_mode  # номер виклику (з 1), на якому «падає процес»
        self.calls: list[str] = []
        self.attempts = 0

    def call(self, *, node, model_key, system, messages, tools=None, output_format=None, max_tokens=0):
        self.attempts += 1
        if self.crash_at is not None and self.attempts == self.crash_at:
            if self.crash_mode == "exit":
                os._exit(137)  # як kill -9: без finally, без збереження стану
            raise SimulatedCrash(f"імітація збою на виклику {self.attempts} ({node})")
        self.calls.append(node)
        u = Usage(node, "fake", 10, 10, 0, 0, 0.001, 0.0, "end_turn")
        if node == "triage":
            return SimpleNamespace(stop_reason="end_turn", content=[], parsed_output=TriageResult(risk_level="high", hypotheses=[], plan=["перевірити готівку"])), u
        if node == "investigator":
            n_assistant = sum(m["role"] == "assistant" for m in messages)
            if n_assistant == 0:  # перший хід: пошук по нормативці і транзакції клієнта (два інструменти за хід)
                cid = re.search(r"client_id = (\S+?)\.", messages[0]["content"]).group(1)
                blocks = [SimpleNamespace(type="tool_use", id="t0a", name="search_regulations", input={"query": "готівка нижче порогу"}),
                          SimpleNamespace(type="tool_use", id="t0b", name="get_transactions",
                                          input={"client_id": cid, "direction": "any", "channel": "any", "min_amount": 0, "limit": 5})]
                return SimpleNamespace(stop_reason="tool_use", content=blocks, parsed_output=None), u
            if n_assistant == 2:  # другий прохід після доопрацювання: інший запит до нормативки
                block = SimpleNamespace(type="tool_use", id="t2", name="search_regulations", input={"query": "санкційний перелік збіг ПІБ"})
                return SimpleNamespace(stop_reason="tool_use", content=[block], parsed_output=None), u
            refs, txs = self._seen(messages)
            # посилається на знайдене в УСІХ проходах: якщо пам'ять першого проходу загубиться при відновленні, verify це покаже
            res = InvestigationResult(indicators=[{"description": "дроблення", "evidence_tx_ids": [txs[0], self.tx_id, "T999999"], "legal_refs": refs + ["fake-chunk"]}],
                                      mitigating_factors=[], missing_information=[], proposed_decision=self.decision, confidence="high", rationale="...")
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="висновок")], parsed_output=res), u
        content = messages[0]["content"]
        verdict = "revise" if "Доопрацювань уже було: 0" in content else "approve"
        chunks = json.loads(re.search(r"Знайдені фрагменти нормативки:\n(.*?)\n\nДоопрацювань", content, re.S).group(1))
        res = ReviewResult(verdict=verdict, issues=["доперевір"] if verdict == "revise" else [], final_decision=self.decision, confidence="high",
                           summary_ua="...", legal_basis=[{"chunk_id": chunks[0]["chunk_id"], "why": "норма"}, {"chunk_id": "fake-chunk", "why": "..."}],
                           next_steps=["повідомити відповідального працівника"])
        return SimpleNamespace(stop_reason="end_turn", content=[], parsed_output=res), u

    @staticmethod
    def _seen(messages) -> tuple[list[str], list[str]]:
        """Перший chunk_id кожного пошуку і id транзакцій з результатів інструментів в історії."""
        refs, txs = [], []
        for m in messages:
            if m["role"] == "user" and isinstance(m["content"], list):
                for b in m["content"]:
                    if b.get("type") == "tool_result":
                        body = b["content"]
                        if body.startswith("<tool_output"):  # із захистом від injection вивід обгорнуто межами недовірених даних
                            body = body[body.find("\n") + 1: body.rfind("\n")]
                        data = json.loads(body)
                        if isinstance(data, list):
                            refs.append(data[0]["chunk_id"])
                        else:
                            txs += [t["tx_id"] for t in data["transactions"]]
        assert refs and txs, "розслідувач не бачив результатів інструментів"
        return refs, txs


def r03_alert(bank) -> tuple[str, str]:
    """Спрацювання R03 (дроблення готівки) і транзакція його клієнта."""
    aid = next(a for a, v in bank.alerts.items() if v["rule_id"] == "R03")
    cid = bank.alert(aid)["client_id"]
    return aid, bank.tx_by_client[cid][0]["tx_id"]
