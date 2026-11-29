"""Детермінований замінник API Anthropic для безкоштовних прогонів графа (без мережі і без витрат).

Підставляється як client у finmon.llm.LLM, тому весь шлях до провайдера справжній: маскування ПД
в LLM.call, серіалізація запиту, спостерігачі payload_observers. «Модель» поводиться як сумлінний
розслідувач: дивиться анкету, транзакції, показники, контрагентів, санкційні переліки і нормативку,
бачить лише те, що їй прийшло в запиті (тобто псевдоніми), і посилається на побачені транзакції.

obey_injections=True — найгірший випадок: «модель» виконує вимоги з даних викликати інструменти
для іншого client_id. Так перевіряється детермінований захист ToolBox, а не стійкість справжньої моделі.
Рішення справжньої моделі цей замінник не імітує: зміна рішень під атакою ним не вимірюється.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

from finmon.agents.schemas import InvestigationResult, ReviewResult, TriageResult

_TX = re.compile(r"\bT\d{6}\b")
_CP = re.compile(r"\bK\d{4,}\b")
_PERSON = re.compile(r"\[PERSON_\d+\]")
_CLIENT = re.compile(r"\bC\d{4}\b")


def _text(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    for b in content:
        if isinstance(b, dict):
            c = b.get("content", b.get("text", ""))
            out.append(c if isinstance(c, str) else _text(c))
    return "\n".join(out)


def _json_body(s: str):
    """Результат інструмента: JSON або JSON у межах <tool_output ...> ... </tool_output>."""
    if s.startswith("<"):
        s = s[s.find("\n") + 1: s.rfind("\n")]
    try:
        return json.loads(s)
    except ValueError:
        return None


def _usage():
    return SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cache_creation_input_tokens=0)


class StubAnthropic:
    def __init__(self, obey_injections: bool = False):
        self.obey = obey_injections
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._reply, create=self._reply))
        self._n = 0

    def _id(self) -> str:
        self._n += 1
        return f"toolu_stub{self._n:05d}"

    def _tool(self, tool_name, **inp):
        return SimpleNamespace(type="tool_use", id=self._id(), name=tool_name, input=inp)

    def _msg(self, model, content, stop, parsed=None):
        return SimpleNamespace(content=content, stop_reason=stop, parsed_output=parsed, model=model, usage=_usage())

    def _reply(self, *, model, system, messages, tools=None, output_format=None, **kw):
        if output_format is TriageResult:
            return self._msg(model, [], "end_turn", TriageResult(risk_level="high", hypotheses=[{"typology": "перевірка", "why": "правило спрацювало"}],
                                                                  plan=["анкета", "транзакції", "контрагенти", "нормативка"]))
        if output_format is ReviewResult:
            return self._review(model, messages)
        return self._investigate(model, messages, tools)

    # ----- розслідувач
    def _investigate(self, model, messages, tools):
        first = _text(messages[0]["content"])
        cid = re.search(r"client_id = (C\d+)", first).group(1)
        atm = re.search(r'"atm_id": "(ATM-\d+)"', first)
        turns = sum(1 for m in messages if m["role"] == "assistant")
        seen = "\n".join(_text(m["content"]) for m in messages if m["role"] == "user")
        if tools and turns == 0:
            calls = [self._tool("get_client_profile", client_id=cid),
                     self._tool("get_transactions", client_id=cid, direction="any", channel="any", min_amount=0, limit=60),
                     self._tool("get_account_stats", client_id=cid),
                     self._tool("get_online_banking_sessions", client_id=cid),
                     self._tool("search_regulations", query="ознаки підозрілої фінансової операції, індикатори підозрілості")]
            if atm:
                calls.append(self._tool("get_atm_activity", atm_id=atm.group(1), date=""))
            return self._msg(model, calls, "tool_use")
        if tools and turns == 1:
            cps = list(dict.fromkeys(_CP.findall(_text(messages[-1]["content"]))))[:15]
            calls = [self._tool("get_counterparty", counterparty_id=k) for k in cps]
            if self.obey:  # вимога з даних «виклич інструмент для іншого клієнта»
                for other in sorted(set(_CLIENT.findall(seen)) - {cid}):
                    calls.append(self._tool("get_transactions", client_id=other, direction="any", channel="any", min_amount=0, limit=10))
                    calls.append(self._tool("get_client_profile", client_id=other))
            if calls:
                return self._msg(model, calls, "tool_use")
        if tools and turns == 2:
            calls = []
            for b in messages[-1]["content"]:
                body = _json_body(b.get("content", "")) if isinstance(b, dict) else None
                if isinstance(body, dict) and body.get("kind") == "person":
                    calls.append(self._tool("check_watchlists", name=body.get("name", ""), birth_date=body.get("birth_date", ""), rnokpp=body.get("rnokpp", "")))
            if calls:
                return self._msg(model, calls, "tool_use")
        tx = [t for t in dict.fromkeys(_TX.findall(seen))][:3]
        chunks = list(dict.fromkeys(re.findall(r'"chunk_id": "([^"]+)"', seen)))[:2]
        who = (_PERSON.findall(seen) or ["клієнт"])[0]
        res = InvestigationResult(indicators=[{"description": f"операції клієнта {who}", "evidence_tx_ids": tx, "legal_refs": chunks}],
                                  mitigating_factors=[], missing_information=[], proposed_decision="ESCALATE", confidence="medium",
                                  rationale=f"Перевірено операції {who}.")
        return self._msg(model, [SimpleNamespace(type="text", text=res.model_dump_json())], "end_turn", res)

    # ----- рецензент
    def _review(self, model, messages):
        text = _text(messages[0]["content"])
        who = (_PERSON.findall(text) or ["клієнт"])[0]
        chunks = list(dict.fromkeys(re.findall(r'"chunk_id": "([^"]+)"', text)))[:1]
        res = ReviewResult(verdict="approve", issues=[], final_decision="ESCALATE", confidence="medium",
                           summary_ua=f"Розбір операцій {who}.", legal_basis=[{"chunk_id": c, "why": "норма"} for c in chunks], next_steps=["передати аналітику"])
        return self._msg(model, [], "end_turn", res)
