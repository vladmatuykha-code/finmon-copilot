"""Запуск копілота в терміналі.

    python cli.py A010 --config haiku                 # розбір, рішення моделі приймається автоматично
    python cli.py A010 --config routed --hitl         # пауза перед фінальним рішенням: аналітик приймає або змінює
    python cli.py --status A010:3f2a9c1b              # стан розбору: done | awaiting_analyst | interrupted
    python cli.py --resume A010:3f2a9c1b              # продовжити розбір, що впав, з останньої контрольної точки
    python cli.py --resume A010:3f2a9c1b --approve --analyst "Іваненко О."
    python cli.py --resume A010:3f2a9c1b --decision REQUEST_INFO --analyst "Іваненко О." --comment "клієнт надав договір"

Контрольні точки — у FINMON_CHECKPOINT (за замовчуванням sqlite:///data/checkpoints.sqlite).
"""
import argparse
import json
import sys

from finmon.agents.graph import DECISIONS, Copilot

ap = argparse.ArgumentParser()
ap.add_argument("alert_id", nargs="?")
ap.add_argument("--config", default="opus")
ap.add_argument("--dataset", default="eval")
ap.add_argument("--hitl", action="store_true", help="зупинитись перед фінальним рішенням і чекати аналітика")
ap.add_argument("--resume", metavar="THREAD", help="thread_id розбору, який треба продовжити")
ap.add_argument("--status", metavar="THREAD", help="показати стан розбору")
ap.add_argument("--approve", action="store_true", help="прийняти рішення, запропоноване моделлю")
ap.add_argument("--decision", choices=DECISIONS, help="рішення аналітика замість запропонованого")
ap.add_argument("--analyst", default="analyst")
ap.add_argument("--comment", default="")
a = ap.parse_args()
if not (a.alert_id or a.resume or a.status):
    ap.error("потрібен alert_id, --resume або --status")


def dump(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def show(res: dict, cp: Copilot) -> None:
    if res["status"] == "done":
        dump(res["final"])
        for t in res["tool_log"]:
            print("tool:", t["tool"], json.dumps(t["args"], ensure_ascii=False)[:120])
        return
    if res["status"] == "interrupted":
        print(f"Розбір {res['thread_id']} зупинився перед вузлом {res['next']}. Продовжити: python cli.py --resume {res['thread_id']}")
        return
    p = res["proposal"]
    print(f"\n=== Пропозиція моделі для {p['alert_id']} (thread {res['thread_id']}) ===")
    print(f"Рішення: {p['proposed_decision']} · впевненість {p['confidence']} · розслідувач пропонував {p['investigator_decision']}")
    print(p["summary_ua"])
    for ind in p["indicators"]:
        print(f"• {ind['description']}  [tx: {', '.join(ind['evidence_tx_ids'][:6])}]")
    for b in p["legal_basis"]:
        print(f"§ {b['source']} — {b['why']}")
    v = p["verification"]
    print(f"Перевірка: чужі/неіснуючі tx {len(v['nonexistent_or_foreign_tx'])}, неотримані tx {len(v['tx_not_retrieved_by_agent'])}, "
          f"посилання не з пошуку {len(v['legal_refs_not_from_search'])} · ${p['cost_usd_so_far']}")
    if not sys.stdin.isatty():
        print(f"\nЧекає рішення аналітика: python cli.py --resume {res['thread_id']} --approve | --decision {'|'.join(DECISIONS)}")
        return
    ans = input(f"\napprove / {' / '.join(DECISIONS)} (Enter — вирішити пізніше): ").strip()
    if not ans:
        print(f"Збережено. Продовжити: python cli.py --resume {res['thread_id']} --approve")
        return
    comment = input("Коментар (необов'язково): ").strip()
    answer = {"action": "approve"} if ans.lower() == "approve" else {"action": "override", "decision": ans.upper()}
    show(cp.resume(res["thread_id"], {**answer, "analyst": a.analyst, "comment": comment}), cp)


cp = Copilot(a.dataset)
if a.status:
    st = cp.status(a.status)
    dump(st if st["status"] != "done" else st["final"])
elif a.resume:
    answer = None
    if a.approve or a.decision:
        answer = {"action": "override", "decision": a.decision} if a.decision else {"action": "approve"}
        answer.update(analyst=a.analyst, comment=a.comment)
    elif cp.status(a.resume)["status"] == "awaiting_analyst":
        show(cp.status(a.resume), cp)  # покаже пропозицію і спитає рішення
        sys.exit(0)
    show(cp.resume(a.resume, answer), cp)
else:
    show(cp.start(a.alert_id, a.config, hitl=a.hitl), cp)
