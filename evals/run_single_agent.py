"""Бейзлайн «один агент»: одна модель у циклі ReAct з тими самими 8 інструментами,
без агента первинного розбору і без рецензента. Потрібен, щоб чесно відповісти на питання
«а чи потрібні взагалі кілька агентів?» на тих самих спрацюваннях.

    python -m evals.run_single_agent sonnet haiku --dataset eval_large --workers 6

Пише evals/results/single_<model>_<dataset>.json у тому ж форматі, що й run_agent_eval.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("FINMON_LOG_LEVEL", "WARNING")

from finmon.agents import prompts
from finmon.agents.schemas import InvestigationResult
from finmon.config import MAX_TOOL_TURNS, MODELS, RESULTS_DIR, SYNTH_DIR
from finmon.llm import LLM
from finmon.rag import index as rag_index
from finmon.store import get_bank
from finmon.tools import TOOLS, ToolBox

from .metrics import decision_metrics

_lock = threading.Lock()
_orig_search = rag_index.Retriever.search


def _locked_search(self, *a, **kw):
    with _lock:
        return _orig_search(self, *a, **kw)


rag_index.Retriever.search = _locked_search


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def investigate(llm: LLM, bank, alert_id: str, model_key: str, prompt_version: str = "v3") -> dict:
    t0 = time.perf_counter()
    alert = bank.alert(alert_id)
    cid = alert["client_id"]
    toolbox = ToolBox(bank, cid)
    system = prompts.get("investigator", prompt_version)
    ctx = {"profile": bank.profile(cid), "account_stats": bank.features(cid)}
    msgs = [{"role": "user", "content": f"Спрацювання:\n{_j(alert)}\n\nКлієнт і показники рахунку:\n{_j(ctx)}\n\nclient_id = {cid}. Розслідуй і дай висновок."}]
    usage, result = [], None
    for turn in range(MAX_TOOL_TURNS + 1):
        last = turn == MAX_TOOL_TURNS
        if last:
            msgs.append({"role": "user", "content": "Ліміт викликів інструментів вичерпано. Дай висновок на основі зібраного."})
        msg, u = llm.call(node="single", model_key=model_key, system=system, messages=msgs,
                          tools=None if last else TOOLS, output_format=InvestigationResult)
        usage.append(u.as_dict())
        msgs.append({"role": "assistant", "content": msg.content})
        calls = [b for b in msg.content if b.type == "tool_use"]
        if msg.stop_reason == "tool_use" and calls:
            res = []
            for c in calls:
                out, err = toolbox.run(c.name, c.input)
                res.append({"type": "tool_result", "tool_use_id": c.id, "content": out, "is_error": err})
            msgs.append({"role": "user", "content": res})
            continue
        result = msg.parsed_output
        if result is not None:
            break
        msgs.append({"role": "user", "content": "Дай висновок строго у форматі відповіді."})
    if result is None:
        raise RuntimeError("Агент не дав висновку")
    inv = result.model_dump()
    n_refs = bad_refs = n_tx = bad_tx = 0
    for ind in inv["indicators"]:
        for t in ind["evidence_tx_ids"]:
            n_tx += 1
            tx = bank.tx_by_id.get(t)
            bad_tx += (not tx or tx["client_id"] != cid or t not in toolbox.seen_tx)
        for r in ind["legal_refs"]:
            n_refs += 1
            bad_refs += r not in toolbox.seen_chunks
    return {"alert_id": alert_id, "decision": inv["proposed_decision"],
            "cost_usd": round(sum(x["cost_usd"] for x in usage), 5), "latency_s": round(time.perf_counter() - t0, 1),
            "llm_calls": len(usage), "tool_calls": len(toolbox.log),
            "legal_refs_total": n_refs, "legal_refs_bad": bad_refs, "evidence_tx_total": n_tx, "evidence_tx_bad": bad_tx}


def run(model_key: str, dataset: str, workers: int, limit: int) -> dict:
    labels = json.loads((SYNTH_DIR / dataset / "labels.json").read_text(encoding="utf-8"))
    ids = sorted(labels)[: limit or None]
    bank, llm = get_bank(dataset), LLM()
    results, failures = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(investigate, llm, bank, a, model_key): a for a in ids}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:
                failures += 1
                print(f"[single_{model_key}] {futs[f]} помилка: {str(e)[:120]}", flush=True)
                continue
            results[r["alert_id"]] = r
            ok = "✓" if r["decision"] == labels[r["alert_id"]]["label"] else "✗"
            print(f"[single_{model_key}] {r['alert_id']} {ok} {r['decision']:12s} (істина {labels[r['alert_id']]['label']:12s}) ${r['cost_usd']:.4f} {r['latency_s']}s", flush=True)
    done = sorted(results)
    fin = [results[a] for a in done]
    m = decision_metrics([labels[a]["label"] for a in done], [results[a]["decision"] for a in done])
    m.update({
        "config": f"single_{model_key}", "dataset": dataset, "prompt_version": "v3", "roles": {"single": MODELS[model_key]}, "failed": failures,
        "cost_total_usd": round(sum(r["cost_usd"] for r in fin), 3),
        "cost_per_alert_usd": round(statistics.mean(r["cost_usd"] for r in fin), 4),
        "latency_p50_s": round(statistics.median(r["latency_s"] for r in fin), 1),
        "tool_calls_avg": round(statistics.mean(r["tool_calls"] for r in fin), 1),
        "legal_refs_grounded_rate": round(1 - sum(r["legal_refs_bad"] for r in fin) / max(1, sum(r["legal_refs_total"] for r in fin)), 3),
        "evidence_grounded_rate": round(1 - sum(r["evidence_tx_bad"] for r in fin) / max(1, sum(r["evidence_tx_total"] for r in fin)), 3),
        "errors": [{"alert_id": a, "typology": labels[a]["typology"], "true": labels[a]["label"], "pred": results[a]["decision"]}
                   for a in done if results[a]["decision"] != labels[a]["label"]],
    })
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"single_{model_key}_{dataset}.json").write_text(json.dumps({"metrics": m, "alerts": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=["haiku"])
    ap.add_argument("--dataset", default="eval_large", choices=["eval", "eval_large", "dev"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for mk in a.models:
        m = run(mk, a.dataset, a.workers, a.limit)
        print(json.dumps({k: m[k] for k in ("config", "accuracy", "macro_f1", "missed_schemes", "false_escalations", "legal_refs_grounded_rate", "cost_per_alert_usd", "latency_p50_s", "failed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
