"""Оцінка переранжування: гібрид (dense + BM25 + RRF) проти гібрид + крос-енкодер на top-N кандидатах.

    python -m evals.run_rerank_eval                    # усі конфігурації (див. CONFIGS), ~10 хв на CPU
    python -m evals.run_rerank_eval --models jina,bge_m3   # які моделі переранжування оцінювати (за замовчуванням jina)

Два набори питань: retrieval_qa.json (30, початковий) і retrieval_qa_ext.json (31, доданий у v0.4,
еталон звірено з текстом у data/raw). Метрики окремо по кожному і по об'єднаному (61).
Пише evals/results/retrieval_rerank.json і секцію «Переранжування» в evals/results/retrieval.md.
Пошук — у пам'яті (backend="memory"), Qdrant не відкриваємо.
"""
from __future__ import annotations

import json
import platform
import statistics
import sys
import time

import numpy as np

from finmon.config import EVAL_DIR, RESULTS_DIR
from finmon.rag.chunking import ref_matches
from finmon.rag.index import Retriever
from finmon.rag.rerank import RERANK_MODELS, CrossEncoderReranker

from .retrieval_metrics import bootstrap_ci, first_hit, paired_bootstrap_diff, per_query, percentile, summarize

STRATEGY = "structural_short"
EMBEDS = ["minilm", "e5"]  # minilm — робоча конфігурація агента; e5 — найкраща за Recall@5 у v0.3
TOP_NS = {"jina": [10, 20, 30], "bge_m3": [20]}
SETS = {"base30": "retrieval_qa.json", "ext31": "retrieval_qa_ext.json"}
MARKER = "<!-- rerank -->"


def load_sets() -> dict[str, list[dict]]:
    sets = {name: json.loads((EVAL_DIR / f).read_text(encoding="utf-8")) for name, f in SETS.items()}
    sets["all61"] = sets["base30"] + sets["ext31"]
    return sets


def run_config(r: Retriever, qa: list[dict], rerank: bool, top_n: int) -> tuple[list[int | None], list[float]]:
    r.search(qa[0]["q"], k=10, rerank=rerank, rerank_top_n=top_n)  # прогрів (завантаження моделі, кеші ONNX)
    ranks, ms = [], []
    for item in qa:
        t0 = time.perf_counter()
        res = r.search(item["q"], k=10, mode="hybrid", rerank=rerank, rerank_top_n=top_n)
        ms.append((time.perf_counter() - t0) * 1000)
        ranks.append(first_hit(res, item["expected"], ref_matches))
    return ranks, ms


def main() -> None:
    args = sys.argv[1:]
    models = args[args.index("--models") + 1].split(",") if "--models" in args else ["jina"]  # bge_m3 — лише явно (завантаження з HF зависало)
    sets = load_sets()
    qa_all = sets["all61"]
    n_base = len(sets["base30"])
    configs, per_q = [], {}
    for embed in EMBEDS:
        r = Retriever(STRATEGY, embed, backend="memory")
        variants = [(None, 0)] + [(m, n) for m in models for n in TOP_NS[m]]
        for model, top_n in variants:
            if model:
                r.reranker = CrossEncoderReranker(model)
            label = f"{embed} hybrid" + (f" + {model}@{top_n}" if model else "")
            ranks, ms = run_config(r, qa_all, rerank=bool(model), top_n=top_n)
            per_q[label] = ranks
            configs.append({"label": label, "embed": embed, "rerank_model": RERANK_MODELS.get(model) if model else None,
                            "rerank_key": model, "top_n": top_n or None,
                            "ms_mean": round(statistics.mean(ms), 1), "ms_p50": round(percentile(ms, 0.5), 1), "ms_p95": round(percentile(ms, 0.95), 1)})
            print(label, summarize(ranks), f"{statistics.mean(ms):.0f} ms")

    rows = []
    for cfg in configs:
        ranks = per_q[cfg["label"]]
        base_label = f"{cfg['embed']} hybrid"
        for set_name, sl in (("base30", slice(0, n_base)), ("ext31", slice(n_base, None)), ("all61", slice(None))):
            rk = ranks[sl]
            pq = per_query(rk)
            row = {**cfg, "set": set_name, "n": len(rk), **summarize(rk),
                   "recall@5_ci": bootstrap_ci(pq["recall@5"]), "mrr@10_ci": bootstrap_ci(pq["mrr@10"])}
            if cfg["rerank_key"]:
                bq = per_query(per_q[base_label][sl])
                row["vs_base_recall@5"] = paired_bootstrap_diff(bq["recall@5"], pq["recall@5"])
                row["vs_base_mrr@10"] = paired_bootstrap_diff(bq["mrr@10"], pq["mrr@10"])
            rows.append(row)

    qids = [it["q"] for it in qa_all]
    out = {"meta": {"strategy": STRATEGY, "k": 10, "bootstrap": "10000 вибірок, перцентильний 95% інтервал, seed 0",
                    "cpu": platform.processor() or platform.machine(), "sets": {k: len(v) for k, v in sets.items()}},
           "rows": rows, "per_query_rank": {lbl: dict(zip(qids, rk)) for lbl, rk in per_q.items()}}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "retrieval_rerank.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md_section()


def render_section() -> str:
    path = RESULTS_DIR / "retrieval_rerank.json"
    if not path.exists():
        return ""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    pct = lambda x: f"{x:.0%}"  # noqa: E731
    md = [MARKER, "", "## Переранжування крос-енкодером (v0.4)", "",
          f"Нарізка `{data['meta']['strategy']}`, гібрид dense + BM25 + RRF, далі крос-енкодер переставляє top-N кандидатів. "
          f"Набори: base30 — початкові 30 питань, ext31 — 31 нове питання (еталон звірено з текстом закону/Положення), all61 — разом. "
          f"95% інтервали — бутстреп по питаннях ({data['meta']['bootstrap']}). Затримка — на один запит, CPU {data['meta']['cpu']}, один потік запитів.", ""]
    for set_name in ("base30", "ext31", "all61"):
        md += [f"### {set_name} ({next(r['n'] for r in rows if r['set'] == set_name)} питань)", "",
               "| Конфігурація | R@1 | R@3 | R@5 [95% ДІ] | MRR@10 [95% ДІ] | nDCG@5 | Δ R@5 до гібриду [ДІ] | Δ MRR [ДІ] | мс/запит (p50 / p95) |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["set"] == set_name):
            d5, dm = r.get("vs_base_recall@5"), r.get("vs_base_mrr@10")
            ds5 = f"{d5['diff']:+.1%} [{d5['lo']:+.1%}; {d5['hi']:+.1%}]" if d5 else "—"
            dsm = f"{dm['diff']:+.3f} [{dm['lo']:+.3f}; {dm['hi']:+.3f}]" if dm else "—"
            md.append(f"| {r['label']} | {pct(r['recall@1'])} | {pct(r['recall@3'])} | {pct(r['recall@5'])} [{pct(r['recall@5_ci'][0])}–{pct(r['recall@5_ci'][1])}] "
                      f"| {r['mrr@10']:.3f} [{r['mrr@10_ci'][0]:.2f}–{r['mrr@10_ci'][1]:.2f}] | {r['ndcg@5']:.3f} | {ds5} | {dsm} | {r['ms_p50']:.0f} / {r['ms_p95']:.0f} |")
        md.append("")
    return "\n".join(md) + "\n"


def render_compact() -> str:
    """Коротка таблиця для README: Recall@5 на кожному наборі, MRR і nDCG на об'єднаному, затримка."""
    rows = json.loads((RESULTS_DIR / "retrieval_rerank.json").read_text(encoding="utf-8"))["rows"]
    by = {(r["label"], r["set"]): r for r in rows}
    labels = list(dict.fromkeys(r["label"] for r in rows))
    md = ["| Конфігурація | R@5, 30 початкових | R@5, 31 нове | R@5, усі 61 [95% ДІ] | R@1, усі 61 | MRR@10, усі 61 [95% ДІ] | nDCG@5, усі 61 | мс/запит p50 |",
          "|---|---|---|---|---|---|---|---|"]
    for lbl in labels:
        b, e, a = by[(lbl, "base30")], by[(lbl, "ext31")], by[(lbl, "all61")]
        md.append(f"| {lbl} | {b['recall@5']:.0%} | {e['recall@5']:.0%} | {a['recall@5']:.0%} [{a['recall@5_ci'][0]:.0%}–{a['recall@5_ci'][1]:.0%}] | {a['recall@1']:.0%} "
                  f"| {a['mrr@10']:.2f} [{a['mrr@10_ci'][0]:.2f}–{a['mrr@10_ci'][1]:.2f}] | {a['ndcg@5']:.2f} | {a['ms_p50']:.0f} |")
    return "\n".join(md) + "\n"


def write_md_section() -> None:
    md_path = RESULTS_DIR / "retrieval.md"
    head = md_path.read_text(encoding="utf-8").split(MARKER)[0].rstrip() + "\n\n" if md_path.exists() else ""
    md_path.write_text(head + render_section(), encoding="utf-8")
    if (RESULTS_DIR / "retrieval_rerank.json").exists():
        (RESULTS_DIR / "retrieval_rerank.md").write_text(render_compact(), encoding="utf-8")


if __name__ == "__main__":
    main()
