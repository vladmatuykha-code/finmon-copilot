"""95% довірчі інтервали (bootstrap) для точності і macro-F1 збережених прогонів.

    python -m evals.bootstrap_ci agent_routed_v3_eval_large single_sonnet_eval_large ...

Без аргументів бере всі прогони на 200 спрацюваннях. Пише evals/results/bootstrap_ci.json і .md.
На 200 спрацюваннях різниця в 1–2 п. п. між конфігураціями зазвичай у межах шуму —
інтервали потрібні, щоб не робити висновків із випадкових коливань.
"""
from __future__ import annotations

import json
import random
import sys

from finmon.config import RESULTS_DIR, SYNTH_DIR

from .metrics import decision_metrics

N_BOOT = 2000
SEED = 7


def _decisions(payload: dict) -> dict[str, str]:
    out = {}
    for aid, r in payload["alerts"].items():
        out[aid] = r["decision"]
    return out


def ci(y_true: list[str], y_pred: list[str], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    rnd = random.Random(seed)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = [rnd.randrange(n) for _ in range(n)]
        m = decision_metrics([y_true[i] for i in idx], [y_pred[i] for i in idx])
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
    accs.sort()
    f1s.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot) - 1
    point = decision_metrics(y_true, y_pred)
    return {"n": n, "accuracy": point["accuracy"], "accuracy_ci": [accs[lo], accs[hi]],
            "macro_f1": point["macro_f1"], "macro_f1_ci": [f1s[lo], f1s[hi]],
            "missed_schemes": point["missed_schemes"], "false_escalations": point["false_escalations"]}


def paired_diff(y_true, a, b, n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    """95% ДІ для різниці точності (a − b) на тих самих спрацюваннях."""
    rnd = random.Random(seed)
    n = len(y_true)
    d = []
    for _ in range(n_boot):
        idx = [rnd.randrange(n) for _ in range(n)]
        d.append(sum(a[i] == y_true[i] for i in idx) / n - sum(b[i] == y_true[i] for i in idx) / n)
    d.sort()
    return [round(d[int(0.025 * n_boot)], 3), round(d[int(0.975 * n_boot) - 1], 3)]


def main() -> None:
    names = sys.argv[1:] or sorted(p.stem for p in RESULTS_DIR.glob("*eval_large.json"))
    rows, preds = [], {}
    labels_cache: dict[str, dict] = {}
    for name in names:
        p = RESULTS_DIR / f"{name}.json"
        if not p.exists():
            print(f"нема {p.name}, пропускаю")
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        ds = payload["metrics"].get("dataset", "eval")
        labels = labels_cache.setdefault(ds, json.loads((SYNTH_DIR / ds / "labels.json").read_text(encoding="utf-8")))
        dec = _decisions(payload)
        ids = sorted(dec)
        r = ci([labels[a]["label"] for a in ids], [dec[a] for a in ids])
        r.update(name=name, dataset=ds, cost_per_alert_usd=payload["metrics"].get("cost_per_alert_usd"),
                 latency_p50_s=payload["metrics"].get("latency_p50_s"))
        rows.append(r)
        preds[name] = (ds, dec)
    # попарні різниці з першим (еталонним) прогоном на тих самих спрацюваннях
    diffs = []
    if rows:
        ref = rows[0]["name"]
        ds_ref, dec_ref = preds[ref]
        for name, (ds, dec) in preds.items():
            if name == ref or ds != ds_ref:
                continue
            common = sorted(set(dec) & set(dec_ref))
            yt = [labels_cache[ds][a]["label"] for a in common]
            diffs.append({"a": ref, "b": name, "n": len(common), "accuracy_diff_ci": paired_diff(yt, [dec_ref[a] for a in common], [dec[a] for a in common])})
    (RESULTS_DIR / "bootstrap_ci.json").write_text(json.dumps({"n_boot": N_BOOT, "rows": rows, "paired": diffs}, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["| Прогін | N | Точність (95% ДІ) | Macro-F1 (95% ДІ) | Пропущені схеми | $ / спрацювання | Час p50, с |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['name']} | {r['n']} | {r['accuracy']:.1%} [{r['accuracy_ci'][0]:.1%}; {r['accuracy_ci'][1]:.1%}] | "
                  f"{r['macro_f1']:.2f} [{r['macro_f1_ci'][0]:.2f}; {r['macro_f1_ci'][1]:.2f}] | {r['missed_schemes']} | {r['cost_per_alert_usd']} | {r['latency_p50_s']} |")
    if diffs:
        md += ["", f"Різниця точності з `{rows[0]['name']}` на тих самих спрацюваннях (95% ДІ, парний bootstrap):", ""]
        md += [f"- `{d['b']}`: [{d['accuracy_diff_ci'][0]:+.1%}; {d['accuracy_diff_ci'][1]:+.1%}] (n={d['n']})" for d in diffs]
    (RESULTS_DIR / "bootstrap_ci.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
