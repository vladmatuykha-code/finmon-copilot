"""Метрики пошуку за рангом першого правильного фрагмента і бутстреп-інтервали.

Еталон кожного питання — список альтернативних посилань (будь-яке з них — правильна відповідь),
тому релевантність бінарна і «одна правильна відповідь на питання»:
  Recall@k = частка питань, де правильний фрагмент є в top-k;
  MRR@10   = середнє 1/rank (0, якщо немає в top-10);
  nDCG@5   = 1/log2(rank+1), якщо rank ≤ 5, інакше 0 (ідеальний DCG = 1 при одному релевантному).
"""
from __future__ import annotations

import math

import numpy as np


def first_hit(results: list[dict], expected: list[str], ref_matches) -> int | None:
    for rank, r in enumerate(results, 1):
        if any(ref_matches(e, r["refs"]) for e in expected):
            return rank
    return None


def per_query(ranks: list[int | None]) -> dict[str, np.ndarray]:
    r = np.array([x if x is not None else 10**6 for x in ranks], dtype=float)
    return {
        "recall@1": (r <= 1).astype(float),
        "recall@3": (r <= 3).astype(float),
        "recall@5": (r <= 5).astype(float),
        "mrr@10": np.where(r <= 10, 1.0 / r, 0.0),
        "ndcg@5": np.where(r <= 5, 1.0 / np.log2(r + 1), 0.0),
    }


def summarize(ranks: list[int | None]) -> dict[str, float]:
    return {k: round(float(v.mean()), 3) for k, v in per_query(ranks).items()}


def bootstrap_ci(values: np.ndarray, n: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Перцентильний бутстреп-інтервал для середнього (питання вибираються з поверненням)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return round(float(np.quantile(means, alpha / 2)), 3), round(float(np.quantile(means, 1 - alpha / 2)), 3)


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Різниця середніх b − a на тих самих питаннях: оцінка, 95% інтервал і частка бутстреп-вибірок, де b ≤ a."""
    rng = np.random.default_rng(seed)
    d = b - a
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return {"diff": round(float(d.mean()), 3), "lo": round(float(np.quantile(means, alpha / 2)), 3),
            "hi": round(float(np.quantile(means, 1 - alpha / 2)), 3), "p_le_0": round(float((means <= 0).mean()), 3)}


def percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]
