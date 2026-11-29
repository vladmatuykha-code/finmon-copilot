"""Переранжування кандидатів гібридного пошуку локальним багатомовним крос-енкодером (fastembed, ONNX, CPU).

Крос-енкодер бачить запит і фрагмент разом і оцінює їхню відповідність — точніше за bi-encoder,
але повільніше, тому застосовується лише до top-N кандидатів гібриду (dense + BM25 + RRF).

    python -m finmon.rag.rerank "Клієнт вносить готівку частинами нижче порогу"   # перевірка вручну
"""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from ..config import INDEX_DIR, RERANK_MODEL

RERANK_MODELS = {  # багатомовні крос-енкодери з ONNX у fastembed
    "jina": "jinaai/jina-reranker-v2-base-multilingual",  # 278M параметрів, контекст 1024 токени — оцінена, див. evals/results/retrieval.md
    "bge_m3": "BAAI/bge-reranker-v2-m3-int8",  # 568M параметрів, INT8 — не оцінена: завантаження з Hugging Face зависало
}


class Scorer(Protocol):
    def score(self, query: str, docs: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Обгортка над fastembed.TextCrossEncoder: повертає оцінку відповідності для кожного документа."""

    def __init__(self, model_name: str = RERANK_MODEL, threads: int | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model_name = RERANK_MODELS.get(model_name, model_name)
        self.model = TextCrossEncoder(self.model_name, cache_dir=str(INDEX_DIR / "models"), threads=threads)

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        return [float(s) for s in self.model.rerank(query, docs, batch_size=16)]


@lru_cache(maxsize=2)
def get_reranker(model_name: str = RERANK_MODEL) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name)


def rerank_ids(scorer: Scorer, query: str, ids: list[int], texts: list[str], k: int) -> list[tuple[int, float]]:
    """Переставляє кандидатів (ids з їхніми texts) за оцінкою крос-енкодера; при рівності зберігає порядок гібриду."""
    scores = scorer.score(query, texts)
    order = sorted(range(len(ids)), key=lambda j: (-scores[j], j))
    return [(int(ids[j]), scores[j]) for j in order[:k]]


if __name__ == "__main__":
    import sys

    from .index import get_retriever
    q = " ".join(sys.argv[1:]) or "Клієнт вносить готівку частинами трохи нижче порогу"
    r = get_retriever("structural_short", "e5")
    for mode in (False, True):
        print("rerank" if mode else "hybrid")
        for h in r.search(q, k=5, rerank=mode):
            print("  ", h["refs"][:3], round(h.get("rerank_score", 0.0), 3), h["source"][:80])
