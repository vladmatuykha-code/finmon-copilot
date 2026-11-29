"""Переранжування: підключення крос-енкодера до Retriever (на крихітному індексі з фейковими ембедингами) і метрики пошуку."""
from __future__ import annotations

import json

import numpy as np
import pytest

from evals.retrieval_metrics import bootstrap_ci, paired_bootstrap_diff, summarize
from finmon.rag import index as rag_index

DOCS = [
    ("law-s0000", "Порогові операції від 400 тисяч гривень", ["law:art20:ch1"]),
    ("law-s0001", "Підозрілі операції незалежно від суми", ["law:art21:ch1"]),
    ("nbu-s0002", "Готівка частинами нижче порогу", ["nbu:annex20:III:p68"]),
    ("nbu-s0003", "Онлайн-банкінг використовує інша особа", ["nbu:annex20:III:p73"]),
]


class KeywordScorer:
    """Заглушка крос-енкодера: висока оцінка документам зі словом «готівка», запам'ятовує, скільки кандидатів отримала."""

    def __init__(self):
        self.seen: list[int] = []

    def score(self, query, docs):
        self.seen.append(len(docs))
        return [1.0 if "Готівка" in d else 0.0 for d in docs]


@pytest.fixture
def tiny_retriever(tmp_path, monkeypatch):
    chunks = [{"chunk_id": cid, "doc": cid.split("-")[0], "text": t, "header": "", "refs": refs} for cid, t, refs in DOCS]
    (tmp_path / "structural_short.chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    vecs = np.eye(4, dtype=np.float32)  # документ i ↔ вісь i
    np.save(tmp_path / "structural_short.npy", vecs)
    monkeypatch.setattr(rag_index, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(rag_index, "embed", lambda texts, model_key="minilm", kind="passage": np.array([[1.0, 0.5, 0.2, 0.0]], dtype=np.float32))
    scorer = KeywordScorer()
    r = rag_index.Retriever("structural_short", "minilm", backend="memory", rerank=False, rerank_top_n=3, reranker=scorer)
    r._bm25 = lambda query, n: [0, 1, 2, 3][:n]  # детермінований BM25: на 4 документах IDF вироджується
    return r, scorer


def test_rerank_off_keeps_hybrid_order(tiny_retriever):
    r, scorer = tiny_retriever
    hits = r.search("порогові операції", k=2)
    assert [h["chunk_id"] for h in hits] == ["law-s0000", "law-s0001"]
    assert scorer.seen == [] and "rerank_score" not in hits[0]


def test_rerank_reorders_top_n_candidates(tiny_retriever):
    r, scorer = tiny_retriever
    base = [h["chunk_id"] for h in r.search("операції", k=4)]
    assert base == ["law-s0000", "law-s0001", "nbu-s0002", "nbu-s0003"]
    hits = r.search("операції", k=2, rerank=True)
    assert scorer.seen == [3]  # переранжовано рівно top-N=3 кандидатів гібриду
    assert hits[0]["chunk_id"] == "nbu-s0002" and hits[0]["rerank_score"] == 1.0
    assert hits[1]["chunk_id"] == base[0]  # при рівних оцінках зберігається порядок гібриду
    assert len(r.search("операції", k=2, rerank=True, rerank_top_n=4)) == 2 and scorer.seen[-1] == 4


def test_retrieval_metrics():
    m = summarize([1, 3, None, 6])
    assert m["recall@1"] == 0.25 and m["recall@3"] == 0.5 and m["recall@5"] == 0.5
    assert m["mrr@10"] == round((1 + 1 / 3 + 1 / 6) / 4, 3)
    assert m["ndcg@5"] == round((1 + 1 / np.log2(4)) / 4, 3)
    lo, hi = bootstrap_ci(np.array([1.0, 0.0, 1.0, 1.0]))
    assert 0.0 <= lo <= 0.75 <= hi <= 1.0
    d = paired_bootstrap_diff(np.array([1.0, 0.0, 0.0]), np.array([1.0, 1.0, 0.0]))
    assert d["diff"] == 0.333 and d["lo"] >= 0.0
