"""Сховище контрольних точок (checkpointer) графа LangGraph.

Після кожного вузла стан розслідування записується в сховище під thread_id = «<alert_id>:<run_id>».
Тому розбір, що впав посеред роботи (збій процесу, мережі, провайдера), продовжується з останнього
завершеного вузла, а пауза на рішення аналітика (human-in-the-loop) переживає перезапуск сервісу.

Бекенд задається змінною FINMON_CHECKPOINT:
    sqlite:///data/checkpoints.sqlite   — за замовчуванням, файл SQLite
    sqlite:///:memory:                  — SQLite у пам'яті
    memory                              — InMemorySaver (лише в межах процесу)
    postgresql://user:pass@host/db      — Postgres (pip install -e ".[postgres]")
    none                                — без контрольних точок (як до v0.4; HITL і відновлення недоступні)
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from .config import ROOT

DEFAULT_URL = "sqlite:///data/checkpoints.sqlite"


def checkpoint_url() -> str:
    return os.getenv("FINMON_CHECKPOINT", DEFAULT_URL).strip()


def make_checkpointer(url: str | None = None):
    """Створює checkpointer за URL. Повертає None для 'none'."""
    url = (url if url is not None else checkpoint_url()).strip()
    if url.lower() in ("", "none", "off", "0"):
        return None
    if url.lower() == "memory":
        from langgraph.checkpoint.memory import InMemorySaver
        return InMemorySaver()
    if url.startswith("sqlite://"):
        from langgraph.checkpoint.sqlite import SqliteSaver
        path = url[len("sqlite://"):]
        if path.startswith("/"):
            path = path[1:]  # sqlite:///rel/path.db → rel/path.db; sqlite:////abs/path.db → /abs/path.db
        if path != ":memory:":
            p = Path(path)
            if not p.is_absolute():
                p = ROOT / p
            p.parent.mkdir(parents=True, exist_ok=True)
            path = str(p)
        # check_same_thread=False: оцінка запускає розбори в потоках; SqliteSaver сам серіалізує доступ блокуванням.
        saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
        saver.setup()
        return saver
    if url.startswith(("postgres://", "postgresql://")):
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg import Connection
            from psycopg.rows import dict_row
        except ImportError as e:  # pragma: no cover - залежить від встановлених extras
            raise RuntimeError('Для Postgres потрібно: pip install -e ".[postgres]"') from e
        conn = Connection.connect(url, autocommit=True, prepare_threshold=0, row_factory=dict_row)
        saver = PostgresSaver(conn)
        saver.setup()
        return saver
    raise ValueError(f"Невідомий FINMON_CHECKPOINT: {url!r}")
