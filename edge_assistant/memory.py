from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class MemoryItem:
    role: str
    content: str


class ContextMemory:
    def __init__(self, db_path: Path, max_items: int = 8) -> None:
        self.db_path = db_path
        self.max_items = max_items
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  role TEXT NOT NULL,
                  content TEXT NOT NULL,
                  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def add(self, role: str, content: str) -> None:
        text = content.strip()
        if not text:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO messages(role, content) VALUES (?, ?)",
                (role, text),
            )

    def recent(self, limit: int | None = None) -> list[MemoryItem]:
        count = limit or self.max_items
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM messages
                ORDER BY id DESC
                LIMIT ?
                """,
                (count,),
            ).fetchall()
        return [MemoryItem(role=row[0], content=row[1]) for row in reversed(rows)]

    def relevant(self, query: str, limit: int | None = None) -> list[MemoryItem]:
        items = self.recent(80)
        if not items:
            return []

        corpus = [item.content for item in items]
        try:
            vectors = TfidfVectorizer(stop_words="english").fit_transform([query, *corpus])
        except ValueError:
            return self.recent(limit)

        scores = cosine_similarity(vectors[0], vectors[1:]).ravel()
        top_count = limit or self.max_items
        ranked = np.argsort(scores)[::-1][:top_count]
        selected = [items[int(idx)] for idx in ranked if scores[int(idx)] > 0]
        return selected or self.recent(top_count)

    def format_context(self, items: Iterable[MemoryItem]) -> str:
        lines = [f"{item.role}: {item.content}" for item in items]
        return "\n".join(lines)
