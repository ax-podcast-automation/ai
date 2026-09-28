"""SQLite. 잡 상태와 메타데이터만 담는다.

대본 JSON은 여기 넣지 않는다. 스키마가 자주 바뀌는데 DB에 넣으면
마이그레이션이 계속 붙고, 파이프라인이 CLI로 못 돌게 된다.
산출물은 runs/{run_id}/ 아래 파일로 간다.
"""

from __future__ import annotations

import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/dungsil.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id             TEXT PRIMARY KEY,
    title          TEXT NOT NULL,
    broadcast_date TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'draft',
    run_id         TEXT,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id          TEXT PRIMARY KEY,
    episode_id  TEXT NOT NULL REFERENCES episodes(id),
    kind        TEXT NOT NULL,
    filename    TEXT,
    uri         TEXT,
    storage_key TEXT,
    ord         INTEGER NOT NULL
);

-- 큐 역할도 겸한다. 워커가 status='queued' 를 집어간다.
CREATE TABLE IF NOT EXISTS jobs (
    id         TEXT PRIMARY KEY,
    episode_id TEXT NOT NULL REFERENCES episodes(id),
    stage      TEXT NOT NULL DEFAULT 'full',
    status     TEXT NOT NULL DEFAULT 'queued',
    progress   TEXT,
    error      TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


@contextmanager
def conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db() -> None:
    with conn() as c:
        c.executescript(SCHEMA)


def create_episode(*, title: str, broadcast_date: str) -> dict:
    eid = _id("ep")
    with conn() as c:
        c.execute(
            "INSERT INTO episodes (id, title, broadcast_date, created_at) VALUES (?,?,?,?)",
            (eid, title, broadcast_date, _now()),
        )
    return {"id": eid, "title": title, "broadcast_date": broadcast_date, "status": "draft"}


def get_episode(episode_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
    return dict(row) if row else None


def list_episodes(limit: int = 20) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def set_status(episode_id: str, status: str, run_id: str | None = None) -> None:
    with conn() as c:
        if run_id:
            c.execute(
                "UPDATE episodes SET status=?, run_id=? WHERE id=?",
                (status, run_id, episode_id),
            )
        else:
            c.execute("UPDATE episodes SET status=? WHERE id=?", (status, episode_id))


def add_source(episode_id: str, *, kind: str, filename: str | None, uri: str | None) -> dict:
    sid = _id("src")
    with conn() as c:
        n = c.execute(
            "SELECT COUNT(*) FROM sources WHERE episode_id=?", (episode_id,)
        ).fetchone()[0]
        c.execute(
            "INSERT INTO sources (id, episode_id, kind, filename, uri, ord) VALUES (?,?,?,?,?,?)",
            (sid, episode_id, kind, filename, uri, n + 1),
        )
    return {"id": sid, "kind": kind, "filename": filename, "uri": uri, "order": n + 1}


def list_sources(episode_id: str) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM sources WHERE episode_id=? ORDER BY ord", (episode_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def reorder_sources(episode_id: str, order: list[str]) -> None:
    with conn() as c:
        for i, sid in enumerate(order, start=1):
            c.execute(
                "UPDATE sources SET ord=? WHERE id=? AND episode_id=?",
                (i, sid, episode_id),
            )
