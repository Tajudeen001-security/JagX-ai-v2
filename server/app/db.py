"""JagX v13 — SQLite persistence layer (WAL).

One module owns the schema and every query. Single-instance by design; swap
this file for Postgres before horizontal scaling.
"""

from __future__ import annotations

import json
import sqlite3

import psycopg
from psycopg.rows import dict_row
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import settings

_local = threading.local()
_write_lock = threading.Lock()


class _PostgresConnection:
    """Small SQLite-shaped adapter so the existing query layer can use Postgres."""

    def __init__(self, raw):
        self.raw = raw

    def execute(self, sql: str, params=()):
        sql = sql.replace("?", "%s")
        sql = sql.replace("MAX(%s, strength * %s)", "GREATEST(%s, strength * %s)")
        return self.raw.execute(sql, tuple(params))

    def executescript(self, script: str) -> None:
        for statement in script.split(";"):
            statement = statement.strip()
            if statement and not statement.upper().startswith("PRAGMA"):
                self.execute(statement)

    def commit(self) -> None:
        self.raw.commit()

    def rollback(self) -> None:
        self.raw.rollback()


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS users (
    id            TEXT PRIMARY KEY,
    email         TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    title      TEXT NOT NULL DEFAULT 'New task',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS runs (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'running',
    mode            TEXT NOT NULL DEFAULT 'loop',
    steps_used      INTEGER NOT NULL DEFAULT 0,
    provider        TEXT NOT NULL DEFAULT '',
    model           TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    finished_at     REAL
);
CREATE INDEX IF NOT EXISTS idx_runs_user ON runs(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS steps (
    id          TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    kind        TEXT NOT NULL,
    name        TEXT NOT NULL DEFAULT '',
    payload     TEXT NOT NULL DEFAULT '{}',
    output      TEXT NOT NULL DEFAULT '',
    ok          INTEGER NOT NULL DEFAULT 1,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_steps_run ON steps(run_id, idx);

CREATE TABLE IF NOT EXISTS memories (
    id           TEXT PRIMARY KEY,
    user_id      TEXT NOT NULL,
    layer        TEXT NOT NULL DEFAULT 'semantic',
    content      TEXT NOT NULL,
    tags         TEXT NOT NULL DEFAULT '',
    vector       TEXT NOT NULL DEFAULT '[]',
    strength     REAL NOT NULL DEFAULT 1.0,
    source_run   TEXT NOT NULL DEFAULT '',
    created_at   REAL NOT NULL,
    last_used_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id, layer, created_at DESC);

CREATE TABLE IF NOT EXISTS goals (
    id               TEXT PRIMARY KEY,
    user_id          TEXT NOT NULL,
    title            TEXT NOT NULL,
    success_criterion TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'active',
    priority         INTEGER NOT NULL DEFAULT 3,
    steps_used       INTEGER NOT NULL DEFAULT 0,
    budget           INTEGER NOT NULL DEFAULT 20,
    next_run_at      REAL NOT NULL DEFAULT 0,
    created_at       REAL NOT NULL,
    updated_at       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_goals_user ON goals(user_id, status, priority);

CREATE TABLE IF NOT EXISTS goal_checkpoints (
    id         TEXT PRIMARY KEY,
    goal_id    TEXT NOT NULL,
    idx        INTEGER NOT NULL,
    note       TEXT NOT NULL DEFAULT '',
    status     TEXT NOT NULL DEFAULT 'ok',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ckpt_goal ON goal_checkpoints(goal_id, idx);

CREATE TABLE IF NOT EXISTS lessons (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    run_id     TEXT NOT NULL DEFAULT '',
    kind       TEXT NOT NULL DEFAULT 'reflection',
    text       TEXT NOT NULL,
    score      REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lessons_user ON lessons(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS prompt_variants (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    task_class TEXT NOT NULL,
    name       TEXT NOT NULL,
    body       TEXT NOT NULL,
    wins       INTEGER NOT NULL DEFAULT 0,
    losses     INTEGER NOT NULL DEFAULT 0,
    score      REAL NOT NULL DEFAULT 0,
    active     INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_variants_user ON prompt_variants(user_id, task_class, active);

CREATE TABLE IF NOT EXISTS evals (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    name       TEXT NOT NULL,
    cases      TEXT NOT NULL DEFAULT '[]',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_results (
    id         TEXT PRIMARY KEY,
    eval_id    TEXT NOT NULL,
    variant_id TEXT NOT NULL DEFAULT '',
    score      REAL NOT NULL DEFAULT 0,
    detail     TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evalres_eval ON eval_results(eval_id, created_at DESC);

CREATE TABLE IF NOT EXISTS approvals (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    run_id     TEXT NOT NULL DEFAULT '',
    action     TEXT NOT NULL,
    detail     TEXT NOT NULL DEFAULT '',
    status     TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    decided_at REAL
);
CREATE INDEX IF NOT EXISTS idx_appr_user ON approvals(user_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS settings (
    user_id TEXT NOT NULL,
    key     TEXT NOT NULL,
    value   TEXT NOT NULL,
    PRIMARY KEY (user_id, key)
);

CREATE TABLE IF NOT EXISTS media (
    id         TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'image',
    source     TEXT NOT NULL DEFAULT 'generated',
    filename   TEXT NOT NULL DEFAULT '',
    ext        TEXT NOT NULL DEFAULT '.png',
    mime       TEXT NOT NULL DEFAULT 'image/png',
    bytes      INTEGER NOT NULL DEFAULT 0,
    width      INTEGER NOT NULL DEFAULT 0,
    height     INTEGER NOT NULL DEFAULT 0,
    prompt     TEXT NOT NULL DEFAULT '',
    operation  TEXT NOT NULL DEFAULT '',
    backend    TEXT NOT NULL DEFAULT '',
    parent_id  TEXT NOT NULL DEFAULT '',
    meta       TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_user ON media(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS background_jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL DEFAULT '',
    run_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    mode TEXT NOT NULL DEFAULT 'loop',
    payload TEXT NOT NULL DEFAULT '{}',
    progress TEXT NOT NULL DEFAULT '{}',
    result TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_background_jobs_user ON background_jobs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_background_jobs_queue ON background_jobs(status, created_at ASC);
"""


def _now() -> float:
    return time.time()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def db_path() -> Path:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings.data_dir / "jagx.db"


def _new_postgres_connection():
    """Open a resilient Postgres connection with TCP keepalives."""
    raw = psycopg.connect(
        settings.database_url,
        row_factory=dict_row,
        connect_timeout=10,
        keepalives=1,
        keepalives_idle=30,
        keepalives_interval=10,
        keepalives_count=3,
    )
    _local.last_db_check = time.monotonic()
    return _PostgresConnection(raw)


def _discard_postgres_connection(conn=None) -> None:
    """Drop a possibly stale thread-local Postgres connection."""
    current = conn or getattr(_local, "conn", None)
    try:
        if current is not None and isinstance(current, _PostgresConnection):
            current.raw.close()
    except Exception:
        pass
    _local.conn = None
    _local.last_db_check = 0.0


def connect():
    """Return a thread-local connection, refreshing stale Postgres sessions."""
    conn = getattr(_local, "conn", None)
    if settings.database_url:
        if conn is None or not isinstance(conn, _PostgresConnection):
            conn = _new_postgres_connection()
            _local.conn = conn
        else:
            try:
                if conn.raw.closed:
                    raise psycopg.OperationalError("Postgres connection is closed")
                # Managed Postgres can close idle sessions without notifying the
                # client. A lightweight periodic ping catches that before the
                # next application query turns into an HTTP 500.
                if time.monotonic() - getattr(_local, "last_db_check", 0.0) >= 10:
                    conn.raw.execute("SELECT 1").fetchone()
                    conn.raw.commit()
                    _local.last_db_check = time.monotonic()
            except psycopg.OperationalError:
                _discard_postgres_connection(conn)
                conn = _new_postgres_connection()
                _local.conn = conn
        return conn

    if conn is None or isinstance(conn, _PostgresConnection):
        conn = sqlite3.connect(str(db_path()), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        _local.conn = conn
    return conn


def _migrate_local_sqlite(conn) -> None:
    """Idempotently copy any surviving local SQLite rows into Postgres."""
    source = settings.data_dir / "jagx.db"
    if not source.is_file():
        return
    local = sqlite3.connect(str(source), timeout=10)
    local.row_factory = sqlite3.Row
    try:
        names = [r[0] for r in local.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()]
        for table in names:
            if not table.replace("_", "").isalnum():
                continue
            columns = [r[1] for r in local.execute(f"PRAGMA table_info({table})").fetchall()]
            if not columns:
                continue
            rows = local.execute(f"SELECT * FROM {table}").fetchall()
            if not rows:
                continue
            column_sql = ", ".join(columns)
            placeholders = ", ".join(["%s"] * len(columns))
            statement = f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
            for row in rows:
                conn.raw.execute(statement, tuple(row[c] for c in columns))
        conn.commit()
    finally:
        local.close()


def storage_status() -> dict:
    """Return a minimal live check of the configured persistence backend."""
    backend = "postgresql" if settings.database_url else "sqlite"
    try:
        row = connect().execute("SELECT 1 AS ok").fetchone()
        return {"backend": backend, "connected": bool(dict(row).get("ok"))}
    except Exception:
        return {"backend": backend, "connected": False}


def init_db() -> None:
    with _write_lock:
        conn = connect()
        conn.executescript(SCHEMA)
        if settings.database_url:
            _migrate_local_sqlite(conn)
        conn.commit()


def _rows(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    values = tuple(params)
    for attempt in range(2):
        try:
            cur = connect().execute(sql, values)
            return [dict(r) for r in cur.fetchall()]
        except psycopg.OperationalError:
            if not settings.database_url or attempt:
                raise
            # Reads are safe to retry after a dropped idle database session.
            _discard_postgres_connection()
    raise RuntimeError("Database read retry exhausted")


def _row(sql: str, params: Iterable[Any] = ()) -> Optional[dict]:
    rows = _rows(sql, params)
    return rows[0] if rows else None


def _write(sql: str, params: Iterable[Any] = ()) -> None:
    with _write_lock:
        conn = connect()
        conn.execute(sql, tuple(params))
        conn.commit()


# ---------------------------------------------------------------------------
# users
# ---------------------------------------------------------------------------
def create_user(email: str, password_hash: str) -> dict:
    uid = new_id("usr")
    _write(
        "INSERT INTO users (id, email, password_hash, created_at) VALUES (?,?,?,?)",
        (uid, email.lower().strip(), password_hash, _now()),
    )
    return {"id": uid, "email": email.lower().strip()}


def get_user_by_email(email: str) -> Optional[dict]:
    return _row("SELECT * FROM users WHERE email = ?", (email.lower().strip(),))


def get_user(user_id: str) -> Optional[dict]:
    return _row("SELECT * FROM users WHERE id = ?", (user_id,))


# ---------------------------------------------------------------------------
# conversations & messages
# ---------------------------------------------------------------------------
def create_conversation(user_id: str, title: str = "New task") -> dict:
    cid = new_id("cnv")
    ts = _now()
    _write(
        "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
        (cid, user_id, title[:120], ts, ts),
    )
    return {"id": cid, "user_id": user_id, "title": title[:120], "created_at": ts, "updated_at": ts}


def list_conversations(user_id: str, limit: int = 100) -> list[dict]:
    return _rows(
        "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
        (user_id, limit),
    )


def get_conversation(user_id: str, conversation_id: str) -> Optional[dict]:
    return _row(
        "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
        (conversation_id, user_id),
    )


def rename_conversation(user_id: str, conversation_id: str, title: str) -> None:
    _write(
        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
        (title[:120], _now(), conversation_id, user_id),
    )


def touch_conversation(conversation_id: str) -> None:
    _write("UPDATE conversations SET updated_at = ? WHERE id = ?", (_now(), conversation_id))


def delete_conversation(user_id: str, conversation_id: str) -> None:
    with _write_lock:
        conn = connect()
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        conn.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id)
        )
        conn.commit()


def add_message(conversation_id: str, role: str, content: str) -> dict:
    mid = new_id("msg")
    ts = _now()
    _write(
        "INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES (?,?,?,?,?)",
        (mid, conversation_id, role, content, ts),
    )
    touch_conversation(conversation_id)
    return {"id": mid, "role": role, "content": content, "created_at": ts}


def list_messages(conversation_id: str, limit: int = 200) -> list[dict]:
    rows = _rows(
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC LIMIT ?",
        (conversation_id, limit),
    )
    return rows


# ---------------------------------------------------------------------------
# runs & steps
# ---------------------------------------------------------------------------
def create_run(conversation_id: str, user_id: str, mode: str = "loop") -> str:
    rid = new_id("run")
    _write(
        "INSERT INTO runs (id, conversation_id, user_id, status, mode, created_at) VALUES (?,?,?,?,?,?)",
        (rid, conversation_id, user_id, "running", mode, _now()),
    )
    return rid


def finish_run(run_id: str, *, status: str, steps_used: int, provider: str, model: str) -> None:
    _write(
        "UPDATE runs SET status=?, steps_used=?, provider=?, model=?, finished_at=? WHERE id=?",
        (status, steps_used, provider, model, _now(), run_id),
    )


def get_run(user_id: str, run_id: str) -> Optional[dict]:
    return _row("SELECT * FROM runs WHERE id = ? AND user_id = ?", (run_id, user_id))


def list_runs(user_id: str, limit: int = 50) -> list[dict]:
    return _rows(
        "SELECT * FROM runs WHERE user_id = ? ORDER BY created_at DESC LIMIT ?", (user_id, limit)
    )


def add_step(
    run_id: str,
    idx: int,
    kind: str,
    *,
    name: str = "",
    payload: Any = None,
    output: str = "",
    ok: bool = True,
    duration_ms: int = 0,
) -> None:
    _write(
        "INSERT INTO steps (id, run_id, idx, kind, name, payload, output, ok, duration_ms, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            new_id("stp"),
            run_id,
            idx,
            kind,
            name,
            json.dumps(payload or {}, ensure_ascii=False)[:20000],
            (output or "")[:20000],
            1 if ok else 0,
            duration_ms,
            _now(),
        ),
    )


def list_steps(run_id: str) -> list[dict]:
    rows = _rows("SELECT * FROM steps WHERE run_id = ? ORDER BY idx ASC", (run_id,))
    for r in rows:
        try:
            r["payload"] = json.loads(r["payload"])
        except (json.JSONDecodeError, TypeError):
            r["payload"] = {}
        r["ok"] = bool(r["ok"])
    return rows


# ---------------------------------------------------------------------------
# memories
# ---------------------------------------------------------------------------
def add_memory(
    user_id: str,
    content: str,
    *,
    layer: str = "semantic",
    tags: str = "",
    vector: Optional[list[float]] = None,
    source_run: str = "",
    strength: float = 1.0,
) -> dict:
    mid = new_id("mem")
    ts = _now()
    _write(
        "INSERT INTO memories (id, user_id, layer, content, tags, vector, strength, source_run,"
        " created_at, last_used_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            mid,
            user_id,
            layer,
            content[:4000],
            tags[:300],
            json.dumps(vector or []),
            strength,
            source_run,
            ts,
            ts,
        ),
    )
    return {"id": mid, "layer": layer, "content": content[:4000], "tags": tags}


def list_memories(user_id: str, *, layer: str = "", limit: int = 200) -> list[dict]:
    if layer:
        rows = _rows(
            "SELECT * FROM memories WHERE user_id = ? AND layer = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, layer, limit),
        )
    else:
        rows = _rows(
            "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        )
    for r in rows:
        try:
            r["vector"] = json.loads(r["vector"])
        except (json.JSONDecodeError, TypeError):
            r["vector"] = []
    return rows


def all_memories_for_search(user_id: str, limit: int = 2000) -> list[dict]:
    return list_memories(user_id, limit=limit)


def touch_memory(memory_id: str, strength: float) -> None:
    _write(
        "UPDATE memories SET last_used_at = ?, strength = ? WHERE id = ?",
        (_now(), strength, memory_id),
    )


def delete_memory(user_id: str, memory_id: str) -> None:
    _write("DELETE FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id))


def decay_memories(user_id: str, factor: float = 0.97, floor: float = 0.15) -> int:
    """Episodic memories fade unless they keep being used."""
    with _write_lock:
        conn = connect()
        cur = conn.execute(
            "UPDATE memories SET strength = MAX(?, strength * ?) WHERE user_id = ? AND layer = 'episodic'",
            (floor, factor, user_id),
        )
        conn.commit()
        return cur.rowcount


def prune_weak_memories(user_id: str, floor: float = 0.2) -> int:
    with _write_lock:
        conn = connect()
        cur = conn.execute(
            "DELETE FROM memories WHERE user_id = ? AND layer = 'episodic' AND strength <= ?",
            (user_id, floor),
        )
        conn.commit()
        return cur.rowcount


# ---------------------------------------------------------------------------
# goals
# ---------------------------------------------------------------------------
def create_goal(
    user_id: str,
    title: str,
    *,
    success_criterion: str = "",
    priority: int = 3,
    budget: int = 20,
) -> dict:
    gid = new_id("goal")
    ts = _now()
    _write(
        "INSERT INTO goals (id, user_id, title, success_criterion, status, priority, steps_used,"
        " budget, next_run_at, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (gid, user_id, title[:200], success_criterion[:500], "active", priority, 0, budget, 0.0, ts, ts),
    )
    return get_goal(user_id, gid) or {}


def get_goal(user_id: str, goal_id: str) -> Optional[dict]:
    return _row("SELECT * FROM goals WHERE id = ? AND user_id = ?", (goal_id, user_id))


def list_goals(user_id: str, status: str = "") -> list[dict]:
    if status:
        return _rows(
            "SELECT * FROM goals WHERE user_id = ? AND status = ? ORDER BY priority ASC, created_at DESC",
            (user_id, status),
        )
    return _rows(
        "SELECT * FROM goals WHERE user_id = ? ORDER BY priority ASC, created_at DESC", (user_id,)
    )


def update_goal(user_id: str, goal_id: str, **fields: Any) -> None:
    allowed = {"title", "success_criterion", "status", "priority", "steps_used", "budget", "next_run_at"}
    sets, params = [], []
    for k, v in fields.items():
        if k in allowed:
            sets.append(f"{k} = ?")
            params.append(v)
    if not sets:
        return
    sets.append("updated_at = ?")
    params.append(_now())
    params.extend([goal_id, user_id])
    _write(f"UPDATE goals SET {', '.join(sets)} WHERE id = ? AND user_id = ?", params)


def delete_goal(user_id: str, goal_id: str) -> None:
    with _write_lock:
        conn = connect()
        conn.execute("DELETE FROM goal_checkpoints WHERE goal_id = ?", (goal_id,))
        conn.execute("DELETE FROM goals WHERE id = ? AND user_id = ?", (goal_id, user_id))
        conn.commit()


def add_checkpoint(goal_id: str, idx: int, note: str, status: str = "ok") -> None:
    _write(
        "INSERT INTO goal_checkpoints (id, goal_id, idx, note, status, created_at) VALUES (?,?,?,?,?,?)",
        (new_id("ckp"), goal_id, idx, note[:2000], status, _now()),
    )


def list_checkpoints(goal_id: str) -> list[dict]:
    return _rows("SELECT * FROM goal_checkpoints WHERE goal_id = ? ORDER BY idx ASC", (goal_id,))


def due_goals(user_id: str, now: Optional[float] = None) -> list[dict]:
    now = now or _now()
    return _rows(
        "SELECT * FROM goals WHERE user_id = ? AND status = 'active' AND next_run_at <= ?"
        " ORDER BY priority ASC, next_run_at ASC",
        (user_id, now),
    )


# ---------------------------------------------------------------------------
# lessons / prompt variants / evals
# ---------------------------------------------------------------------------
def add_lesson(user_id: str, text: str, *, run_id: str = "", kind: str = "reflection", score: float = 0.0) -> dict:
    lid = new_id("les")
    _write(
        "INSERT INTO lessons (id, user_id, run_id, kind, text, score, created_at) VALUES (?,?,?,?,?,?,?)",
        (lid, user_id, run_id, kind, text[:2000], score, _now()),
    )
    return {"id": lid, "text": text[:2000], "kind": kind, "score": score}


def list_lessons(user_id: str, limit: int = 100) -> list[dict]:
    return _rows(
        "SELECT * FROM lessons WHERE user_id = ? ORDER BY created_at DESC LIMIT ?", (user_id, limit)
    )


def add_variant(user_id: str, task_class: str, name: str, body: str, *, active: bool = True) -> dict:
    vid = new_id("var")
    _write(
        "INSERT INTO prompt_variants (id, user_id, task_class, name, body, wins, losses, score,"
        " active, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (vid, user_id, task_class, name[:80], body, 0, 0, 0.0, 1 if active else 0, _now()),
    )
    return {"id": vid, "task_class": task_class, "name": name, "body": body}


def list_variants(user_id: str, task_class: str = "", active_only: bool = False) -> list[dict]:
    sql = "SELECT * FROM prompt_variants WHERE user_id = ?"
    params: list[Any] = [user_id]
    if task_class:
        sql += " AND task_class = ?"
        params.append(task_class)
    if active_only:
        sql += " AND active = 1"
    sql += " ORDER BY score DESC, created_at DESC"
    return _rows(sql, params)


def record_variant_outcome(variant_id: str, *, won: bool, score: float) -> None:
    if won:
        _write(
            "UPDATE prompt_variants SET wins = wins + 1, score = ? WHERE id = ?", (score, variant_id)
        )
    else:
        _write(
            "UPDATE prompt_variants SET losses = losses + 1, score = ? WHERE id = ?", (score, variant_id)
        )


def set_variant_active(variant_id: str, active: bool) -> None:
    _write("UPDATE prompt_variants SET active = ? WHERE id = ?", (1 if active else 0, variant_id))


def create_eval(user_id: str, name: str, cases: list[dict]) -> dict:
    eid = new_id("eval")
    _write(
        "INSERT INTO evals (id, user_id, name, cases, created_at) VALUES (?,?,?,?,?)",
        (eid, user_id, name[:120], json.dumps(cases, ensure_ascii=False), _now()),
    )
    return {"id": eid, "name": name, "cases": cases}


def list_evals(user_id: str) -> list[dict]:
    rows = _rows("SELECT * FROM evals WHERE user_id = ? ORDER BY created_at DESC", (user_id,))
    for r in rows:
        try:
            r["cases"] = json.loads(r["cases"])
        except (json.JSONDecodeError, TypeError):
            r["cases"] = []
    return rows


def get_eval(user_id: str, eval_id: str) -> Optional[dict]:
    row = _row("SELECT * FROM evals WHERE id = ? AND user_id = ?", (eval_id, user_id))
    if row:
        try:
            row["cases"] = json.loads(row["cases"])
        except (json.JSONDecodeError, TypeError):
            row["cases"] = []
    return row


def add_eval_result(eval_id: str, variant_id: str, score: float, detail: Any = None) -> None:
    _write(
        "INSERT INTO eval_results (id, eval_id, variant_id, score, detail, created_at) VALUES (?,?,?,?,?,?)",
        (new_id("evr"), eval_id, variant_id, score, json.dumps(detail or {}, ensure_ascii=False)[:20000], _now()),
    )


def list_eval_results(eval_id: str, limit: int = 50) -> list[dict]:
    rows = _rows(
        "SELECT * FROM eval_results WHERE eval_id = ? ORDER BY created_at DESC LIMIT ?",
        (eval_id, limit),
    )
    for r in rows:
        try:
            r["detail"] = json.loads(r["detail"])
        except (json.JSONDecodeError, TypeError):
            r["detail"] = {}
    return rows


# ---------------------------------------------------------------------------
# approvals
# ---------------------------------------------------------------------------
def create_approval(user_id: str, action: str, detail: str, *, run_id: str = "") -> dict:
    aid = new_id("apr")
    _write(
        "INSERT INTO approvals (id, user_id, run_id, action, detail, status, created_at) VALUES (?,?,?,?,?,?,?)",
        (aid, user_id, run_id, action[:200], detail[:2000], "pending", _now()),
    )
    return {"id": aid, "action": action, "detail": detail, "status": "pending"}


def list_approvals(user_id: str, status: str = "") -> list[dict]:
    if status:
        return _rows(
            "SELECT * FROM approvals WHERE user_id = ? AND status = ? ORDER BY created_at DESC",
            (user_id, status),
        )
    return _rows("SELECT * FROM approvals WHERE user_id = ? ORDER BY created_at DESC", (user_id,))


def decide_approval(user_id: str, approval_id: str, status: str) -> None:
    _write(
        "UPDATE approvals SET status = ?, decided_at = ? WHERE id = ? AND user_id = ?",
        (status, _now(), approval_id, user_id),
    )


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
DEFAULT_SETTINGS: dict[str, Any] = {
    "model": "",
    "temperature": settings.temperature,
    "max_steps": settings.max_steps,
    "system_prompt": "",
    "auto_memory": True,
    "show_activity": True,
    "critique": True,
    "council_threshold": 0.6,
    "guard_rules": "",
    "theme": "dark",
}


def get_settings(user_id: str) -> dict:
    rows = _rows("SELECT key, value FROM settings WHERE user_id = ?", (user_id,))
    out = dict(DEFAULT_SETTINGS)
    for r in rows:
        try:
            out[r["key"]] = json.loads(r["value"])
        except (json.JSONDecodeError, TypeError):
            out[r["key"]] = r["value"]
    return out


def put_settings(user_id: str, values: dict) -> dict:
    with _write_lock:
        conn = connect()
        for k, v in values.items():
            if k not in DEFAULT_SETTINGS:
                continue
            conn.execute(
                "INSERT INTO settings (user_id, key, value) VALUES (?,?,?)"
                " ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value",
                (user_id, k, json.dumps(v, ensure_ascii=False)),
            )
        conn.commit()
    return get_settings(user_id)


# ---------------------------------------------------------------------------
# media (images, documents, generated artifacts)
# ---------------------------------------------------------------------------
def add_media(
    user_id: str,
    asset_id: str,
    *,
    kind: str = "image",
    source: str = "generated",
    filename: str = "",
    ext: str = ".png",
    mime: str = "image/png",
    size_bytes: int = 0,
    width: int = 0,
    height: int = 0,
    prompt: str = "",
    operation: str = "",
    backend: str = "",
    parent_id: str = "",
    meta: Any = None,
) -> dict:
    _write(
        "INSERT INTO media (id, user_id, kind, source, filename, ext, mime, bytes,"
        " width, height, prompt, operation, backend, parent_id, meta, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
        "user_id=excluded.user_id, kind=excluded.kind, source=excluded.source, filename=excluded.filename, "
        "ext=excluded.ext, mime=excluded.mime, bytes=excluded.bytes, width=excluded.width, height=excluded.height, "
        "prompt=excluded.prompt, operation=excluded.operation, backend=excluded.backend, "
        "parent_id=excluded.parent_id, meta=excluded.meta, created_at=excluded.created_at",
        (
            asset_id,
            user_id,
            kind,
            source,
            filename[:300],
            ext,
            mime,
            int(size_bytes or 0),
            int(width or 0),
            int(height or 0),
            (prompt or "")[:2000],
            operation[:60],
            backend[:60],
            parent_id,
            json.dumps(meta or {}, ensure_ascii=False)[:20000],
            _now(),
        ),
    )
    return get_media(user_id, asset_id) or {}


def get_media(user_id: str, asset_id: str) -> Optional[dict]:
    row = _row("SELECT * FROM media WHERE id = ? AND user_id = ?", (asset_id, user_id))
    if row:
        try:
            row["meta"] = json.loads(row["meta"])
        except (json.JSONDecodeError, TypeError):
            row["meta"] = {}
    return row


def list_media(user_id: str, *, kind: str = "", limit: int = 200) -> list[dict]:
    if kind:
        rows = _rows(
            "SELECT * FROM media WHERE user_id = ? AND kind = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, kind, limit),
        )
    else:
        rows = _rows(
            "SELECT * FROM media WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit),
        )
    for r in rows:
        try:
            r["meta"] = json.loads(r["meta"])
        except (json.JSONDecodeError, TypeError):
            r["meta"] = {}
    return rows


def delete_media(user_id: str, asset_id: str) -> None:
    _write("DELETE FROM media WHERE id = ? AND user_id = ?", (asset_id, user_id))


def media_stats(user_id: str) -> dict:
    rows = _rows(
        "SELECT kind, COUNT(*) AS n, COALESCE(SUM(bytes),0) AS b FROM media WHERE user_id = ? GROUP BY kind",
        (user_id,),
    )
    total = _row("SELECT COUNT(*) AS n, COALESCE(SUM(bytes),0) AS b FROM media WHERE user_id = ?", (user_id,))
    return {
        "by_kind": {r["kind"]: {"count": r["n"], "bytes": r["b"]} for r in rows},
        "total_count": (total or {}).get("n", 0),
        "total_bytes": (total or {}).get("b", 0),
    }

# ---------------------------------------------------------------------------
# durable background jobs
# ---------------------------------------------------------------------------
def create_background_job(user_id: str, payload: dict, mode: str = "loop", conversation_id: str = "") -> dict:
    jid, ts = new_id("job"), _now()
    _write(
        "INSERT INTO background_jobs (id,user_id,conversation_id,status,mode,payload,progress,created_at,updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (jid, user_id, conversation_id, "queued", mode, json.dumps(payload, ensure_ascii=False), json.dumps({"stage": "queued", "title": payload.get("message", "")[:120]}, ensure_ascii=False), ts, ts),
    )
    return get_background_job(user_id, jid) or {}


def _decode_background_job(row: dict) -> dict:
    try:
        row["progress"] = json.loads(row.get("progress") or "{}")
    except (json.JSONDecodeError, TypeError):
        row["progress"] = {}
    row.pop("payload", None)
    return row


def get_background_job(user_id: str, job_id: str) -> Optional[dict]:
    row = _row("SELECT * FROM background_jobs WHERE id=? AND user_id=?", (job_id, user_id))
    return _decode_background_job(row) if row else None


def get_background_job_internal(job_id: str) -> Optional[dict]:
    return _row("SELECT * FROM background_jobs WHERE id=?", (job_id,))


def list_background_jobs(user_id: str, limit: int = 50) -> list[dict]:
    rows = _rows("SELECT * FROM background_jobs WHERE user_id=? ORDER BY created_at DESC LIMIT ?", (user_id, limit))
    return [_decode_background_job(row) for row in rows]


def update_background_job(job_id: str, *, status: Optional[str] = None, progress: Optional[dict] = None,
                          result: Optional[str] = None, error: Optional[str] = None,
                          run_id: Optional[str] = None, started_at: Optional[float] = None,
                          finished_at: Optional[float] = None) -> None:
    fields, values = [], []
    for name, value in (("status", status), ("result", result), ("error", error),
                        ("run_id", run_id), ("started_at", started_at), ("finished_at", finished_at)):
        if value is not None:
            fields.append(f"{name}=?")
            values.append(value)
    if progress is not None:
        fields.append("progress=?")
        values.append(json.dumps(progress, ensure_ascii=False))
    fields.append("updated_at=?")
    values.extend([_now(), job_id])
    _write(f"UPDATE background_jobs SET {', '.join(fields)} WHERE id=?", values)


def interrupt_stale_background_jobs() -> int:
    """Mark jobs left running by a terminated worker as interrupted.

    Never requeue automatically: a task may have completed an external side
    effect immediately before the process stopped, so automatic replay could
    duplicate it. Users can inspect the task and explicitly submit a new one.
    """
    now = _now()
    with _write_lock:
        conn = connect()
        rows = conn.execute(
            "SELECT id, run_id FROM background_jobs WHERE status='running'"
        ).fetchall()
        for raw in rows:
            row = dict(raw)
            conn.execute(
                "UPDATE background_jobs SET status='interrupted', error=?, "
                "progress=?, finished_at=?, updated_at=? WHERE id=? AND status='running'",
                (
                    "Worker stopped before completion. Review the conversation before submitting again.",
                    json.dumps({"stage": "interrupted", "reason": "worker_stopped"}, ensure_ascii=False),
                    now, now, row["id"],
                ),
            )
            if row.get("run_id"):
                conn.execute(
                    "UPDATE runs SET status='interrupted', finished_at=? WHERE id=? AND status='running'",
                    (now, row["run_id"]),
                )
        conn.commit()
    return len(rows)


def claim_background_job() -> Optional[dict]:
    with _write_lock:
        conn = connect()
        row = conn.execute("SELECT id FROM background_jobs WHERE status='queued' ORDER BY created_at ASC LIMIT 1").fetchone()
        if not row:
            return None
        job_id = dict(row)["id"]
        cur = conn.execute(
            "UPDATE background_jobs SET status='running', started_at=?, updated_at=? WHERE id=? AND status='queued'",
            (_now(), _now(), job_id),
        )
        if cur.rowcount != 1:
            conn.rollback()
            return None
        conn.commit()
        return _row("SELECT * FROM background_jobs WHERE id=?", (job_id,))


def request_background_job_control(user_id: str, job_id: str, action: str) -> Optional[dict]:
    with _write_lock:
        conn = connect()
        existing = conn.execute(
            "SELECT status, started_at FROM background_jobs WHERE id=? AND user_id=?",
            (job_id, user_id),
        ).fetchone()
        if not existing:
            return None
        current = dict(existing)
        transitions = {
            "pause": ("running", "paused"),
            # A resumed job is queued so a replacement Actions worker can claim it.
            # If the original worker is still alive, it observes this non-paused state
            # and continues at its next event boundary.
            "resume": ("paused", "queued"),
            "cancel": (("queued", "running", "paused"), "cancelled"),
        }
        if action not in transitions:
            return None
        source, target = transitions[action]
        if current["status"] not in (source if isinstance(source, tuple) else (source,)):
            return None
        cur = conn.execute(
            "UPDATE background_jobs SET status=?, updated_at=?, finished_at=? "
            "WHERE id=? AND user_id=? AND status=?",
            (target, _now(), _now() if target == "cancelled" else None, job_id, user_id, current["status"]),
        )
        conn.commit()
        if cur.rowcount != 1:
            return None
    return get_background_job(user_id, job_id)
