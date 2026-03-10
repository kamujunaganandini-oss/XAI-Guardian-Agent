"""
Session store — SQLite with user_id scoping + 24-hour expiry.
Each row is scoped to a user_id (browser UUID cookie).
"""
import sqlite3
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path

DB_PATH = Path("/tmp/caden_sessions.db")


def _conn():
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                user_id     TEXT NOT NULL DEFAULT '',
                title       TEXT NOT NULL,
                dataset     TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                expires_at  TEXT NOT NULL,
                messages    TEXT NOT NULL DEFAULT '[]',
                anomalies   TEXT NOT NULL DEFAULT '{}',
                hypotheses  TEXT NOT NULL DEFAULT '[]',
                narrative   TEXT NOT NULL DEFAULT '',
                kpis        TEXT NOT NULL DEFAULT '{}'
            )
        """)
        # Add user_id / expires_at columns if upgrading from old schema
        try:
            con.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")
        except Exception:
            pass
        try:
            con.execute("ALTER TABLE sessions ADD COLUMN expires_at TEXT NOT NULL DEFAULT ''")
        except Exception:
            pass
        con.execute("CREATE INDEX IF NOT EXISTS idx_user ON sessions(user_id)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_exp  ON sessions(expires_at)")
        con.commit()


def create_session(dataset_name: str, user_id: str = "") -> str:
    sid   = str(uuid.uuid4())
    title = f"Analysis — {dataset_name}"
    now   = datetime.utcnow()
    exp   = now + timedelta(hours=24)
    with _conn() as con:
        con.execute(
            "INSERT INTO sessions (id, user_id, title, dataset, created_at, expires_at) VALUES (?,?,?,?,?,?)",
            (sid, user_id, title, dataset_name,
             now.strftime("%Y-%m-%d %H:%M"),
             exp.strftime("%Y-%m-%d %H:%M")),
        )
        con.commit()
    return sid


def save_session(sid, messages, anomalies, hypotheses, narrative, kpis):
    with _conn() as con:
        con.execute(
            """UPDATE sessions
               SET messages=?, anomalies=?, hypotheses=?, narrative=?, kpis=?
               WHERE id=?""",
            (json.dumps(messages), json.dumps(anomalies),
             json.dumps(hypotheses), narrative, json.dumps(kpis), sid),
        )
        con.commit()


def load_session(sid: str, user_id: str = "") -> dict | None:
    with _conn() as con:
        row = con.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    if not row:
        return None
    # Enforce user isolation — only owner can read (empty user_id = legacy / skip check)
    if user_id and row["user_id"] and row["user_id"] != user_id:
        return None
    return {
        "id":         row["id"],
        "user_id":    row["user_id"],
        "title":      row["title"],
        "dataset":    row["dataset"],
        "created_at": row["created_at"],
        "messages":   json.loads(row["messages"]),
        "anomalies":  json.loads(row["anomalies"]),
        "hypotheses": json.loads(row["hypotheses"]),
        "narrative":  row["narrative"],
        "kpis":       json.loads(row["kpis"]),
    }


def list_sessions(user_id: str = "") -> list[dict]:
    """Return sessions for this user only, newest first."""
    with _conn() as con:
        if user_id:
            rows = con.execute(
                "SELECT id, title, dataset, created_at FROM sessions WHERE user_id=? ORDER BY created_at DESC",
                (user_id,)
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT id, title, dataset, created_at FROM sessions ORDER BY created_at DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def delete_session(sid: str, user_id: str = ""):
    """Delete a session. If user_id supplied, only delete if owner."""
    with _conn() as con:
        if user_id:
            con.execute("DELETE FROM sessions WHERE id=? AND user_id=?", (sid, user_id))
        else:
            con.execute("DELETE FROM sessions WHERE id=?", (sid,))
        con.commit()


def purge_expired():
    """Delete all sessions older than 24 hours. Called by cleanup route."""
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    with _conn() as con:
        cur = con.execute("DELETE FROM sessions WHERE expires_at != '' AND expires_at < ?", (now,))
        con.commit()
        return cur.rowcount


init_db()
