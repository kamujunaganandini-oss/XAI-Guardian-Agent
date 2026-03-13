"""
api_guard.py — API abuse protection for CADEN public demo.

Provides four layered defences:
  1. Per-IP rate limiter      (sliding window, in-memory)
  2. Per-user rate limiter    (sliding window, in-memory)
  3. Global daily cap         (SQLite counter, resets at UTC midnight)
  4. Response cache           (SQLite, keyed on prompt hash, TTL=24h)

All state is stored in SQLite so it survives gunicorn worker restarts.
No external dependencies (no Redis, no celery).

Usage in Flask routes:
    from agents.api_guard import guard

    ok, reason = guard.check(uid=uid, ip=ip)
    if not ok:
        return jsonify({"error": reason, "limit_hit": True}), 429

    cached = guard.get_cache(prompt_key)
    if cached:
        return cached

    result = call_claude(...)
    guard.record_call()
    guard.set_cache(prompt_key, result)
    return result
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

# ── Config (override via environment variables) ─────────────────────────────
import os

RATE_LIMIT_PER_IP_PER_MIN  = int(os.getenv("RATE_LIMIT_IP",    "5"))   # requests / minute per IP
RATE_LIMIT_PER_UID_PER_MIN = int(os.getenv("RATE_LIMIT_UID",   "5"))   # requests / minute per user cookie
DAILY_CAP                  = int(os.getenv("DAILY_API_CAP",    "100"))  # total Claude calls / day
CACHE_TTL_SECONDS          = int(os.getenv("CACHE_TTL",        "86400"))  # 24 h

DB_PATH = Path(os.getenv("GUARD_DB", "/tmp/caden_guard.db"))

DAILY_LIMIT_MESSAGE = (
    "The CADEN demo has reached its daily Claude API limit. "
    "Usage resets at midnight UTC. Please try again tomorrow, "
    "or contact the demo owner to increase the quota."
)
RATE_LIMIT_MESSAGE = (
    "You're sending requests too quickly. "
    "Please wait a moment before asking another question."
)


# ────────────────────────────────────────────────────────────────────────────

class APIGuard:
    """Thread-safe, SQLite-backed guard for Claude API calls."""

    def __init__(self):
        self._lock = threading.Lock()
        # In-memory sliding windows: key → deque of UNIX timestamps
        self._ip_windows:  defaultdict[str, deque] = defaultdict(deque)
        self._uid_windows: defaultdict[str, deque] = defaultdict(deque)
        self._init_db()

    # ── DB init ──────────────────────────────────────────────────────────────

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self):
        with self._conn() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS daily_usage (
                    date        TEXT PRIMARY KEY,   -- YYYY-MM-DD UTC
                    call_count  INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key   TEXT PRIMARY KEY,
                    payload     TEXT NOT NULL,       -- JSON string
                    created_at  REAL NOT NULL        -- UNIX timestamp
                );
                CREATE INDEX IF NOT EXISTS idx_cache_ts
                    ON response_cache(created_at);
            """)
            con.commit()

    # ── Public interface ─────────────────────────────────────────────────────

    def check(self, uid: str, ip: str) -> tuple[bool, str]:
        """
        Return (allowed: bool, reason: str).
        Call BEFORE making any Claude API call.
        """
        with self._lock:
            # 1. IP rate limit
            if not self._sliding_window_ok(self._ip_windows[ip],
                                           RATE_LIMIT_PER_IP_PER_MIN):
                return False, RATE_LIMIT_MESSAGE

            # 2. UID rate limit
            if not self._sliding_window_ok(self._uid_windows[uid],
                                           RATE_LIMIT_PER_UID_PER_MIN):
                return False, RATE_LIMIT_MESSAGE

            # 3. Daily cap
            today = self._today()
            count = self._get_daily_count(today)
            if count >= DAILY_CAP:
                return False, DAILY_LIMIT_MESSAGE

        return True, ""

    def record_call(self):
        """Increment the daily counter. Call AFTER a successful Claude API call."""
        today = self._today()
        with self._lock:
            with self._conn() as con:
                con.execute("""
                    INSERT INTO daily_usage (date, call_count) VALUES (?, 1)
                    ON CONFLICT(date) DO UPDATE SET call_count = call_count + 1
                """, (today,))
                con.commit()

    def get_daily_usage(self) -> dict:
        """Return today's usage stats (useful for a /api/status endpoint)."""
        today = self._today()
        count = self._get_daily_count(today)
        return {
            "date":       today,
            "calls_used": count,
            "calls_cap":  DAILY_CAP,
            "calls_left": max(0, DAILY_CAP - count),
            "pct_used":   round(count / DAILY_CAP * 100, 1),
        }

    # ── Cache ────────────────────────────────────────────────────────────────

    @staticmethod
    def make_key(text: str) -> str:
        """Stable SHA-256 key for any prompt or question string."""
        return hashlib.sha256(text.encode()).hexdigest()

    def get_cache(self, key: str) -> dict | None:
        """Return cached payload dict, or None if absent / expired."""
        cutoff = time.time() - CACHE_TTL_SECONDS
        with self._conn() as con:
            row = con.execute(
                "SELECT payload FROM response_cache WHERE cache_key=? AND created_at>?",
                (key, cutoff),
            ).fetchone()
        if row:
            try:
                return json.loads(row["payload"])
            except Exception:
                return None
        return None

    def set_cache(self, key: str, payload: dict):
        """Store payload dict in cache."""
        with self._conn() as con:
            con.execute("""
                INSERT INTO response_cache (cache_key, payload, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE
                    SET payload=excluded.payload, created_at=excluded.created_at
            """, (key, json.dumps(payload), time.time()))
            con.commit()

    def purge_cache(self):
        """Remove expired cache entries. Call from cleanup route."""
        cutoff = time.time() - CACHE_TTL_SECONDS
        with self._conn() as con:
            cur = con.execute(
                "DELETE FROM response_cache WHERE created_at < ?", (cutoff,)
            )
            con.commit()
            return cur.rowcount

    # ── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _get_daily_count(self, date: str) -> int:
        with self._conn() as con:
            row = con.execute(
                "SELECT call_count FROM daily_usage WHERE date=?", (date,)
            ).fetchone()
        return row["call_count"] if row else 0

    @staticmethod
    def _sliding_window_ok(window: deque, max_per_min: int) -> bool:
        """
        Sliding-window rate limiter (60-second window).
        Mutates `window` in place. Returns True if request is allowed.
        """
        now = time.time()
        cutoff = now - 60.0
        # Drop timestamps older than 60 s
        while window and window[0] < cutoff:
            window.popleft()
        if len(window) >= max_per_min:
            return False
        window.append(now)
        return True


# ── Module-level singleton ────────────────────────────────────────────────────
guard = APIGuard()
