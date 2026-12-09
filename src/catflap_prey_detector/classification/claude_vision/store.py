"""SQLite storage for shadow-mode events, frames, labels and cost calibration.

One database file (default runtime/shadow/shadow.sqlite). All timestamps are local
ISO strings ("2026-12-09T03:14:22.123"), so months/days can be selected by prefix.
Thread-safe: one connection guarded by a lock (used from the detection thread and
from the asyncio loop).
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at    TEXT NOT NULL,
    ended_at      TEXT,
    n_frames      INTEGER DEFAULT 0,      -- frames saved
    n_sent        INTEGER DEFAULT 0,      -- frames sent to Claude
    limit_reached INTEGER DEFAULT 0,      -- daily request limit hit during event
    best_frame_id INTEGER,
    cost_usd      REAL DEFAULT 0,         -- raw estimate (uncalibrated)
    label         TEXT,                   -- 'prey' | 'none' | 'not_cat' | NULL
    labeled_by    TEXT,
    labeled_at    TEXT,
    tg_message_id INTEGER
);
CREATE TABLE IF NOT EXISTS frames (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id   INTEGER NOT NULL REFERENCES events(id),
    ts         TEXT NOT NULL,
    path       TEXT,
    sent       INTEGER NOT NULL DEFAULT 0,
    yolo_conf  REAL                     -- YOLO confidence of the cat box
);
CREATE TABLE IF NOT EXISTS scores (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id      INTEGER NOT NULL REFERENCES frames(id),
    model         TEXT NOT NULL,
    ts            TEXT NOT NULL,
    score         INTEGER,
    input_tokens  INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    latency_s     REAL DEFAULT 0,
    cost_usd      REAL DEFAULT 0,
    error         TEXT
);
CREATE TABLE IF NOT EXISTS cost_calibration (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    month         TEXT NOT NULL,          -- 'YYYY-MM'
    actual_usd    REAL NOT NULL,          -- value from the Claude Console
    raw_at_set    REAL NOT NULL,          -- our raw estimate for the month at that moment
    set_at        TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


class ShadowStore:
    def __init__(self, db_path: str | Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.executescript(SCHEMA)
            self._migrate()
            self._db.commit()

    def _migrate(self) -> None:
        """Add columns introduced after the first release (databases created by v1)."""
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(frames)")}
        if "yolo_conf" not in cols:
            self._db.execute("ALTER TABLE frames ADD COLUMN yolo_conf REAL")

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._db.execute(sql, params)
            self._db.commit()
            return cur

    def _one(self, sql: str, params: tuple = ()):
        with self._lock:
            return self._db.execute(sql, params).fetchone()

    def _all(self, sql: str, params: tuple = ()):
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    # --- events / frames / scores -------------------------------------------------
    def new_event(self, started_at: str | None = None) -> int:
        return self._exec("INSERT INTO events (started_at) VALUES (?)", (started_at or now_iso(),)).lastrowid

    def add_frame(self, event_id: int, ts: str, path: str | None, sent: bool,
                  yolo_conf: float | None = None) -> int:
        frame_id = self._exec("INSERT INTO frames (event_id, ts, path, sent, yolo_conf) VALUES (?, ?, ?, ?, ?)",
                              (event_id, ts, path, int(sent), yolo_conf)).lastrowid
        self._exec("UPDATE events SET n_frames = n_frames + 1, n_sent = n_sent + ? WHERE id = ?",
                   (int(sent), event_id))
        return frame_id

    def add_score(self, frame_id: int, model: str, score: int | None, input_tokens: int,
                  output_tokens: int, latency_s: float, cost_usd: float, error: str = "") -> None:
        self._exec("INSERT INTO scores (frame_id, model, ts, score, input_tokens, output_tokens, latency_s, cost_usd, error)"
                   " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (frame_id, model, now_iso(), score, input_tokens, output_tokens, latency_s, cost_usd, error or None))

    def mark_limit_reached(self, event_id: int) -> None:
        self._exec("UPDATE events SET limit_reached = 1 WHERE id = ?", (event_id,))

    def finish_event(self, event_id: int, ended_at: str | None = None) -> dict:
        """Close the event, pick the best frame, store cost. Returns a summary dict."""
        cost = self._one("SELECT COALESCE(SUM(s.cost_usd), 0) FROM scores s JOIN frames f ON f.id = s.frame_id"
                         " WHERE f.event_id = ?", (event_id,))[0]
        # best frame = highest max-score over models; fallback: first frame of the event
        best = self._one("SELECT f.id FROM frames f JOIN scores s ON s.frame_id = f.id WHERE f.event_id = ?"
                         " AND s.score IS NOT NULL GROUP BY f.id ORDER BY MAX(s.score) DESC, f.id LIMIT 1", (event_id,))
        if best is None:
            best = self._one("SELECT id FROM frames WHERE event_id = ? ORDER BY sent DESC, id LIMIT 1", (event_id,))
        best_id = best[0] if best else None
        self._exec("UPDATE events SET ended_at = ?, cost_usd = ?, best_frame_id = ? WHERE id = ?",
                   (ended_at or now_iso(), cost, best_id, event_id))
        return self.event_summary(event_id)

    def event_summary(self, event_id: int) -> dict:
        ev = dict(self._one("SELECT * FROM events WHERE id = ?", (event_id,)))
        rows = self._all("SELECT s.model, MAX(s.score) AS max_score, AVG(s.score) AS avg_score, COUNT(s.score) AS n"
                         " FROM scores s JOIN frames f ON f.id = s.frame_id WHERE f.event_id = ? GROUP BY s.model",
                         (event_id,))
        ev["scores"] = {r["model"]: {"max": r["max_score"], "avg": r["avg_score"], "n": r["n"]} for r in rows}
        best = self._one("SELECT path FROM frames WHERE id = ?", (ev["best_frame_id"],)) if ev.get("best_frame_id") else None
        ev["best_frame_path"] = best[0] if best else None
        conf = self._one("SELECT MIN(yolo_conf), MAX(yolo_conf) FROM frames WHERE event_id = ?", (event_id,))
        ev["yolo_conf_min"], ev["yolo_conf_max"] = (conf[0], conf[1]) if conf else (None, None)
        return ev

    def set_tg_message(self, event_id: int, message_id: int) -> None:
        self._exec("UPDATE events SET tg_message_id = ? WHERE id = ?", (message_id, event_id))

    def set_label(self, event_id: int, label: str, labeled_by: str) -> None:
        if label not in ("prey", "none", "not_cat"):
            raise ValueError(f"invalid label {label!r}")
        self._exec("UPDATE events SET label = ?, labeled_by = ?, labeled_at = ? WHERE id = ?",
                   (label, labeled_by, now_iso(), event_id))

    # --- limits / costs -------------------------------------------------------------
    def requests_on_day(self, day: str | None = None) -> int:
        """Number of API requests (one per model per frame) on a day 'YYYY-MM-DD'."""
        day = day or datetime.now().strftime("%Y-%m-%d")
        return self._one("SELECT COUNT(*) FROM scores WHERE ts LIKE ?", (f"{day}%",))[0]

    def raw_cost(self, month: str, since: str | None = None) -> float:
        sql = "SELECT COALESCE(SUM(cost_usd), 0) FROM scores WHERE ts LIKE ?"
        params: tuple = (f"{month}%",)
        if since:
            sql += " AND ts > ?"
            params += (since,)
        return self._one(sql, params)[0]

    def set_calibration(self, actual_usd: float, month: str | None = None) -> dict:
        month = month or datetime.now().strftime("%Y-%m")
        raw = self.raw_cost(month)
        self._exec("INSERT INTO cost_calibration (month, actual_usd, raw_at_set, set_at) VALUES (?, ?, ?, ?)",
                   (month, actual_usd, raw, now_iso()))
        return self.month_cost(month)

    def correction_factor(self) -> float:
        """Ratio actual/estimated from the latest calibration, clamped to 0.5..2 (1.0 if unknown)."""
        row = self._one("SELECT actual_usd, raw_at_set FROM cost_calibration ORDER BY id DESC LIMIT 1")
        if not row or row["raw_at_set"] < 0.01:
            return 1.0
        return max(0.5, min(2.0, row["actual_usd"] / row["raw_at_set"]))

    def month_cost(self, month: str | None = None) -> dict:
        """Best estimate for the month: last Console value + estimates since then (scaled)."""
        month = month or datetime.now().strftime("%Y-%m")
        factor = self.correction_factor()
        cal = self._one("SELECT * FROM cost_calibration WHERE month = ? ORDER BY id DESC LIMIT 1", (month,))
        if cal:
            since = self.raw_cost(month, since=cal["set_at"])
            total = cal["actual_usd"] + since * factor
            return {"month": month, "total_usd": total, "factor": factor, "calibrated_at": cal["set_at"],
                    "actual_usd": cal["actual_usd"], "estimated_since_usd": since * factor}
        raw = self.raw_cost(month)
        return {"month": month, "total_usd": raw * factor, "factor": factor, "calibrated_at": None,
                "actual_usd": None, "estimated_since_usd": raw * factor}

    def close(self) -> None:
        with self._lock:
            self._db.close()
