"""Tamper-evident audit log of every upload attempt (SQLite, append-only, hash-chained).

One row per event; an attempt has several (admission, content_gate, processed, error...). Each row stores
prev_hash and hash = SHA-256(prev_hash + canonical row), so editing or deleting an earlier row breaks every later
hash and `verify()` pinpoints where. Stores no file content and no passwords.
"""
from __future__ import annotations

import csv
import getpass
import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GENESIS = "0" * 64
_COLS = ("seq", "ts", "attempt_id", "event", "sha256", "filename", "source", "user", "verdict", "decision", "data", "prev_hash")


def _row_hash(prev: str, row: Dict[str, Any]) -> str:
    canon = json.dumps([row[c] for c in _COLS if c != "prev_hash"], ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256((prev + canon).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._conn()) as c:
            c.execute("""CREATE TABLE IF NOT EXISTS events(
                seq INTEGER PRIMARY KEY, ts TEXT NOT NULL, attempt_id TEXT NOT NULL, event TEXT NOT NULL,
                sha256 TEXT, filename TEXT, source TEXT, user TEXT, verdict TEXT, decision TEXT, data TEXT,
                prev_hash TEXT NOT NULL, hash TEXT NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS ix_attempt ON events(attempt_id)")
            c.execute("CREATE INDEX IF NOT EXISTS ix_sha ON events(sha256)")
            c.commit()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        return c

    # -- write ---------------------------------------------------------------------------------------------
    def append(self, attempt_id: str, event: str, data: Optional[Dict[str, Any]] = None, *, sha256: str = "",
               filename: str = "", source: str = "", user: Optional[str] = None, verdict: str = "",
               decision: str = "") -> int:
        try:
            user = user or getpass.getuser()
        except Exception:
            user = user or "unknown"
        with self._lock, closing(self._conn()) as c:
            c.execute("BEGIN IMMEDIATE")
            last = c.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
            seq, prev = (last["seq"] + 1, last["hash"]) if last else (1, GENESIS)
            row = {"seq": seq, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "attempt_id": attempt_id,
                   "event": event, "sha256": sha256, "filename": filename[:255], "source": source, "user": user,
                   "verdict": verdict, "decision": decision,
                   "data": json.dumps(data or {}, ensure_ascii=False, separators=(",", ":"), default=str), "prev_hash": prev}
            c.execute(f"INSERT INTO events({','.join(_COLS)},hash) VALUES({','.join('?' * len(_COLS))},?)",
                      [row[k] for k in _COLS] + [_row_hash(prev, row)])
            c.execute("COMMIT")
            return seq

    # -- read ----------------------------------------------------------------------------------------------
    def events(self, attempt_id: str) -> List[Dict[str, Any]]:
        with closing(self._conn()) as c:
            return [self._decode(r) for r in c.execute("SELECT * FROM events WHERE attempt_id=? ORDER BY seq", (attempt_id,))]

    @staticmethod
    def _decode(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        try:
            d["data"] = json.loads(d["data"] or "{}")
        except ValueError:
            d["data"] = {}
        return d

    def attempts(self, limit: int = 200, decision: str = "", verdict: str = "", text: str = "") -> List[Dict[str, Any]]:
        """Latest state per attempt (newest first): admission verdict + what happened afterwards."""
        with closing(self._conn()) as c:
            ids = [r["attempt_id"] for r in c.execute(
                "SELECT attempt_id, MAX(seq) m FROM events GROUP BY attempt_id ORDER BY m DESC LIMIT ?", (limit * 3,))]
            out: List[Dict[str, Any]] = []
            for aid in ids:
                evs = [self._decode(r) for r in c.execute("SELECT * FROM events WHERE attempt_id=? ORDER BY seq", (aid,))]
                adm = next((e for e in evs if e["event"] == "admission"), evs[0])
                rec = {"attempt_id": aid, "ts": adm["ts"], "filename": adm["filename"], "sha256": adm["sha256"],
                       "source": adm["source"], "user": adm["user"], "verdict": adm["verdict"], "decision": adm["decision"],
                       "score": adm["data"].get("score", 0), "size": adm["data"].get("size", 0),
                       "detected_type": adm["data"].get("detected_type", ""),
                       "reasons": adm["data"].get("reasons", []), "events": [e["event"] for e in evs],
                       "doc_type": "", "outcome": "", "content_decision": ""}
                for e in evs:
                    if e["event"] == "content_gate":
                        rec["content_decision"] = e["decision"]
                    if e["event"] == "processed":
                        rec["doc_type"], rec["outcome"] = e["data"].get("doc_type", ""), e["data"].get("status", "")
                    if e["event"] == "error":
                        rec["outcome"] = "error"
                if decision and rec["decision"] != decision and rec["content_decision"] != decision:
                    continue
                if verdict and rec["verdict"] != verdict:
                    continue
                if text and text.lower() not in (rec["filename"] + rec["sha256"]).lower():
                    continue
                out.append(rec)
                if len(out) >= limit:
                    break
            return out

    def last_admission(self, sha256: str) -> Optional[Dict[str, Any]]:
        with closing(self._conn()) as c:
            r = c.execute("SELECT * FROM events WHERE sha256=? AND event='admission' ORDER BY seq DESC LIMIT 1", (sha256,)).fetchone()
            return self._decode(r) if r else None

    def head(self) -> Tuple[int, str]:
        with closing(self._conn()) as c:
            r = c.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
            return (r["seq"], r["hash"]) if r else (0, GENESIS)

    def verify(self) -> Dict[str, Any]:
        """Recompute the whole chain. -> {ok, count, bad_seq, reason}."""
        prev, n = GENESIS, 0
        with closing(self._conn()) as c:
            for r in c.execute("SELECT * FROM events ORDER BY seq"):
                n += 1
                row = dict(r)
                if row["seq"] != n:
                    return {"ok": False, "count": n, "bad_seq": n, "reason": f"missing row(s) before seq {row['seq']}"}
                if row["prev_hash"] != prev:
                    return {"ok": False, "count": n, "bad_seq": row["seq"], "reason": "prev_hash does not link to the previous row"}
                if _row_hash(prev, row) != row["hash"]:
                    return {"ok": False, "count": n, "bad_seq": row["seq"], "reason": "row content was modified"}
                prev = row["hash"]
        return {"ok": True, "count": n, "bad_seq": None, "reason": ""}

    def export_csv(self, dest: Path) -> int:
        rows = self.attempts(limit=1_000_000)
        with open(dest, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_utc", "attempt_id", "filename", "sha256", "source", "user", "verdict", "decision", "score",
                        "content_decision", "doc_type", "outcome", "reasons"])
            for r in rows:
                w.writerow([r["ts"], r["attempt_id"], r["filename"], r["sha256"], r["source"], r["user"], r["verdict"],
                            r["decision"], r["score"], r["content_decision"], r["doc_type"], r["outcome"], "; ".join(r["reasons"])])
        return len(rows)
