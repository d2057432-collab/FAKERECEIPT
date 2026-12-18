"""
history_db.py — Lightweight SQLite Persistent Scan History & Replay Detection for FakeReceipt.

Stores scan metadata, perceptual hashes (dHash), SHA-256, and extracted UTRs
so merchants can catch REPLAYED / DUPLICATE payment screenshots (exact file reuse,
re-compressed forwards, or duplicate 12-digit UTR claims).
Zero image blobs are persisted in SQLite.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "history.db"

# Hamming distance <= 6 out of 64 bits indicates near-identical recompressed screenshots
DHASH_NEAR_DUPLICATE_THRESHOLD = 6


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute bit-level Hamming distance between two 16-char hex dHashes."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except ValueError:
        return 64


@contextmanager
def _connect(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the scans table and indexes if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                dhash TEXT NOT NULL,
                utr TEXT DEFAULT '',
                amount TEXT DEFAULT '',
                payee TEXT DEFAULT '',
                upi_handle TEXT DEFAULT '',
                heuristic_score REAL DEFAULT 0,
                ml_probability REAL DEFAULT 0,
                final_score INTEGER DEFAULT 0,
                risk_band TEXT DEFAULT 'Low',
                field_source TEXT DEFAULT 'unavailable',
                is_sample INTEGER DEFAULT 0,
                replay_flag TEXT DEFAULT 'none',
                summary TEXT DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_sha256 ON scans(sha256)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_utr ON scans(utr)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_created ON scans(created_at DESC)")


def check_replay(
    *,
    sha256: str,
    dhash: str,
    utr: str = "",
    is_sample: bool = False,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """
    Check whether this receipt matches any previously scanned receipt in history.
    Note: Built-in synthetic demo samples are checked for informational awareness
    only so re-clicking a demo sample during a viva doesn't distort its score.
    """
    init_db(db_path)
    clean_utr = "".join(ch for ch in (utr or "") if ch.isalnum())
    matches: list[dict[str, Any]] = []
    match_type = "none"

    with _connect(db_path) as conn:
        # 1. Exact SHA-256 match
        rows = conn.execute(
            "SELECT run_id, filename, created_at, final_score, risk_band, amount, utr "
            "FROM scans WHERE sha256 = ? AND is_sample = ? ORDER BY id DESC LIMIT 3",
            (sha256, 1 if is_sample else 0),
        ).fetchall()
        for r in rows:
            matches.append({"reason": "exact_sha256", "distance": 0, **dict(r)})
            match_type = "exact_duplicate"

        # 2. Duplicate UTR (different image claiming same payment ID)
        if clean_utr and len(clean_utr) >= 10 and match_type == "none":
            rows = conn.execute(
                "SELECT run_id, filename, created_at, final_score, risk_band, amount, utr "
                "FROM scans WHERE utr = ? AND sha256 != ? AND is_sample = ? ORDER BY id DESC LIMIT 3",
                (clean_utr, sha256, 1 if is_sample else 0),
            ).fetchall()
            for r in rows:
                matches.append({"reason": "duplicate_utr", "distance": None, **dict(r)})
                match_type = "duplicate_utr"

        # 3. Near-duplicate perceptual dHash (re-compressed / forwarded copy)
        if dhash and match_type == "none":
            recent = conn.execute(
                "SELECT run_id, filename, created_at, dhash, final_score, risk_band, amount, utr "
                "FROM scans WHERE is_sample = ? ORDER BY id DESC LIMIT 250",
                (1 if is_sample else 0,),
            ).fetchall()
            for r in recent:
                dist = hamming_distance_hex(dhash, r["dhash"])
                if dist <= DHASH_NEAR_DUPLICATE_THRESHOLD:
                    item = dict(r)
                    item.pop("dhash", None)
                    matches.append({"reason": "near_duplicate_dhash", "distance": dist, **item})
                    match_type = "near_duplicate"
                    if len(matches) >= 3:
                        break

    is_alert = (match_type != "none") and (not is_sample)
    if match_type == "exact_duplicate":
        note = (
            f"Exact same image file (SHA-256 match) was previously scanned on "
            f"{matches[0]['created_at'][:19].replace('T', ' ')} ({matches[0]['filename']})."
        )
    elif match_type == "duplicate_utr":
        note = (
            f"UTR '{clean_utr}' was already seen on a different receipt "
            f"({matches[0]['filename']} on {matches[0]['created_at'][:10]})."
        )
    elif match_type == "near_duplicate":
        note = (
            f"Near-identical image (dHash distance {matches[0]['distance']}/64) matches "
            f"previously scanned '{matches[0]['filename']}'. Possible re-compressed replay."
        )
    else:
        note = "No matching SHA-256, near-duplicate visual hash, or duplicate UTR found in local history."

    if is_sample and match_type != "none":
        note = f"Demo sample re-check (no penalty applied): {note}"

    return {
        "is_duplicate": match_type != "none",
        "is_alert": is_alert,
        "match_type": match_type,
        "matches": matches,
        "note": note,
        "points": 25 if is_alert and match_type in ("exact_duplicate", "duplicate_utr") else (18 if is_alert else 0),
    }


def record_scan(report: dict[str, Any], db_path: Path = DB_PATH) -> None:
    """Persist a completed analysis summary into SQLite."""
    init_db(db_path)
    fields = report.get("ocr", {}).get("fields", {})
    foren = report.get("forensics", {})
    ml = report.get("ml_prediction", {})
    replay = report.get("replay", {})
    created_at = report.get("generated_at") or datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO scans (
                run_id, created_at, filename, sha256, dhash, utr, amount, payee,
                upi_handle, heuristic_score, ml_probability, final_score, risk_band,
                field_source, is_sample, replay_flag, summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.get("run_id", ""),
                created_at,
                report.get("filename", "receipt"),
                foren.get("sha256", ""),
                foren.get("dhash", ""),
                str(fields.get("utr", "") or ""),
                str(fields.get("amount", "") or ""),
                str(fields.get("payee", "") or ""),
                str(fields.get("upi_handle", "") or ""),
                float(report.get("heuristic_score", report.get("risk_score", 0))),
                float(ml.get("probability", 0.0) if ml.get("available") else 0.0),
                int(report.get("risk_score", 0)),
                str(report.get("risk_band", "Low")),
                str(report.get("ocr", {}).get("field_source", "unavailable")),
                1 if report.get("is_sample") else 0,
                str(replay.get("match_type", "none")),
                str(report.get("summary", ""))[:300],
            ),
        )


def list_scans(
    *,
    limit: int = 60,
    band: str = "",
    search: str = "",
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    init_db(db_path)
    clauses = []
    params: list[Any] = []
    if band and band.lower() in ("low", "medium", "high"):
        clauses.append("LOWER(risk_band) = ?")
        params.append(band.lower())
    if search.strip():
        q = f"%{search.strip()}%"
        clauses.append("(filename LIKE ? OR utr LIKE ? OR payee LIKE ? OR upi_handle LIKE ? OR amount LIKE ?)")
        params.extend([q, q, q, q, q])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(200, int(limit))))
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM scans {where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def get_history_stats(db_path: Path = DB_PATH) -> dict[str, Any]:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN LOWER(risk_band)='low' THEN 1 ELSE 0 END) AS low_count,
                SUM(CASE WHEN LOWER(risk_band)='medium' THEN 1 ELSE 0 END) AS medium_count,
                SUM(CASE WHEN LOWER(risk_band)='high' THEN 1 ELSE 0 END) AS high_count,
                SUM(CASE WHEN replay_flag != 'none' AND is_sample = 0 THEN 1 ELSE 0 END) AS replay_alerts,
                ROUND(AVG(final_score), 1) AS avg_score
            FROM scans
            """
        ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "low": int(row["low_count"] or 0),
        "medium": int(row["medium_count"] or 0),
        "high": int(row["high_count"] or 0),
        "replay_alerts": int(row["replay_alerts"] or 0),
        "avg_score": float(row["avg_score"] or 0.0),
    }


def delete_scan(run_id: str, db_path: Path = DB_PATH) -> bool:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM scans WHERE run_id = ?", (run_id,))
        return cur.rowcount > 0


def clear_history(db_path: Path = DB_PATH) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM scans")
        return cur.rowcount


def export_history_csv(db_path: Path = DB_PATH) -> str:
    rows = list_scans(limit=500, db_path=db_path)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "Timestamp (UTC)", "Run ID", "Filename", "Final Risk Score", "Band",
            "Heuristic Score", "ML Probability %", "Amount", "Payee", "UPI Handle",
            "UTR", "Replay Flag", "SHA-256", "dHash", "Sample?", "Summary",
        ]
    )
    for r in rows:
        w.writerow(
            [
                r["created_at"], r["run_id"], r["filename"], r["final_score"], r["risk_band"],
                r["heuristic_score"], r["ml_probability"], r["amount"], r["payee"], r["upi_handle"],
                r["utr"], r["replay_flag"], r["sha256"], r["dhash"], "Yes" if r["is_sample"] else "No",
                r["summary"],
            ]
        )
    return buf.getvalue()
