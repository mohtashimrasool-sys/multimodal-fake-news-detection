"""SQLite database: USER -> NEWS (one-to-many) -> RESULT (one-to-one), as in the project ERD."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).with_name("app.db")


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT NOT NULL,
                email         TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS news (
                news_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                text     TEXT NOT NULL,
                image    TEXT NOT NULL,
                date     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                user_id  INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS results (
                result_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                predicted_class INTEGER NOT NULL,
                prediction      TEXT NOT NULL,
                confidence      REAL NOT NULL,
                probabilities   TEXT NOT NULL,
                news_id         INTEGER NOT NULL UNIQUE REFERENCES news(news_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS news_user_order ON news(user_id, news_id);
            """
        )
        if "truncated" not in {r["name"] for r in db.execute("PRAGMA table_info(news)")}:
            db.execute("ALTER TABLE news ADD COLUMN truncated INTEGER")
        if "variant" not in {r["name"] for r in db.execute("PRAGMA table_info(news)")}:
            db.execute("ALTER TABLE news ADD COLUMN variant TEXT")
        if "ignored_prefix" not in {r["name"] for r in db.execute("PRAGMA table_info(news)")}:
            db.execute("ALTER TABLE news ADD COLUMN ignored_prefix TEXT")


# ---------- users ----------
def create_user(name: str, email: str, password_hash: str) -> int:
    """Raises sqlite3.IntegrityError if the email is already registered."""
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            (name, email, password_hash),
        )
        return cur.lastrowid


def get_user_by_email(email: str) -> Optional[sqlite3.Row]:
    with get_db() as db:
        return db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()


def get_user_by_id(user_id: int) -> Optional[sqlite3.Row]:
    with get_db() as db:
        return db.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()


# ---------- analyses ----------
def save_analysis(user_id: int, text: str, image_name: str, pred: Dict[str, Any]) -> int:
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO news (text, image, user_id, truncated, variant, ignored_prefix) VALUES (?, ?, ?, ?, ?, ?)",
            (text, image_name, user_id, pred.get("text_truncated"), pred.get("variant"), pred.get("ignored_prefix")),
        )
        news_id = cur.lastrowid
        db.execute(
            "INSERT INTO results (predicted_class, prediction, confidence, probabilities, news_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (pred["predicted_class"], pred["class_name"], pred["confidence"],
             json.dumps(pred["class_probabilities"]), news_id),
        )
        return news_id


def list_history(user_id: int, limit: int = 50, before: Optional[int] = None) -> List[Dict[str, Any]]:
    with get_db() as db:
        rows = db.execute(
            "SELECT n.news_id, n.text, n.image, n.date, n.truncated, n.variant, n.ignored_prefix, "
            "       r.predicted_class, r.prediction, r.confidence, r.probabilities "
            "FROM news n JOIN results r ON r.news_id = n.news_id "
            "WHERE n.user_id = ? AND (? IS NULL OR n.news_id < ?) ORDER BY n.news_id DESC LIMIT ?",
            (user_id, before, before, limit),
        ).fetchall()
    return [
        {
            "variant": r["variant"],
            "ignored_prefix": r["ignored_prefix"] or "",
            "text_truncated": None if r["truncated"] is None else bool(r["truncated"]),
            "news_id": r["news_id"],
            "text": r["text"],
            "image": r["image"],
            "date": r["date"],
            "predicted_class": r["predicted_class"],
            "class_name": r["prediction"],
            "confidence": r["confidence"],
            "class_probabilities": json.loads(r["probabilities"]),
        }
        for r in rows
    ]


def get_history_image(user_id: int, news_id: int) -> Optional[str]:
    """Return an image filename only when the analysis belongs to this user."""
    with get_db() as db:
        row = db.execute(
            "SELECT image FROM news WHERE news_id = ? AND user_id = ?",
            (news_id, user_id),
        ).fetchone()
    return row["image"] if row else None


def analytics(user_id: int, days: int):
    """Aggregate this account only, irrespective of history pagination."""
    with get_db() as db:
        rows = db.execute(
            """SELECT date(n.date) AS day, r.predicted_class AS cls,
                      count(*) AS total, sum(r.confidence) AS scores
               FROM news n JOIN results r ON n.news_id=r.news_id
               WHERE n.user_id=? AND (?=0 OR n.date>=date('now',?))
               GROUP BY day,cls ORDER BY day""",
            (user_id, days, f"-{max(0, days-1)} days"),
        ).fetchall()
    counts = [0]*6
    daily = {}
    scores = 0
    for row in rows:
        counts[row["cls"]] += row["total"]
        daily[row["day"]] = daily.get(row["day"],0) + row["total"]
        scores += row["scores"]
    total = sum(counts)
    return {"total": total, "average": scores/total if total else None,
            "counts": counts, "daily": daily}


def delete_history(user_id: int, news_id: Optional[int]):
    """Delete only this user's rows. Results cascade via the foreign key."""
    where = "user_id = ?"
    args = [user_id]
    if news_id is not None:
        where += " AND news_id = ?"
        args.append(news_id)
    with get_db() as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("SELECT image FROM news WHERE " + where, args).fetchall()
        db.execute("DELETE FROM news WHERE " + where, args)
        images = {row["image"] for row in rows}
        if images:
            images.difference_update(row["image"] for row in db.execute("SELECT image FROM news"))
        return len(rows), images
