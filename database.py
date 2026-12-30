from contextlib import contextmanager
import hashlib
from pathlib import Path
import sqlite3
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "legal_hub.db"


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def init_db(db_path: Path = DB_PATH) -> None:
    """初始化法規、裁判/釋字與自訂筆記資料表"""
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS statutes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL DEFAULT '一般',
                law_name TEXT NOT NULL,
                article_no TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                UNIQUE(law_name, article_no)
            );

            CREATE INDEX IF NOT EXISTS idx_statutes_category
                ON statutes(category);
            CREATE INDEX IF NOT EXISTS idx_statutes_law_name
                ON statutes(law_name);

            CREATE TABLE IF NOT EXISTS rulings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ruling_type TEXT NOT NULL,
                ruling_no TEXT NOT NULL,
                year_or_group TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL DEFAULT '',
                holding TEXT NOT NULL DEFAULT '',
                reasoning TEXT NOT NULL DEFAULT '',
                ruling_date TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                UNIQUE(ruling_type, ruling_no)
            );

            CREATE INDEX IF NOT EXISTS idx_rulings_type_group
                ON rulings(ruling_type, year_or_group);
            CREATE INDEX IF NOT EXISTS idx_rulings_no
                ON rulings(ruling_no);

            CREATE TABLE IF NOT EXISTS items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT '一般',
                content TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );

            CREATE INDEX IF NOT EXISTS idx_items_category
                ON items(category);
            """
        )


def upsert_statute(
    category: str,
    law_name: str,
    article_no: str,
    content: str,
    db_path: Path = DB_PATH,
) -> str:
    """寫入或更新法規條文；回傳 'inserted' | 'updated' | 'unchanged'"""
    category = (category or "一般").strip()
    law_name = (law_name or "").strip()
    article_no = (article_no or "").strip()
    content = (content or "").strip()
    new_hash = _sha256_text(f"{category}\n{law_name}\n{article_no}\n{content}")

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, category, content_hash
            FROM statutes
            WHERE law_name = ? AND article_no = ?
            """,
            (law_name, article_no),
        ).fetchone()

        if row is None:
            conn.execute(
                """
                INSERT INTO statutes (category, law_name, article_no, content, content_hash)
                VALUES (?, ?, ?, ?, ?)
                """,
                (category, law_name, article_no, content, new_hash),
            )
            return "inserted"

        if row["category"] == category and row["content_hash"] == new_hash:
            return "unchanged"

        conn.execute(
            """
            UPDATE statutes
            SET category = ?,
                content = ?,
                content_hash = ?,
                updated_at = datetime('now', 'localtime')
            WHERE id = ?
            """,
            (category, content, new_hash, row["id"]),
        )
        return "updated"


def upsert_ruling(
    ruling_type: str,
    ruling_no: str,
    year_or_group: str = "",
    title: str = "",
    holding: str = "",
    reasoning: str = "",
    ruling_date: str = "",
    db_path: Path = DB_PATH,
) -> str:
    """寫入或更新憲判字或大法官釋字；回傳 'inserted' | 'updated' | 'unchanged'"""
    ruling_type = (ruling_type or "").strip()
    ruling_no = (ruling_no or "").strip()
    year_or_group = (year_or_group or "").strip()
    title = (title or "").strip()
    holding = (holding or "").strip()
    reasoning = (reasoning or "").strip()
    ruling_date = (ruling_date or "").strip()

    payload = "\n".join(
        [ruling_type, ruling_no, year_or_group, title, holding, reasoning, ruling_date]
    )
    new_hash = _sha256_text(payload)

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, content_hash
            FROM rulings
            WHERE ruling_type = ? AND ruling_no = ?
            """,
            (ruling_type, ruling_no),
        ).fetchone()

        if row is None:
            conn.execute(
                """
                INSERT INTO rulings (
                    ruling_type, ruling_no, year_or_group, title,
                    holding, reasoning, ruling_date, content_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ruling_type,
                    ruling_no,
                    year_or_group,
                    title,
                    holding,
                    reasoning,
                    ruling_date,
                    new_hash,
                ),
            )
            return "inserted"

        if row["content_hash"] == new_hash:
            return "unchanged"

        conn.execute(
            """
            UPDATE rulings
            SET year_or_group = ?,
                title = ?,
                holding = ?,
                reasoning = ?,
                ruling_date = ?,
                content_hash = ?,
                updated_at = datetime('now', 'localtime')
            WHERE id = ?
            """,
            (
                year_or_group,
                title,
                holding,
                reasoning,
                ruling_date,
                new_hash,
                row["id"],
            ),
        )
        return "updated"


def get_existing_ruling_nos(
    ruling_type: str, db_path: Path = DB_PATH
) -> set[str]:
    """取得指定類型已收錄的字號集合，供增量比對使用"""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT ruling_no FROM rulings WHERE ruling_type = ?",
            ((ruling_type or "").strip(),),
        ).fetchall()
    return {row["ruling_no"] for row in rows if row["ruling_no"]}


def search_statutes(
    category: str = "全部",
    query: str = "",
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    sql = """
        SELECT id, category, law_name, article_no, content, updated_at
        FROM statutes
        WHERE 1=1
    """
    params: list[Any] = []

    if category and category != "全部":
        sql += " AND category = ?"
        params.append(category.strip())

    q = (query or "").strip()
    if q:
        like = f"%{q}%"
        sql += " AND (law_name LIKE ? OR article_no LIKE ? OR content LIKE ?)"
        params.extend([like, like, like])

    sql += " ORDER BY id ASC"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def search_rulings(
    ruling_type: str = "憲判字",
    group: str = "全部",
    query: str = "",
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    sql = """
        SELECT id, ruling_type, ruling_no, year_or_group, title,
               holding, reasoning, ruling_date, updated_at
        FROM rulings
        WHERE 1=1
    """
    params: list[Any] = []

    if ruling_type and ruling_type != "全部":
        sql += " AND ruling_type = ?"
        params.append(ruling_type.strip())

    if group and group != "全部":
        sql += " AND year_or_group = ?"
        params.append(group.strip())

    q = (query or "").strip()
    if q:
        like = f"%{q}%"
        sql += """
            AND (
                ruling_no LIKE ?
                OR title LIKE ?
                OR holding LIKE ?
                OR reasoning LIKE ?
            )
        """
        params.extend([like, like, like, like])

    sql += " ORDER BY id DESC"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def list_items(
    query: str = "",
    category: str = "全部",
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    sql = """
        SELECT id, title, category, content, created_at, updated_at
        FROM items
        WHERE 1=1
    """
    params: list[Any] = []

    if category and category != "全部":
        sql += " AND category = ?"
        params.append(category.strip())

    q = (query or "").strip()
    if q:
        like = f"%{q}%"
        sql += " AND (title LIKE ? OR content LIKE ?)"
        params.extend([like, like])

    sql += " ORDER BY id DESC"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def create_item(
    title: str,
    category: str = "一般",
    content: str = "",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO items (title, category, content)
            VALUES (?, ?, ?)
            """,
            (title.strip(), (category or "一般").strip(), content),
        )
        row = conn.execute(
            """
            SELECT id, title, category, content, created_at, updated_at
            FROM items
            WHERE id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return dict(row)


def delete_item(item_id: int, db_path: Path = DB_PATH) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
    return cur.rowcount > 0