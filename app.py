from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

import database as db
import scheduler as _scheduler

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "legal_hub.db"
CATEGORIES_PATH = BASE_DIR / "static" / "categories.json"
LAW_TARGETS_PATH = BASE_DIR / "static" / "law_targets.json"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_env_file(BASE_DIR / ".env")

SCHEDULE_INFO: str = getattr(
    _scheduler,
    "SCHEDULE_INFO",
    "每日 00:00（Asia/Taipei）自動背景同步",
)

logger = logging.getLogger("legal_hub.app")

try:
    from ai_analyzer import analyze_case as _analyze_case  # type: ignore
except Exception:  # pragma: no cover
    _analyze_case = None


def _noop() -> None:
    return None


start_scheduler = (
    getattr(_scheduler, "start_scheduler", None)
    or getattr(_scheduler, "init_scheduler", None)
    or _noop
)
stop_scheduler = (
    getattr(_scheduler, "stop_scheduler", None)
    or getattr(_scheduler, "shutdown_scheduler", None)
    or _noop
)

MAIN_CATEGORY_ORDER: list[str] = [
    "憲法",
    "民法",
    "民事特別法",
    "刑法",
    "刑事特別法",
    "商事法",
    "民事訴訟法",
    "民訴特別法",
    "刑事訴訟法",
    "刑訴特別法",
    "行政法",
    "組織法",
]

DEFAULT_CATEGORY_CONFIG: dict[str, Any] = {
    "main_categories": list(MAIN_CATEGORY_ORDER),
    "category_tree": {
        "民事特別法": [
            "消費者保護法",
            "金融消費者保護法",
            "土地法",
        ],
        "刑事特別法": [
            "毒品危害防制條例",
            "貪污治罪條例",
            "槍砲彈藥刀械管制條例",
            "組織犯罪防制條例",
            "洗錢防制法",
            "性侵害犯罪防治法",
            "兒童及少年性剝削防制條例",
            "詐欺犯罪危害防制條例",
        ],
        "商事法": [
            "公司法",
            "證券交易法",
            "保險法",
            "海商法",
            "票據法",
        ],
        "民訴特別法": [
            "家事事件法",
            "非訟事件法",
            "強制執行法",
            "破產法",
            "消費者債務清理條例",
            "提存法",
        ],
        "刑訴特別法": [
            "少年事件處理法",
            "軍事審判法",
            "刑事補償法",
            "速審法（刑事妥速審判法）",
            "證人保護法",
        ],
    },
    "subcategory_laws": {},
    "badge_colors": {},
}

SHIZI_RANGES: dict[str, tuple[int, int]] = {
    "釋字 1~200": (1, 200),
    "釋字 201~500": (201, 500),
    "釋字 501~700": (501, 700),
    "釋字 701~813": (701, 813),
}

_CN_NUM: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "百": 100,
    "千": 1000,
}

_ARTICLE_RE = re.compile(
    r"第\s*([0-9一二三四五六七八九十〇]+)\s*(?:之|-)?\s*([0-9一二三四五六七八九十〇]+)?\s*條"
)


def _cn_to_int(token: str | None) -> int:
    if not token:
        return 0
    s = token.strip()
    if s.isdigit():
        return int(s)
    total = 0
    section = 0
    num = 0
    for ch in s:
        if ch in ("千", "百", "十"):
            unit = _CN_NUM[ch]
            section += (num or 1) * unit
            num = 0
        elif ch in _CN_NUM:
            num = _CN_NUM[ch]
    return total + section + num


def _article_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    raw_no = re.sub(r"[\s ]+", "", str(row.get("article_no") or ""))
    law_name = str(row.get("law_name") or "")
    row_id = int(row.get("id") or 0)

    is_extra = (
        1
        if any(k in raw_no for k in ("增修", "附則", "決議", "附件", "表"))
        else 0
    )
    m = _ARTICLE_RE.search(raw_no)
    if m:
        main_no = _cn_to_int(m.group(1))
        sub_no = _cn_to_int(m.group(2))
        return (law_name, is_extra, 0, main_no, sub_no, raw_no, row_id)
    return (law_name, is_extra, 1, 999999, 0, raw_no, row_id)


class ItemCreate(BaseModel):
    title: str
    category: str = "一般"
    content: str = ""


class CaseAnalyzeRequest(BaseModel):
    query: str
    focus_area: str = "綜合"


def _normalize_main_categories(raw_cats: Any) -> list[str]:
    result: list[str] = []
    if isinstance(raw_cats, list):
        for item in raw_cats:
            name = str(item).strip()
            if name and name not in result:
                result.append(name)
    for cat in MAIN_CATEGORY_ORDER:
        if cat not in result:
            result.append(cat)
    return result


def load_category_config() -> dict[str, Any]:
    config: dict[str, Any] = {
        "main_categories": list(DEFAULT_CATEGORY_CONFIG["main_categories"]),
        "category_tree": {
            k: list(v) for k, v in DEFAULT_CATEGORY_CONFIG["category_tree"].items()
        },
        "subcategory_laws": {},
        "badge_colors": {},
    }

    if not CATEGORIES_PATH.exists():
        logger.warning("找不到 %s，使用預設分類設定", CATEGORIES_PATH)
        return config

    try:
        with CATEGORIES_PATH.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception as exc:
        logger.warning("讀取 %s 失敗（%s），使用預設分類設定", CATEGORIES_PATH, exc)
        return config

    if not isinstance(data, dict):
        logger.warning(
            "%s 最外層應為 dict，實際為 %s；改用預設分類設定（請勿將 law_targets.json 陣列貼入此檔）",
            CATEGORIES_PATH,
            type(data).__name__,
        )
        return config

    config["main_categories"] = _normalize_main_categories(data.get("main_categories"))

    tree = data.get("category_tree")
    if isinstance(tree, dict):
        normalized_tree: dict[str, list[str]] = {}
        for k, v in tree.items():
            key = str(k).strip()
            if key and isinstance(v, list):
                normalized_tree[key] = [str(x).strip() for x in v if str(x).strip()]
        if normalized_tree:
            config["category_tree"] = normalized_tree

    sub_laws = data.get("subcategory_laws")
    if isinstance(sub_laws, dict):
        config["subcategory_laws"] = {
            str(k).strip(): [str(x).strip() for x in v if str(x).strip()]
            for k, v in sub_laws.items()
            if str(k).strip() and isinstance(v, list)
        }

    badges = data.get("badge_colors")
    if isinstance(badges, dict):
        normalized_badges: dict[str, Any] = {}
        for k, v in badges.items():
            key = str(k).strip()
            if not key or v is None:
                continue
            if isinstance(v, dict):
                normalized_badges[key] = v
            else:
                normalized_badges[key] = str(v).strip()
        config["badge_colors"] = normalized_badges

    return config


def _connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    return conn


def _parse_shizi_number(ruling_no: str) -> int | None:
    m = re.search(r"(\d+)", str(ruling_no or ""))
    return int(m.group(1)) if m else None


@asynccontextmanager
async def lifespan(_: FastAPI):
    if hasattr(db, "init_db"):
        db.init_db()
    start_scheduler()
    try:
        yield
    finally:
        stop_scheduler()


app = FastAPI(title="台灣法學檢索系統", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/health")
def health() -> dict[str, Any]:
    cfg = load_category_config()
    return {
        "status": "ok",
        "db": str(DB_PATH),
        "categories_path": str(CATEGORIES_PATH),
        "categories_count": len(cfg.get("main_categories", [])),
        "schedule": SCHEDULE_INFO,
        "ai_enabled": _analyze_case is not None,
        "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    cfg = load_category_config()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "schedule_info": SCHEDULE_INFO,
            "six_codes_categories": cfg.get("main_categories", []),
        },
    )


@app.get("/api/categories")
def api_categories() -> dict[str, Any]:
    return load_category_config()


@app.get("/api/statutes")
def api_statutes(
    category: str = Query("全部"),
    subcategory: str = Query(""),
    law_name: str = Query(""),
    q: str = Query(""),
    limit: int = Query(2000, ge=1, le=5000),
) -> dict[str, Any]:
    cfg = load_category_config()
    tree: dict[str, list[str]] = cfg.get("category_tree") or {}
    sub_laws: dict[str, list[str]] = cfg.get("subcategory_laws") or {}

    sql = "SELECT id, category, law_name, article_no, content, updated_at FROM statutes WHERE 1=1"
    params: list[Any] = []

    cat = (category or "全部").strip()
    sub = (subcategory or "").strip()
    target_law = (law_name or "").strip()
    keyword = (q or "").strip()

    if cat and cat != "全部":
        if cat in tree:
            candidates = [sub] if sub else list(tree[cat])
            clauses: list[str] = ["category = ?"]
            params.append(cat)
            for item_sub in candidates:
                clean = item_sub.split("（", 1)[0].strip()
                clauses.append("category LIKE ?")
                params.append(f"{cat}%{item_sub}%")
                clauses.append("law_name = ?")
                params.append(item_sub)
                if clean and clean != item_sub:
                    clauses.append("law_name LIKE ?")
                    params.append(f"%{clean}%")
            sql += " AND (" + " OR ".join(clauses) + ")"
        else:
            clauses = ["category = ?", "category LIKE ?"]
            params.extend([cat, f"{cat}/%"])
            if cat in sub_laws and sub_laws[cat]:
                placeholders = ",".join("?" for _ in sub_laws[cat])
                clauses.append(f"law_name IN ({placeholders})")
                params.extend(sub_laws[cat])
            sql += " AND (" + " OR ".join(clauses) + ")"

    if target_law:
        clean_law = target_law.split("（", 1)[0].strip()
        if clean_law and clean_law != target_law:
            sql += " AND (law_name = ? OR law_name LIKE ?)"
            params.extend([target_law, f"%{clean_law}%"])
        else:
            sql += " AND law_name = ?"
            params.append(target_law)

    if keyword:
        like = f"%{keyword}%"
        sql += " AND (law_name LIKE ? OR article_no LIKE ? OR content LIKE ?)"
        params.extend([like, like, like])

    sql += " ORDER BY id ASC"

    conn = _connect_db()
    try:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()

    rows.sort(key=_article_sort_key)
    rows = rows[:limit]

    return {"count": len(rows), "results": rows}


@app.get("/api/rulings")
def api_rulings(
    ruling_type: str = Query("憲判字"),
    group: str = Query("全部"),
    q: str = Query(""),
    limit: int = Query(1000, ge=1, le=5000),
) -> dict[str, Any]:
    rt = (ruling_type or "憲判字").strip()
    grp = (group or "全部").strip()
    keyword = (q or "").strip()

    sql = """
        SELECT id, ruling_type, ruling_no, year_or_group, title,
               holding, reasoning, ruling_date, updated_at
        FROM rulings
        WHERE ruling_type = ?
    """
    params: list[Any] = [rt]

    if rt == "憲判字" and grp and grp != "全部":
        sql += " AND (year_or_group = ? OR ruling_no LIKE ?)"
        params.extend([grp, f"{grp}%"])
    elif rt == "大法官釋字" and grp and grp != "全部" and grp not in SHIZI_RANGES:
        sql += " AND year_or_group = ?"
        params.append(grp)

    if keyword:
        like = f"%{keyword}%"
        sql += " AND (ruling_no LIKE ? OR title LIKE ? OR holding LIKE ? OR reasoning LIKE ?)"
        params.extend([like, like, like, like])

    sql += " ORDER BY id DESC"

    conn = _connect_db()
    try:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()

    if rt == "大法官釋字" and grp in SHIZI_RANGES:
        lo, hi = SHIZI_RANGES[grp]
        filtered: list[dict[str, Any]] = []
        for r in rows:
            num = _parse_shizi_number(r.get("ruling_no", ""))
            if num is not None and lo <= num <= hi:
                filtered.append(r)
        filtered.sort(
            key=lambda r: (
                _parse_shizi_number(r.get("ruling_no", "")) or 0,
                int(r.get("id") or 0),
            ),
            reverse=True,
        )
        rows = filtered

    total = len(rows)
    rows = rows[:limit]
    return {"count": len(rows), "total": total, "results": rows}


@app.post("/api/case-analyze")
def api_case_analyze(payload: CaseAnalyzeRequest) -> dict[str, Any]:
    q = (payload.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="請輸入案件事實或問題")
    if _analyze_case is None:
        raise HTTPException(
            status_code=503,
            detail="尚未載入 ai_analyzer.py，請先建立該模組並設定 GEMINI_API_KEY",
        )
    try:
        return _analyze_case(
            facts_or_question=q,
            focus_area=(payload.focus_area or "綜合").strip(),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("案件分析失敗")
        raise HTTPException(status_code=502, detail=f"AI 分析服務異常：{exc}") from exc


@app.get("/api/items")
def api_items(
    q: str = Query(""),
    category: str = Query("全部"),
) -> dict[str, Any]:
    sql = "SELECT id, title, category, content, created_at, updated_at FROM items WHERE 1=1"
    params: list[Any] = []

    cat = (category or "全部").strip()
    keyword = (q or "").strip()

    if cat and cat != "全部":
        sql += " AND category = ?"
        params.append(cat)

    if keyword:
        like = f"%{keyword}%"
        sql += " AND (title LIKE ? OR content LIKE ?)"
        params.extend([like, like])

    sql += " ORDER BY id DESC"

    conn = _connect_db()
    try:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()

    return {"count": len(rows), "results": rows}


@app.post("/api/items")
def api_create_item(payload: ItemCreate) -> JSONResponse:
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="標題不可為空")

    conn = _connect_db()
    try:
        cur = conn.execute(
            """
            INSERT INTO items (title, category, content, created_at, updated_at)
            VALUES (?, ?, ?, datetime('now', 'localtime'), datetime('now', 'localtime'))
            """,
            (title, payload.category.strip() or "一般", payload.content or ""),
        )
        conn.commit()
        new_id = cur.lastrowid
    finally:
        conn.close()

    return JSONResponse(status_code=201, content={"id": new_id, "ok": True})


@app.post("/api/items/form")
def api_create_item_form(
    title: str = Form(...),
    category: str = Form("一般"),
    content: str = Form(""),
) -> JSONResponse:
    return api_create_item(ItemCreate(title=title, category=category, content=content))


@app.delete("/api/items/{item_id}")
def api_delete_item(item_id: int) -> dict[str, Any]:
    conn = _connect_db()
    try:
        cur = conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        conn.commit()
        deleted = cur.rowcount
    finally:
        conn.close()

    if deleted == 0:
        raise HTTPException(status_code=404, detail="找不到該筆資料")
    return {"deleted": True, "id": item_id}


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
