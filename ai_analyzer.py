from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "legal_hub.db"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

CONCEPT_SYNONYMS: dict[str, list[str]] = {
    "竊盜": ["竊盜", "侵占", "財產", "所有權", "占有"],
    "古董車": ["動產", "所有權", "占有", "返還", "善意"],
    "返還": ["返還", "所有物返還", "回復", "占有"],
    "善意受讓": ["善意", "受讓", "動產", "交易安全"],
    "損害賠償": ["損害賠償", "侵權", "故意", "過失", "不法侵害"],
    "不當得利": ["不當得利", "無法律上原因", "返還利益"],
    "裁罰": ["處罰", "罰鍰", "行政罰", "比例原則", "明確性"],
    "一行為不二罰": ["一行為", "處罰", "重複", "罰鍰"],
}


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


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int, min_val: int = 0) -> int:
    raw = os.getenv(key, "").strip()
    if not raw:
        return default
    try:
        return max(min_val, int(raw))
    except ValueError:
        return default


def _parse_fallback_models() -> list[str]:
    raw = os.getenv("GEMINI_FALLBACK_MODELS", "")
    models: list[str] = []
    for part in raw.split(","):
        m = part.strip()
        if m and m not in models:
            models.append(m)
    return models


def ensure_learning_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA busy_timeout = 30000;

        CREATE TABLE IF NOT EXISTS query_term_links (
            term TEXT NOT NULL,
            target_type TEXT NOT NULL,
            target_id INTEGER NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 1,
            feedback_score INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
            PRIMARY KEY (term, target_type, target_id)
        );

        CREATE TABLE IF NOT EXISTS analysis_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT NOT NULL,
            focus_area TEXT NOT NULL DEFAULT '綜合',
            keywords_json TEXT NOT NULL,
            statute_ids_json TEXT NOT NULL,
            ruling_ids_json TEXT NOT NULL,
            helpful INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
        );
        """
    )


def _extract_article_refs(text: str) -> list[str]:
    refs: list[str] = []
    for m in re.finditer(r"第\s*(\d+(?:之\d+)?)\s*條", text):
        label = f"第{m.group(1)}條"
        if label not in refs:
            refs.append(label)
    return refs


def _extract_ruling_refs(text: str) -> list[str]:
    refs: list[str] = []
    for m in re.finditer(r"(?:釋字|憲判字)\s*(?:第)?\s*(\d+)", text):
        num = m.group(1)
        if num not in refs:
            refs.append(num)
    return refs


def _extract_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[\u4e00-\u9fff]{2,6}|\d+", text)
    stop = {
        "請問", "如果", "是否", "如何", "案件", "事實", "問題",
        "構成", "可以", "有沒有", "以及", "相關", "規定", "處理",
    }
    expanded: list[str] = []

    def add(tok: str) -> None:
        t = tok.strip()
        if t and t not in stop and t not in expanded:
            expanded.append(t)

    for tok in tokens:
        add(tok)
        for concept, syns in CONCEPT_SYNONYMS.items():
            if concept in tok or tok in concept:
                for s in syns:
                    add(s)
    return expanded[:14]


def _score_row(text_blob: str, terms: list[str]) -> int:
    score = 0
    for t in terms:
        if t and t in text_blob:
            score += 2 if len(t) >= 3 else 1
    return score


def get_learned_boosts(
    conn: sqlite3.Connection,
    terms: list[str],
    target_type: str,
    cap: int = 15,
    min_hits: int = 1,
) -> dict[int, int]:
    if not terms:
        return {}
    placeholders = ",".join("?" for _ in terms)
    rows = conn.execute(
        f"""
        SELECT
            target_id,
            SUM(hit_count) AS hits,
            SUM(hit_count + feedback_score * 3) AS weight
        FROM query_term_links
        WHERE target_type = ? AND term IN ({placeholders})
        GROUP BY target_id
        """,
        [target_type, *terms],
    ).fetchall()
    boosts: dict[int, int] = {}
    for r in rows:
        hits = int(r["hits"] or 0)
        raw_weight = int(r["weight"] or 0)
        if hits < min_hits and raw_weight > 0:
            continue
        boosts[int(r["target_id"])] = max(-5, min(cap, raw_weight // 2))
    return boosts


def record_learning_run(
    query: str,
    focus_area: str,
    keywords: list[str],
    statutes: list[dict[str, Any]],
    rulings: list[dict[str, Any]],
    db_path: Path = DB_PATH,
    auto_link_terms: bool | None = None,
) -> int:
    s_ids = [int(s["id"]) for s in statutes if s.get("id") is not None]
    r_ids = [int(r["id"]) for r in rulings if r.get("id") is not None]
    if not s_ids and not r_ids:
        return 0

    if auto_link_terms is None:
        auto_link_terms = _env_bool("ENABLE_AUTO_TERM_LEARNING", True)

    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        ensure_learning_tables(conn)
        cur = conn.execute(
            """
            INSERT INTO analysis_logs
                (query, focus_area, keywords_json, statute_ids_json, ruling_ids_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                query,
                focus_area,
                json.dumps(keywords, ensure_ascii=False),
                json.dumps(s_ids),
                json.dumps(r_ids),
            ),
        )
        log_id = int(cur.lastrowid or 0)

        if auto_link_terms:
            for term in keywords[:8]:
                for sid in s_ids[:3]:
                    conn.execute(
                        """
                        INSERT INTO query_term_links (term, target_type, target_id, hit_count)
                        VALUES (?, 'statute', ?, 1)
                        ON CONFLICT(term, target_type, target_id) DO UPDATE SET
                            hit_count = hit_count + 1,
                            updated_at = datetime('now', 'localtime')
                        """,
                        (term, sid),
                    )
                for rid in r_ids[:3]:
                    conn.execute(
                        """
                        INSERT INTO query_term_links (term, target_type, target_id, hit_count)
                        VALUES (?, 'ruling', ?, 1)
                        ON CONFLICT(term, target_type, target_id) DO UPDATE SET
                            hit_count = hit_count + 1,
                            updated_at = datetime('now', 'localtime')
                        """,
                        (term, rid),
                    )
        conn.commit()
        return log_id
    finally:
        conn.close()


def apply_analysis_feedback(
    log_id: int,
    helpful: bool,
    db_path: Path = DB_PATH,
) -> bool:
    delta = 3 if helpful else -2
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        ensure_learning_tables(conn)
        row = conn.execute(
            "SELECT keywords_json, statute_ids_json, ruling_ids_json FROM analysis_logs WHERE id = ?",
            (log_id,),
        ).fetchone()
        if not row:
            return False

        keywords = json.loads(row[0] or "[]")
        s_ids = json.loads(row[1] or "[]")
        r_ids = json.loads(row[2] or "[]")

        conn.execute(
            "UPDATE analysis_logs SET helpful = ? WHERE id = ?",
            (1 if helpful else -1, log_id),
        )
        for term in keywords[:8]:
            for sid in s_ids:
                conn.execute(
                    """
                    INSERT INTO query_term_links (term, target_type, target_id, hit_count, feedback_score)
                    VALUES (?, 'statute', ?, 1, ?)
                    ON CONFLICT(term, target_type, target_id) DO UPDATE SET
                        feedback_score = feedback_score + excluded.feedback_score,
                        updated_at = datetime('now', 'localtime')
                    """,
                    (term, int(sid), delta),
                )
            for rid in r_ids:
                conn.execute(
                    """
                    INSERT INTO query_term_links (term, target_type, target_id, hit_count, feedback_score)
                    VALUES (?, 'ruling', ?, 1, ?)
                    ON CONFLICT(term, target_type, target_id) DO UPDATE SET
                        feedback_score = feedback_score + excluded.feedback_score,
                        updated_at = datetime('now', 'localtime')
                    """,
                    (term, int(rid), delta),
                )
        conn.commit()
        return True
    finally:
        conn.close()


def retrieve_legal_context(
    query: str,
    db_path: Path = DB_PATH,
    max_statutes: int = 6,
    max_rulings: int = 6,
) -> dict[str, Any]:
    article_refs = _extract_article_refs(query)
    ruling_refs = _extract_ruling_refs(query)
    keywords = _extract_keywords(query)
    min_hits = _env_int("LEARNED_BOOST_MIN_HITS", 1, min_val=0)
    boost_cap = _env_int("LEARNED_BOOST_CAP", 15, min_val=1)

    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row

    statute_map: dict[int, dict[str, Any]] = {}
    ruling_map: dict[int, dict[str, Any]] = {}

    try:
        ensure_learning_tables(conn)
        learned_statute_boosts = get_learned_boosts(
            conn, keywords[:8], "statute", cap=boost_cap, min_hits=min_hits
        )
        learned_ruling_boosts = get_learned_boosts(
            conn, keywords[:8], "ruling", cap=boost_cap, min_hits=min_hits
        )

        if article_refs:
            placeholders = ",".join("?" for _ in article_refs)
            rows = conn.execute(
                f"""
                SELECT id, category, law_name, article_no, content
                FROM statutes
                WHERE article_no IN ({placeholders})
                LIMIT 40
                """,
                article_refs,
            ).fetchall()
            for r in rows:
                d = dict(r)
                d["_boost"] = 10
                statute_map[int(d["id"])] = d

        if keywords:
            clauses: list[str] = []
            params: list[Any] = []
            for kw in keywords[:8]:
                like = f"%{kw}%"
                clauses.append("(law_name LIKE ? OR article_no LIKE ? OR content LIKE ?)")
                params.extend([like, like, like])
            rows = conn.execute(
                f"""
                SELECT id, category, law_name, article_no, content
                FROM statutes
                WHERE {' OR '.join(clauses)}
                LIMIT 120
                """,
                params,
            ).fetchall()
            for r in rows:
                rid = int(r["id"])
                if rid not in statute_map:
                    d = dict(r)
                    d["_boost"] = 0
                    statute_map[rid] = d

        scored_statutes: list[tuple[int, dict[str, Any]]] = []
        for d in statute_map.values():
            rid = int(d["id"])
            blob = f"{d.get('law_name', '')} {d.get('article_no', '')} {d.get('content', '')}"
            score = (
                d.get("_boost", 0)
                + _score_row(blob, keywords)
                + learned_statute_boosts.get(rid, 0)
            )
            scored_statutes.append((score, d))
        scored_statutes.sort(key=lambda x: (x[0], int(x[1]["id"])), reverse=True)

        statutes: list[dict[str, Any]] = []
        for _, d in scored_statutes[:max_statutes]:
            statutes.append(
                {
                    "id": d["id"],
                    "category": d["category"],
                    "law_name": d["law_name"],
                    "article_no": d["article_no"],
                    "snippet": str(d.get("content") or "")[:500],
                }
            )

        if ruling_refs:
            r_clauses = []
            r_params: list[Any] = []
            for num in ruling_refs:
                r_clauses.append("ruling_no LIKE ?")
                r_params.append(f"%{num}%")
            rows = conn.execute(
                f"""
                SELECT id, ruling_type, ruling_no, title, ruling_date, holding, reasoning
                FROM rulings
                WHERE {' OR '.join(r_clauses)}
                LIMIT 30
                """,
                r_params,
            ).fetchall()
            for r in rows:
                d = dict(r)
                d["_boost"] = 10
                ruling_map[int(d["id"])] = d

        if keywords:
            r_clauses = []
            r_params = []
            for kw in keywords[:8]:
                like = f"%{kw}%"
                r_clauses.append(
                    "(ruling_no LIKE ? OR title LIKE ? OR holding LIKE ? OR reasoning LIKE ?)"
                )
                r_params.extend([like, like, like, like])
            rows = conn.execute(
                f"""
                SELECT id, ruling_type, ruling_no, title, ruling_date, holding, reasoning
                FROM rulings
                WHERE {' OR '.join(r_clauses)}
                ORDER BY id DESC
                LIMIT 120
                """,
                r_params,
            ).fetchall()
            for r in rows:
                rid = int(r["id"])
                if rid not in ruling_map:
                    d = dict(r)
                    d["_boost"] = 0
                    ruling_map[rid] = d

        scored_rulings: list[tuple[int, dict[str, Any]]] = []
        for d in ruling_map.values():
            rid = int(d["id"])
            blob = (
                f"{d.get('ruling_no', '')} {d.get('title', '')} "
                f"{d.get('holding', '')} {d.get('reasoning', '')}"
            )
            score = (
                d.get("_boost", 0)
                + _score_row(blob, keywords)
                + learned_ruling_boosts.get(rid, 0)
            )
            scored_rulings.append((score, d))
        scored_rulings.sort(key=lambda x: (x[0], int(x[1]["id"])), reverse=True)

        rulings: list[dict[str, Any]] = []
        for _, d in scored_rulings[:max_rulings]:
            base_text = d.get("holding") or d.get("reasoning") or ""
            rulings.append(
                {
                    "id": d["id"],
                    "ruling_type": d["ruling_type"],
                    "ruling_no": d["ruling_no"],
                    "title": d["title"],
                    "ruling_date": d["ruling_date"],
                    "holding_snippet": str(base_text)[:600],
                }
            )
    finally:
        conn.close()

    return {
        "statutes": statutes,
        "rulings": rulings,
        "keywords": keywords[:8],
    }


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "503",
            "UNAVAILABLE",
            "429",
            "RESOURCE_EXHAUSTED",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "INTERNAL",
        )
    )


def _generate_with_retry_and_fallback(
    client: genai.Client,
    primary_model: str,
    contents: str,
    config: types.GenerateContentConfig,
    fallback_models: list[str] | None = None,
    max_retries: int = 3,
) -> tuple[types.GenerateContentResponse, str]:
    candidates = [primary_model]
    for m in fallback_models or []:
        cleaned = m.strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)

    last_err: Exception | None = None
    for model_id in candidates:
        for attempt in range(max_retries):
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=config,
                )
                return resp, model_id
            except Exception as exc:
                last_err = exc
                if not _is_transient_error(exc) or attempt == max_retries - 1:
                    break
                time.sleep(min(8.0, 1.5 * (2**attempt)))

    raise RuntimeError(f"AI 分析服務異常：{last_err}") from last_err


def _generate_natural_verified_analysis(
    client: genai.Client,
    model_name: str,
    facts_or_question: str,
    focus_area: str,
    evidence_text: str,
    enable_web_search: bool = True,
    fallback_models: list[str] | None = None,
) -> tuple[str, str, bool]:
    max_retries = _env_int("GEMINI_MAX_RETRIES", 3, min_val=1)

    # 1. 自然起草並標出待核對爭點（不掛聯網工具，降低尖峰 503 機率）
    draft_resp, draft_model = _generate_with_retry_and_fallback(
        client=client,
        primary_model=model_name,
        contents=(
            f"領域偏好：{focus_area}\n"
            f"案件事實或問題：\n{facts_or_question.strip()}\n\n"
            "請先用自然、像法學研究員對談的語氣寫出初步分析，"
            "並順手列出你認為還需要跟資料庫或最新法規／裁判核對的爭點。"
        ),
        config=types.GenerateContentConfig(temperature=0.45),
        fallback_models=fallback_models,
        max_retries=max_retries,
    )
    draft_text = (draft_resp.text or "").strip()

    # 2. 對照本機資料庫與 Google Search 網路資訊後定稿
    verify_system = (
        "你是台灣法學分析助理。請將【初步草稿】與【資料庫檢索】及網路查證結果交叉對照後，"
        "輸出自然、流暢且嚴謹的繁體中文分析，不必硬套僵硬的制式模板。"
        "規則：1. 優先以資料庫條文與最新公開法規／裁判為準；若草稿與證據有出入，直接修正並自然說明。"
        "2. 資料庫與網路都未確認的細節，明確標示需另行查證，不捏造字號或條號。"
        "3. 結尾附上簡短免責聲明：本分析僅供法學研究參考，不構成正式法律意見。"
    )
    verify_prompt = (
        f"案件事實或問題：\n{facts_or_question.strip()}\n\n"
        f"【初步草稿】\n{draft_text}\n\n"
        f"{evidence_text}\n\n"
        "請完成交叉比對並給出最終回答。"
    )

    web_used = False
    if enable_web_search:
        try:
            final_resp, used_model = _generate_with_retry_and_fallback(
                client=client,
                primary_model=draft_model,
                contents=verify_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=verify_system,
                    temperature=0.2,
                    tools=[{"google_search": {}}],
                ),
                fallback_models=fallback_models,
                max_retries=max_retries,
            )
            web_used = True
            text = (final_resp.text or draft_text).strip()
            return text, used_model, web_used
        except Exception:
            # 聯網工具不支援或持續過載時，自動退回純資料庫交叉對照
            pass

    final_resp, used_model = _generate_with_retry_and_fallback(
        client=client,
        primary_model=draft_model,
        contents=verify_prompt,
        config=types.GenerateContentConfig(
            system_instruction=verify_system,
            temperature=0.2,
        ),
        fallback_models=fallback_models,
        max_retries=max_retries,
    )
    text = (final_resp.text or draft_text).strip()
    return text, used_model, web_used


def analyze_case(
    facts_or_question: str,
    focus_area: str = "綜合",
    model_name: str | None = None,
    enable_web_search: bool | None = None,
) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("尚未設定環境變數 GEMINI_API_KEY")

    resolved_model = (
        (model_name or "").strip()
        or os.getenv("GEMINI_MODEL", "").strip()
        or DEFAULT_MODEL
    )
    fallback_models = _parse_fallback_models()

    if enable_web_search is None:
        resolved_web = _env_bool("ENABLE_WEB_SEARCH", True)
    else:
        resolved_web = bool(enable_web_search)

    ctx = retrieve_legal_context(facts_or_question)

    evidence_lines: list[str] = ["【資料庫檢索：法規條文】"]
    if ctx["statutes"]:
        for s in ctx["statutes"]:
            evidence_lines.append(
                f"- [{s['law_name']} {s['article_no']}] {s['snippet']}"
            )
    else:
        evidence_lines.append("- （本機資料庫未檢索到相符法條）")

    evidence_lines.append("\n【資料庫檢索：憲判字／大法官釋字】")
    if ctx["rulings"]:
        for r in ctx["rulings"]:
            title = r.get("title") or r.get("ruling_no")
            evidence_lines.append(
                f"- [{r['ruling_type']} {r['ruling_no']}｜{title}｜{r.get('ruling_date') or ''}] {r['holding_snippet']}"
            )
    else:
        evidence_lines.append("- （本機資料庫未檢索到相符解釋或判決）")

    evidence_text = "\n".join(evidence_lines)

    client = genai.Client(api_key=api_key)
    analysis_text, used_model, web_used = _generate_natural_verified_analysis(
        client=client,
        model_name=resolved_model,
        facts_or_question=facts_or_question,
        focus_area=focus_area,
        evidence_text=evidence_text,
        enable_web_search=resolved_web,
        fallback_models=fallback_models,
    )

    log_id = record_learning_run(
        query=facts_or_question.strip(),
        focus_area=focus_area,
        keywords=ctx["keywords"],
        statutes=ctx["statutes"],
        rulings=ctx["rulings"],
    )

    return {
        "log_id": log_id,
        "analysis": analysis_text,
        "model": used_model,
        "web_search": web_used,
        "keywords": ctx["keywords"],
        "sources": {
            "statutes": ctx["statutes"],
            "rulings": ctx["rulings"],
        },
    }