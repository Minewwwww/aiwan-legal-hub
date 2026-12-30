from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import threading
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

BASE_DIR = Path(__file__).resolve().parent
LAW_TARGETS_PATH = BASE_DIR / "static" / "law_targets.json"
TIMEZONE_NAME = "Asia/Taipei"
SCHEDULE_INFO = f"每日 00:00（{TIMEZONE_NAME}）自動背景同步"

logger = logging.getLogger("legal_hub.scheduler")

DEFAULT_LAW_TARGETS: list[tuple[str, str, str]] = [
    ("憲法", "中華民國憲法", "A0000001"),
    ("民法", "民法", "B0000001"),
    ("刑法", "中華民國刑法", "C0000001"),
    ("刑事訴訟法", "刑事訴訟法", "C0010001"),
    ("民事訴訟法", "民事訴訟法", "B0010001"),
]


def load_law_targets(path: Path = LAW_TARGETS_PATH) -> list[tuple[str, str, str]]:
    if not path.exists():
        logger.warning("找不到 %s，改用預設法規清單", path)
        return list(DEFAULT_LAW_TARGETS)

    try:
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except Exception as exc:
        logger.warning("讀取 law_targets.json 失敗，改用預設清單: %s", exc)
        return list(DEFAULT_LAW_TARGETS)

    if not isinstance(data, list):
        logger.warning(
            "law_targets.json 最外層應為 list，實際為 %s，改用預設清單",
            type(data).__name__,
        )
        return list(DEFAULT_LAW_TARGETS)

    targets: list[tuple[str, str, str]] = []
    seen_codes: set[str] = set()
    seen_names: set[str] = set()

    for row in data:
        if not isinstance(row, dict):
            continue
        if row.get("enabled", True) is False:
            continue

        category = str(row.get("category", "")).strip()
        law_name = str(row.get("law_name", "")).strip()
        law_code = str(row.get("law_code", "")).strip()

        if not (category and law_name):
            continue

        # 允許部分法規暫無 law_code，但避免重複法名或重複法碼
        dedup_key = law_code or law_name
        if dedup_key in seen_codes or law_name in seen_names:
            continue

        seen_codes.add(dedup_key)
        seen_names.add(law_name)
        targets.append((category, law_name, law_code))

    return targets or list(DEFAULT_LAW_TARGETS)


LAW_TARGETS: list[tuple[str, str, str]] = load_law_targets()


def _invoke_runner(
    runner: Any,
    runner_name: str,
    targets: list[tuple[str, str, str]],
) -> Any:
    if runner_name == "main":
        try:
            return runner(["all"])
        except TypeError:
            return runner()

    try:
        return runner(targets)
    except TypeError:
        return runner()


def run_daily_sync_job(targets: list[tuple[str, str, str]] | None = None) -> dict[str, Any]:
    active_targets = targets if targets is not None else load_law_targets()
    started_at = datetime.now(ZoneInfo(TIMEZONE_NAME)).isoformat()
    logger.info(
        "開始每日背景同步（%s），共 %d 部啟用法規",
        SCHEDULE_INFO,
        len(active_targets),
    )

    try:
        import manual_sync  # type: ignore
    except Exception as exc:
        logger.warning("找不到 manual_sync 模組，略過背景同步執行: %s", exc)
        return {
            "ok": False,
            "reason": "manual_sync_unavailable",
            "targets": len(active_targets),
            "started_at": started_at,
        }

    for runner_name in ("run_all_sync", "sync_all", "main"):
        runner = getattr(manual_sync, runner_name, None)
        if not callable(runner):
            continue
        try:
            result = _invoke_runner(runner, runner_name, active_targets)
            logger.info(
                "背景同步完成 (%s)，共 %d 部法規",
                runner_name,
                len(active_targets),
            )
            return {
                "ok": True,
                "runner": runner_name,
                "targets": len(active_targets),
                "started_at": started_at,
                "result": result,
            }
        except SystemExit as exc:
            code = exc.code if exc.code is not None else 0
            ok = code == 0
            logger.info("背景同步結束 (%s, exit=%s)", runner_name, code)
            return {
                "ok": ok,
                "runner": runner_name,
                "exit_code": code,
                "targets": len(active_targets),
                "started_at": started_at,
            }
        except Exception as exc:
            logger.exception("背景同步執行失敗 (%s): %s", runner_name, exc)
            return {
                "ok": False,
                "runner": runner_name,
                "error": str(exc),
                "targets": len(active_targets),
                "started_at": started_at,
            }

    logger.warning("manual_sync 沒有可呼叫的同步入口，僅載入 %d 筆目標", len(active_targets))
    return {
        "ok": False,
        "reason": "no_runner",
        "targets": len(active_targets),
        "started_at": started_at,
    }


def run_midnight_sync() -> dict[str, Any]:
    return run_daily_sync_job()


_scheduler: BackgroundScheduler | None = None
_scheduler_lock = threading.Lock()


def start_scheduler() -> BackgroundScheduler:
    global _scheduler
    with _scheduler_lock:
        if _scheduler is not None and _scheduler.running:
            return _scheduler

        tz = ZoneInfo(TIMEZONE_NAME)
        scheduler = BackgroundScheduler(timezone=tz)
        scheduler.add_job(
            run_midnight_sync,
            trigger=CronTrigger(hour=0, minute=0, timezone=tz),
            id="daily_legal_sync",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
        scheduler.start()
        _scheduler = scheduler
        logger.info("APScheduler 已啟動：%s", SCHEDULE_INFO)
        return scheduler


def stop_scheduler() -> None:
    global _scheduler
    with _scheduler_lock:
        if _scheduler is not None:
            if _scheduler.running:
                _scheduler.shutdown(wait=False)
            _scheduler = None
            logger.info("APScheduler 已停止")


def get_scheduler_status() -> dict[str, Any]:
    with _scheduler_lock:
        running = bool(_scheduler is not None and _scheduler.running)
        job = _scheduler.get_job("daily_legal_sync") if running and _scheduler is not None else None
        next_run = job.next_run_time.isoformat() if job and job.next_run_time else None

    current_targets = load_law_targets()
    return {
        "running": running,
        "schedule_info": SCHEDULE_INFO,
        "next_run_time": next_run,
        "targets_count": len(current_targets),
        "snapshot_targets_count": len(LAW_TARGETS),
    }