"""Module 11: scheduler.py

Polls periodically for fresh anime news (configurable in `config.json`, default
every 90 minutes) and runs the full AutoAnimeStudio pipeline while strictly
enforcing `max_uploads_per_day` (default 5) to stay safely inside YouTube API
quotas. Supports clean SIGINT/SIGTERM shutdown and `--once` execution.
"""

from __future__ import annotations

import argparse
import signal
import time
from typing import Optional

import schedule  # type: ignore

from main import run_pipeline
from utils import ensure_workspace, get_logger, load_config
from youtube_uploader import uploads_today_count

logger = get_logger("scheduler")
_RUNNING = True


def _handle_stop(signum: int, _frame) -> None:
    global _RUNNING
    logger.info("Received signal %d — shutting down scheduler cleanly after current step.", signum)
    _RUNNING = False


def execute_scheduled_job(
    video_format: Optional[str] = None,
    skip_upload: bool = False,
    dry_run: bool = False,
) -> None:
    config = load_config()
    sched_cfg = config.get("scheduler", {})
    max_per_day = int(
        sched_cfg.get(
            "max_uploads_per_day",
            config.get("youtube", {}).get("max_uploads_per_day", 5),
        )
    )
    fmt = video_format or str(sched_cfg.get("default_format", config.get("video", {}).get("default_format", "shorts")))

    today_count = uploads_today_count()
    if not skip_upload and not dry_run and today_count >= max_per_day:
        logger.info(
            "Daily upload limit reached (%d/%d). Skipping cycle until tomorrow.",
            today_count,
            max_per_day,
        )
        return

    logger.info(
        "Starting scheduled anime news cycle [format=%s | uploads_today=%d/%d].",
        fmt,
        today_count,
        max_per_day,
    )
    try:
        run_pipeline(
            video_format=fmt,
            skip_upload=skip_upload,
            dry_run=dry_run,
        )
    except Exception as exc:
        logger.exception("Scheduled pipeline cycle failed: %s", exc)


def start_scheduler(
    video_format: Optional[str] = None,
    skip_upload: bool = False,
    dry_run: bool = False,
    once: bool = False,
) -> None:
    ensure_workspace()
    config = load_config()
    sched_cfg = config.get("scheduler", {})
    interval_min = max(15, int(sched_cfg.get("poll_interval_minutes", 90)))
    max_per_day = int(sched_cfg.get("max_uploads_per_day", 5))
    run_immediately = bool(sched_cfg.get("run_immediately_on_start", True))

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    logger.info(
        "AutoAnimeStudio Scheduler started | poll=%d min | max_uploads_per_day=%d | mode=%s",
        interval_min,
        max_per_day,
        "once" if once else "loop",
    )

    if once or run_immediately:
        execute_scheduled_job(video_format=video_format, skip_upload=skip_upload, dry_run=dry_run)
        if once:
            return

    schedule.every(interval_min).minutes.do(
        execute_scheduled_job,
        video_format=video_format,
        skip_upload=skip_upload,
        dry_run=dry_run,
    )

    while _RUNNING:
        schedule.run_pending()
        time.sleep(5)

    logger.info("Scheduler stopped cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoAnimeStudio periodic news scheduler")
    parser.add_argument("--format", choices=["shorts", "documentary"], default=None)
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--once", action="store_true", help="Run a single cycle and exit")
    args = parser.parse_args()
    start_scheduler(
        video_format=args.format,
        skip_upload=args.skip_upload,
        dry_run=args.dry_run,
        once=args.once,
    )
