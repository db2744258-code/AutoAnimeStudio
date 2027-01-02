"""AutoAnimeStudio — Main Pipeline Orchestrator (`main.py`).

Runs the complete end-to-end Autonomous Hindi Anime News & Documentary YouTube
Automation pipeline in a single command:
  Style -> News + Fan Feedback -> Analytics -> Safe Media -> Hindi Script
  -> Gemini 3.8 Hindi Voiceover -> Avatar Lip-Sync Overlay -> Thumbnail
  -> Video Render (MP4 + metadata JSON) -> YouTube Upload (private by default)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from analytics_fetcher import fetch_analytics
from avatar_animator import render_avatar_overlay
from media_fetcher import fetch_and_prepare_media, fetch_scene_media_map
from news_fetcher import fetch_latest_news
from script_generator import generate_script_plan
from style_parser import parse_style_guide
from thumbnail_generator import generate_thumbnail
from utils import (
    AVATAR_DIR,
    AVATAR_OVERLAY_PATH,
    BASE_DIR,
    STYLE_GUIDE_PDF,
    check_ffmpeg_status,
    ensure_workspace,
    get_gemini_api_key,
    get_logger,
    load_config,
)
from video_qa import run_video_qa
from video_renderer import render_final_video
from voice_generator import generate_voiceover
from youtube_uploader import upload_video, uploads_today_count

logger = get_logger("main")

STEP_ORDER = [
    "style",
    "news",
    "analytics",
    "media",
    "script",
    "voice",
    "avatar",
    "render",
    "thumbnail",
    "upload",
]


def print_env_check() -> int:
    """Verify workspace directories, API key, OAuth2 JSON, avatar sprites, and FFmpeg."""
    ensure_workspace()
    config = load_config()
    ff = check_ffmpeg_status()
    api_key_ok = bool(get_gemini_api_key())
    client_secrets = BASE_DIR / config.get("youtube", {}).get("client_secrets_file", "client_secrets.json")
    idle_ok = (AVATAR_DIR / "idle.png").exists()
    talk_ok = (AVATAR_DIR / "talking.png").exists()

    print("=== AutoAnimeStudio Environment Check ===")
    print(f"Workspace     : {BASE_DIR}")
    print(f"FFmpeg        : {'OK — ' + str(ff['ffmpeg_version'] or ff['ffmpeg_path']) if ff['ffmpeg_found'] else 'MISSING'}")
    if not ff["ffmpeg_found"]:
        print(f"  Install (Windows): {ff['install_windows']}")
        print(f"  Install (Linux)  : {ff['install_linux']}")
    print(f"FFprobe       : {'OK' if ff['ffprobe_found'] else 'MISSING (optional fallback active)'}")
    print(f"GEMINI_API_KEY: {'SET' if api_key_ok else 'MISSING (add to .env)'}")
    print(f"style_guide.pdf: {'FOUND' if STYLE_GUIDE_PDF.exists() else 'OPTIONAL (default preset active)'}")
    print(f"client_secrets: {'FOUND' if client_secrets.exists() else 'MISSING (add for Analytics & Upload)'}")
    print(f"Avatar PNGs   : idle={'OK' if idle_ok else 'MISSING (placeholder auto-gen)'} | talking={'OK' if talk_ok else 'MISSING (placeholder auto-gen)'}")
    print(f"Privacy mode  : {config.get('youtube', {}).get('privacy_status', 'private')} (safe default)")
    print(f"Uploads today : {uploads_today_count()} / {config.get('youtube', {}).get('max_uploads_per_day', 5)}")
    return 0 if ff["ffmpeg_found"] else 1


def run_pipeline(
    video_format: Optional[str] = None,
    skip_upload: bool = False,
    dry_run: bool = False,
    from_step: str = "style",
    news_url: Optional[str] = None,
    refresh_style: bool = False,
    related_long_url: Optional[str] = None,
    enforce_daily_limit: bool = False,
    topic_query: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """Run AutoAnimeStudio pipeline end-to-end starting from `from_step`."""
    ensure_workspace()
    config = load_config()
    if enforce_daily_limit and not skip_upload and not dry_run:
        max_per_day = int(config.get("youtube", {}).get("max_uploads_per_day", 5))
        today_count = uploads_today_count()
        if today_count >= max_per_day:
            logger.info("Daily upload limit already reached (%d/%d). Skipping.", today_count, max_per_day)
            return {"video_path": None, "meta_path": None, "thumbnail_path": None, "youtube_url": None}
    fmt = video_format or config.get("video", {}).get("default_format", "shorts")
    if fmt == "both":
        # Generate & upload Long Documentary FIRST so the Short can link directly to it
        long_res = run_pipeline(
            video_format="documentary",
            skip_upload=skip_upload,
            dry_run=dry_run,
            from_step=from_step,
            news_url=news_url,
            refresh_style=refresh_style,
        )
        short_res = run_pipeline(
            video_format="shorts",
            skip_upload=skip_upload,
            dry_run=dry_run,
            from_step="media",
            news_url=news_url,
            refresh_style=False,
            related_long_url=long_res.get("youtube_url"),
        )
        return {
            "long_video_path": long_res.get("video_path"),
            "long_youtube_url": long_res.get("youtube_url"),
            "video_path": short_res.get("video_path"),
            "meta_path": short_res.get("meta_path"),
            "thumbnail_path": short_res.get("thumbnail_path"),
            "youtube_url": short_res.get("youtube_url"),
        }
    if fmt not in config["video"]["formats"]:
        raise ValueError(f"Unsupported format '{fmt}'. Choose: {list(config['video']['formats'].keys()) + ['both']}")

    if from_step not in STEP_ORDER:
        raise ValueError(f"Unknown --from-step '{from_step}'. Valid: {STEP_ORDER}")
    start_idx = STEP_ORDER.index(from_step)

    def _should_run(step: str) -> bool:
        return STEP_ORDER.index(step) >= start_idx

    logger.info("============================================================")
    logger.info("AutoAnimeStudio Pipeline Start | format=%s | from=%s", fmt, from_step)
    logger.info("============================================================")

    results: dict[str, Optional[str]] = {
        "video_path": None,
        "meta_path": None,
        "thumbnail_path": None,
        "youtube_url": None,
    }

    if _should_run("style"):
        logger.info("[1/10] Parsing style guide...")
        parse_style_guide(force_refresh=refresh_style)

    if _should_run("news"):
        logger.info("[2/10] Fetching latest anime news & fan feedback...")
        fetch_latest_news(override_url=news_url)

    if _should_run("analytics"):
        logger.info("[3/10] Fetching YouTube channel analytics...")
        fetch_analytics()

    if _should_run("media"):
        logger.info("[4/10] Preparing copyright-safe anime clips & stills...")
        fetch_and_prepare_media(video_format=fmt)

    if _should_run("script"):
        logger.info("[5/10] Generating Hindi/Hinglish documentary script & plan...")
        generate_script_plan(video_format=fmt, related_long_url=related_long_url)

    if _should_run("voice"):
        logger.info("[6/10] Generating scene-by-scene Hindi voiceover (Gemini 3.8 TTS + pronunciation pre-check)...")
        generate_voiceover()
        logger.info("[6.5/10] Fetching unique per-segment official clips & illustrations...")
        try:
            fetch_scene_media_map()
        except Exception as exc:
            if "ABORTED:" in str(exc):
                raise
            logger.warning("Per-segment web media mapping skipped: %s", exc)

    avatar_overlay: Optional[Path] = AVATAR_OVERLAY_PATH if AVATAR_OVERLAY_PATH.exists() else None
    if _should_run("avatar"):
        logger.info("[7/10] Animating lip-synced anime avatar overlay...")
        avatar_overlay = render_avatar_overlay(video_format=fmt)

    if _should_run("thumbnail"):
        if fmt == "shorts":
            logger.info("[8/10] Shorts format — skipping custom thumbnail generation.")
            results["thumbnail_path"] = None
        else:
            logger.info("[8/10] Generating 1280x720 PRO documentary thumbnail...")
            thumb = generate_thumbnail(video_format=fmt)
            results["thumbnail_path"] = str(thumb) if thumb else None

    out_vid: Optional[Path] = None
    out_meta: Optional[Path] = None
    if _should_run("render"):
        logger.info("[9/10] Compositing final MP4 documentary video...")
        out_vid, out_meta = render_final_video(
            avatar_overlay_path=avatar_overlay,
            video_format=fmt,
        )
        results["video_path"] = str(out_vid)
        results["meta_path"] = str(out_meta)

    if out_vid and out_vid.exists() and not skip_upload:
        logger.info("[9.5/10] Running Gemini Vision 5-frame Auto-QA Gate...")
        run_video_qa(out_vid, video_format=fmt, block_on_fail=not dry_run)

    if _should_run("upload") and not skip_upload:
        logger.info("[10/10] Uploading video + thumbnail to YouTube...")
        up = upload_video(video_path=out_vid, meta_path=out_meta, dry_run=dry_run)
        results["youtube_url"] = up.get("youtube_url")
    elif skip_upload:
        logger.info("[10/10] Upload skipped (--skip-upload). Final files remain in generated_videos/.")

    logger.info("Pipeline finished successfully: %s", results)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AutoAnimeStudio — Autonomous Hindi Anime News & Documentary YouTube Pipeline"
    )
    parser.add_argument("--format", choices=["shorts", "documentary", "both"], default=None, help="Override video format from config.json ('both' uploads Long + Shorts linked together)")
    parser.add_argument("--skip-upload", action="store_true", help="Render locally without uploading to YouTube")
    parser.add_argument("--dry-run", action="store_true", help="Validate YouTube upload payload without publishing")
    parser.add_argument("--from-step", choices=STEP_ORDER, default="style", help="Resume pipeline from a specific stage")
    parser.add_argument("--news-url", default=None, help="Target a specific anime news article URL")
    parser.add_argument("--refresh-style", action="store_true", help="Force re-parse of style_guide.pdf")
    parser.add_argument("--enforce-daily-limit", action="store_true", help="Exit cleanly if max_uploads_per_day is reached")
    parser.add_argument("--topic", default=None, help="Optional anime topic override")
    parser.add_argument("--check-env", action="store_true", help="Inspect FFmpeg, API key, OAuth2, and avatar setup")
    args = parser.parse_args()

    if args.check_env:
        return print_env_check()

    try:
        run_pipeline(
            video_format=args.format,
            skip_upload=args.skip_upload,
            dry_run=args.dry_run,
            from_step=args.from_step,
            news_url=args.news_url,
            refresh_style=args.refresh_style,
            enforce_daily_limit=args.enforce_daily_limit,
            topic_query=args.topic,
        )
        return 0
    except Exception as exc:
        logger.exception("Pipeline aborted: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
