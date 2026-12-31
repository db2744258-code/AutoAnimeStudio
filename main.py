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
from media_fetcher import fetch_and_prepare_media, fetch_scene_character_media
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
    emit_ci_notice,
    ensure_workspace,
    get_gemini_api_key,
    get_logger,
    load_config,
)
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
            logger.info(
                "Daily upload limit already reached (%d/%d). Skipping cloud run cleanly.",
                today_count,
                max_per_day,
            )
            return {"video_path": None, "meta_path": None, "thumbnail_path": None, "youtube_url": None}
    fmt = video_format or config.get("video", {}).get("default_format", "shorts")
    if fmt not in config["video"]["formats"]:
        raise ValueError(f"Unsupported format '{fmt}'. Choose: {list(config['video']['formats'].keys())}")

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
        emit_ci_notice("[1/10] Parsing style guide")
        parse_style_guide(force_refresh=refresh_style)

    if _should_run("news"):
        logger.info("[2/10] Fetching latest anime news & fan feedback...")
        emit_ci_notice("[2/10] Fetching latest anime news")
        if topic_query:
            import requests as _rq
            from utils import CURRENT_NEWS_PATH as _CN, save_json as _sj, utc_now_iso as _un
            _q = topic_query.strip()
            _r = _rq.get("https://api.jikan.moe/v4/anime", params={"q": _q, "limit": 1, "order_by": "popularity"}, timeout=15)
            _data = (_r.json().get("data") or [{}])[0] if _r.status_code == 200 else {}
            _img = (_data.get("images", {}).get("jpg", {}).get("large_image_url") or _data.get("images", {}).get("jpg", {}).get("image_url") or "")
            _title = _data.get("title") or _q
            news_item = {
                "title": f"{_title} Big Update & Latest Hype",
                "url": _data.get("url") or f"https://myanimelist.net/search/all?q={_q.replace(' ', '+')}",
                "source": "MyAnimeList / Official Update",
                "published_at": _un(),
                "published_ts": 0.0,
                "summary": (_data.get("synopsis") or f"Latest major update and fan hype around {_title}.")[:600],
                "body_excerpt": (_data.get("synopsis") or "")[:1200],
                "image_urls": [_img] if _img else [],
                "score": 95.0,
                "fan_feedback": {"community_threads": [], "mal_context": {"title": _title, "score": _data.get("score"), "members": _data.get("members"), "studios": [st.get("name") for st in (_data.get("studios") or [])]}, "sentiment_summary": f"Massive hype among Indian anime fans for {_title}."},
                "anime_name": _title,
                "anime_match_tokens": [w.lower() for w in _q.split() if len(w) >= 3][:4],
                "fetched_at": _un(),
            }
            _sj(_CN, news_item)
        else:
            news_item = fetch_latest_news(override_url=news_url)
        emit_ci_notice(f"News selected: {str(news_item.get('title', ''))[:90]}")

    if _should_run("analytics"):
        logger.info("[3/10] Fetching YouTube channel analytics...")
        emit_ci_notice("[3/10] Fetching YouTube analytics")
        fetch_analytics()

    if _should_run("media"):
        logger.info("[4/10] Preparing copyright-safe anime clips & stills...")
        emit_ci_notice("[4/10] Preparing copyright-safe media")
        fetch_and_prepare_media(video_format=fmt)

    if _should_run("script"):
        logger.info("[5/10] Generating Hindi/Hinglish documentary script & plan...")
        emit_ci_notice("[5/10] Generating Hindi documentary script")
        plan_item = generate_script_plan(video_format=fmt)
        emit_ci_notice(f"Script ready: {str(plan_item.get('title', ''))[:90]} ({len(plan_item.get('scenes', []))} scenes)")

    if _should_run("voice"):
        logger.info("[6/10] Generating scene-by-scene Hindi voiceover (Gemini 3.8 TTS)...")
        emit_ci_notice("[6/10] Generating Gemini Hindi voiceover")
        vo_info = generate_voiceover()
        emit_ci_notice(f"Voiceover ready: {vo_info.get('total_duration_sec', 0):.1f}s")
        logger.info("[6.5/10] Fetching exact per-scene character/anime background photos...")
        try:
            matched = fetch_scene_character_media()
            emit_ci_notice(f"Scene visuals matched: {len(matched)} scenes")
        except Exception as _mexc:
            logger.warning("Per-scene visual match skipped: %s", _mexc)

    avatar_overlay: Optional[Path] = AVATAR_OVERLAY_PATH if AVATAR_OVERLAY_PATH.exists() else None
    if _should_run("avatar"):
        logger.info("[7/10] Animating lip-synced anime avatar overlay...")
        emit_ci_notice("[7/10] Animating lip-synced avatar")
        avatar_overlay = render_avatar_overlay(video_format=fmt)

    if _should_run("thumbnail"):
        logger.info("[8/10] Generating 1280x720 high-contrast thumbnail...")
        emit_ci_notice("[8/10] Generating thumbnail")
        thumb = generate_thumbnail()
        results["thumbnail_path"] = str(thumb)

    out_vid: Optional[Path] = None
    out_meta: Optional[Path] = None
    if _should_run("render"):
        logger.info("[9/10] Compositing final MP4 documentary video...")
        emit_ci_notice("[9/10] Rendering final MP4")
        out_vid, out_meta = render_final_video(
            avatar_overlay_path=avatar_overlay,
            video_format=fmt,
        )
        results["video_path"] = str(out_vid)
        results["meta_path"] = str(out_meta)

    if _should_run("upload") and not skip_upload:
        logger.info("[10/10] Uploading video + thumbnail to YouTube...")
        emit_ci_notice("[10/10] Uploading to YouTube")
        up = upload_video(video_path=out_vid, meta_path=out_meta, dry_run=dry_run)
        results["youtube_url"] = up.get("youtube_url")
        emit_ci_notice(f"Upload result: {up.get('youtube_url') or up.get('status')}")
    elif skip_upload:
        logger.info("[10/10] Upload skipped (--skip-upload). Final files remain in generated_videos/.")

    logger.info("Pipeline finished successfully: %s", results)
    emit_ci_notice(f"SUCCESS: {results}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="AutoAnimeStudio — Autonomous Hindi Anime News & Documentary YouTube Pipeline"
    )
    parser.add_argument("--format", choices=["shorts", "documentary"], default=None, help="Override video format from config.json")
    parser.add_argument("--skip-upload", action="store_true", help="Render locally without uploading to YouTube")
    parser.add_argument("--dry-run", action="store_true", help="Validate YouTube upload payload without publishing")
    parser.add_argument("--from-step", choices=STEP_ORDER, default="style", help="Resume pipeline from a specific stage")
    parser.add_argument("--news-url", default=None, help="Target a specific anime news article URL")
    parser.add_argument("--topic", default=None, help="Force a specific anime topic (e.g. Jujutsu Kaisen)")
    parser.add_argument("--refresh-style", action="store_true", help="Force re-parse of style_guide.pdf")
    parser.add_argument("--enforce-daily-limit", action="store_true", help="Exit cleanly if max_uploads_per_day is reached")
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
        emit_ci_notice(f"Pipeline aborted: {exc}", level="error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
