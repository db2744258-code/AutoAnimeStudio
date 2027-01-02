"""Module 10: youtube_uploader.py

Uploads rendered MP4, SEO metadata (`title`, `description`, `tags`, `categoryId`,
`privacyStatus`, optional `publishAt`), and custom `thumbnail.jpg` to YouTube via
`google-api-python-client` with resumable chunked uploads, retry logic, progress
logging to `automation.log`, archival into `uploaded_videos/`, and duplicate
tracking in `history.json`.

Defaults to `privacyStatus: "private"` so every video can be checked for copyright
status and Hindi voice quality inside YouTube Studio before going public.
"""

from __future__ import annotations

import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from analytics_fetcher import get_youtube_credentials
from utils import (
    GENERATED_VIDEOS_DIR,
    HISTORY_PATH,
    THUMBNAIL_PATH,
    UPLOADED_VIDEOS_DIR,
    ensure_workspace,
    get_logger,
    load_config,
    load_json,
    save_json,
    slugify,
    utc_now_iso,
)

logger = get_logger("youtube_uploader")


def find_latest_render() -> tuple[Path, Path]:
    """Locate the most recently rendered .mp4 and its matching .json metadata in generated_videos/."""
    mp4s = sorted(
        GENERATED_VIDEOS_DIR.glob("*.mp4"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not mp4s:
        raise FileNotFoundError(f"No rendered .mp4 found in {GENERATED_VIDEOS_DIR}")
    vid = mp4s[0]
    meta = vid.with_suffix(".json")
    if not meta.exists():
        raise FileNotFoundError(f"Matching metadata file missing for {vid.name}: {meta}")
    return vid, meta


def _archive_bundle(video_path: Path, meta_path: Path, thumb_path: Optional[Path]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_dir = UPLOADED_VIDEOS_DIR / f"{stamp}_{slugify(video_path.stem)}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(video_path), str(dest_dir / video_path.name))
    shutil.move(str(meta_path), str(dest_dir / meta_path.name))
    if thumb_path and thumb_path.exists():
        shutil.copy2(str(thumb_path), str(dest_dir / thumb_path.name))
    voice_p = GENERATED_VIDEOS_DIR / "voiceover.wav"
    if voice_p.exists():
        shutil.copy2(str(voice_p), str(dest_dir / voice_p.name))
    return dest_dir


def _record_history(meta: dict[str, Any], video_id: str, archive_dir: Path) -> None:
    history = load_json(HISTORY_PATH, default={"covered_items": [], "uploads": []})
    now_iso = utc_now_iso()
    today_local = datetime.now().strftime("%Y-%m-%d")

    history.setdefault("covered_items", []).append(
        {
            "title": meta.get("source_news_title") or meta.get("title"),
            "url": meta.get("source_news_url", ""),
            "covered_at": now_iso,
            "video_id": video_id,
        }
    )
    history.setdefault("uploads", []).append(
        {
            "video_id": video_id,
            "youtube_url": f"https://youtu.be/{video_id}" if video_id != "DRY_RUN" else "DRY_RUN",
            "title": meta.get("title"),
            "format": meta.get("video_format"),
            "privacy_status": meta.get("privacyStatus"),
            "uploaded_at": now_iso,
            "local_date": today_local,
            "archive_dir": str(archive_dir),
        }
    )
    save_json(HISTORY_PATH, history)


def uploads_today_count() -> int:
    """Count uploads recorded in history.json for today's local date."""
    history = load_json(HISTORY_PATH, default={"uploads": []})
    today_local = datetime.now().strftime("%Y-%m-%d")
    return sum(
        1
        for u in (history.get("uploads") or [])
        if u.get("local_date") == today_local and u.get("video_id") != "DRY_RUN"
    )


def upload_video(
    video_path: Optional[Path] = None,
    meta_path: Optional[Path] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Upload rendered MP4 + metadata + thumbnail to YouTube and archive on success."""
    ensure_workspace()
    config = load_config()
    yt_cfg = config.get("youtube", {})

    if not video_path or not meta_path:
        video_path, meta_path = find_latest_render()
    meta = load_json(meta_path)
    thumb_path = Path(meta["thumbnail_path"]) if meta.get("thumbnail_path") else THUMBNAIL_PATH

    privacy = str(meta.get("privacyStatus") or yt_cfg.get("privacy_status", "private")).lower()
    if privacy not in ("private", "unlisted", "public"):
        privacy = "private"

    status_body: dict[str, Any] = {
        "privacyStatus": privacy,
        "selfDeclaredMadeForKids": bool(meta.get("madeForKids", False)),
    }
    publish_at = str(meta.get("publishAt") or yt_cfg.get("publish_at", "")).strip()
    if publish_at:
        # YouTube requires publishAt to be paired with privacyStatus='private'
        status_body["privacyStatus"] = "private"
        status_body["publishAt"] = publish_at

    import re as _re

    def _sanitize_yt_tags(raw: list[Any], cap_cost: int = 420, max_count: int = 18) -> list[str]:
        out: list[str] = []
        seen_t: set[str] = set()
        used = 0
        for t in raw:
            c = _re.sub(r"[^A-Za-z0-9\s\-]", "", str(t or ""))
            c = _re.sub(r"\s+", " ", c).strip(" -")
            if not c or len(c) < 2 or len(c) > 35:
                continue
            low = c.lower()
            if low in seen_t:
                continue
            cost = len(c) + (2 if " " in c else 0) + (1 if out else 0)
            if used + cost > cap_cost or len(out) >= max_count:
                continue
            seen_t.add(low)
            out.append(c)
            used += cost
        return out

    safe_tags = _sanitize_yt_tags(list(meta.get("tags") or []))
    body: dict[str, Any] = {
        "snippet": {
            "title": str(meta.get("title", "Anime News Update"))[:100],
            "description": str(meta.get("description", ""))[:4950],
            "tags": safe_tags,
            "categoryId": str(meta.get("categoryId") or yt_cfg.get("category_id", "24")),
            "defaultLanguage": str(meta.get("defaultLanguage") or yt_cfg.get("default_language", "hi")),
        },
        "status": status_body,
    }

    if dry_run:
        logger.info(
            "[DRY-RUN] Would upload %s | Title='%s' | Privacy=%s | Thumbnail=%s",
            video_path.name,
            body["snippet"]["title"],
            body["status"]["privacyStatus"],
            thumb_path.name if thumb_path.exists() else "none",
        )
        return {"video_id": "DRY_RUN", "status": "dry_run", "body": body}

    from googleapiclient.discovery import build  # type: ignore
    from googleapiclient.errors import HttpError  # type: ignore
    from googleapiclient.http import MediaFileUpload  # type: ignore

    creds = get_youtube_credentials(config)
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    media = MediaFileUpload(
        str(video_path),
        chunksize=4 * 1024 * 1024,
        resumable=True,
        mimetype="video/mp4",
    )
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    logger.info("Starting YouTube upload: '%s' (privacy=%s)...", body["snippet"]["title"], status_body["privacyStatus"])
    response = None
    retry = 0
    max_retries = 5
    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                logger.info("Upload progress: %d%%", pct)
        except HttpError as exc:
            err_txt = str(exc)
            if exc.resp.status == 400 and "invalidTags" in err_txt and retry < 2:
                retry += 1
                logger.warning("YouTube rejected tags (invalidTags) — retrying upload with safe minimal tags.")
                body["snippet"]["tags"] = ["anime news hindi", "anime updates", "Sugoivox Hindi"]
                request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
            elif exc.resp.status in (500, 502, 503, 504) and retry < max_retries:
                retry += 1
                wait = 2 ** retry
                logger.warning("Transient HTTP %s during upload — retrying in %ds (%d/%d).", exc.resp.status, wait, retry, max_retries)
                time.sleep(wait)
            else:
                raise
        except Exception as exc:
            if retry < max_retries:
                retry += 1
                wait = 2 ** retry
                logger.warning("Network error during upload (%s) — retrying in %ds (%d/%d).", exc, wait, retry, max_retries)
                time.sleep(wait)
            else:
                raise

    video_id = str(response.get("id", ""))
    logger.info("Upload complete! Video ID: %s -> https://youtu.be/%s", video_id, video_id)

    # Upload custom thumbnail (<2MB JPEG) ONLY for Long-Form / Documentary (skip for Shorts!)
    thumb_uploaded = False
    is_short_vid = str(meta.get("video_format", "")).lower() == "shorts"
    if is_short_vid:
        logger.info("Shorts format (%s) — skipping custom thumbnail upload.", video_id)
    elif thumb_path.exists() and thumb_path.stat().st_size <= 2 * 1024 * 1024:
        try:
            youtube.thumbnails().set(
                videoId=video_id,
                media_body=MediaFileUpload(str(thumb_path), mimetype="image/jpeg"),
            ).execute()
            thumb_uploaded = True
            logger.info("Custom documentary thumbnail uploaded for %s.", video_id)
        except Exception as exc:
            logger.warning(
                "Thumbnail upload failed for %s (%s). Note: unverified channels may ignore custom thumbnails.",
                video_id,
                exc,
            )

    archive_dir = _archive_bundle(video_path, meta_path, thumb_path if thumb_path.exists() else None)
    _record_history(meta, video_id, archive_dir)
    logger.info("Archived completed upload bundle to %s", archive_dir)

    return {
        "video_id": video_id,
        "youtube_url": f"https://youtu.be/{video_id}",
        "privacy_status": status_body["privacyStatus"],
        "thumbnail_uploaded": thumb_uploaded,
        "archive_dir": str(archive_dir),
    }


if __name__ == "__main__":
    res = upload_video()
    logger.info("Uploader result: %s", res)
