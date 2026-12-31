"""Module 4: media_fetcher.py

Gathers official promo stills/key visuals linked to `current_news.json` and/or
short snippets from `raw_clips/`. Automatically applies copyright-safe documentary
transformations using FFmpeg (plus stylized Pillow fallback backdrops when no
remote image or clip is reachable):
  - Max 2-4 second cuts
  - Completely muted original audio (-an)
  - Smooth Ken Burns zoom/pan
  - Slight crop (removes edge logos/watermarks)
  - Dark moody vignette / color grade / documentary border
  - "Source: Official Trailer" credit watermark

Saves all transformed assets to `temp_assets/prepared_media/` and writes
`temp_assets/media_manifest.json`.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from utils import (
    CURRENT_NEWS_PATH,
    MEDIA_MANIFEST_PATH,
    PREPARED_MEDIA_DIR,
    RAW_CLIPS_DIR,
    STYLE_CONFIG_PATH,
    ensure_workspace,
    find_display_font,
    get_logger,
    get_media_duration,
    hex_to_ffmpeg_color,
    hex_to_rgb,
    load_config,
    load_json,
    run_ffmpeg,
    save_json,
)

logger = get_logger("media_fetcher")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) AutoAnimeStudio/1.0 Safari/537.36"
)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", r"\:")
        .replace("'", r"\'")
        .replace("%", r"\%")
    )


def _escape_fontfile(path_str: str) -> str:
    # FFmpeg on Windows handles forward slashes cleanly with escaped drive colon
    return path_str.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _download_image(url: str, dest: Path, timeout: int = 15) -> bool:
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code != 200 or len(resp.content) < 8_000:
            return False
        ctype = resp.headers.get("Content-Type", "").lower()
        if "image" not in ctype and not any(url.lower().endswith(ext) for ext in IMAGE_EXTS):
            return False
        dest.write_bytes(resp.content)
        # Verify valid raster image & minimum usable dimensions
        with Image.open(dest) as img:
            w, h = img.size
            if w < 320 or h < 200:
                dest.unlink(missing_ok=True)
                return False
            img.convert("RGB").save(dest.with_suffix(".jpg"), "JPEG", quality=92)
        if dest.suffix.lower() != ".jpg":
            dest.unlink(missing_ok=True)
        return True
    except Exception as exc:
        logger.debug("Image download skipped (%s): %s", url, exc)
        dest.unlink(missing_ok=True)
        return False


def create_documentary_backdrop(
    out_path: Path,
    width: int,
    height: int,
    style: dict[str, Any],
    seed: int = 0,
    title_hint: str = "ANIME NEWS BRIEF",
) -> Path:
    """Create a dark moody anime news documentary card with halftone & speedlines."""
    palette = style.get("color_palette", {})
    c_top = hex_to_rgb(palette.get("bg_top", "#090B16"), (9, 11, 22))
    c_bot = hex_to_rgb(palette.get("bg_bottom", "#150D26"), (21, 13, 38))
    c_acc1 = hex_to_rgb(palette.get("accent_primary", "#FF2E54"), (255, 46, 84))
    c_acc2 = hex_to_rgb(palette.get("accent_secondary", "#FFC83D"), (255, 200, 61))

    img = Image.new("RGB", (width, height), c_top)
    draw = ImageDraw.Draw(img, "RGBA")

    # Vertical moody gradient
    for y in range(0, height, 4):
        t = y / max(1, height - 1)
        r = int(c_top[0] + (c_bot[0] - c_top[0]) * t)
        g = int(c_top[1] + (c_bot[1] - c_top[1]) * t)
        b = int(c_top[2] + (c_bot[2] - c_top[2]) * t)
        draw.rectangle([0, y, width, y + 4], fill=(r, g, b, 255))

    # Glowing radial accent halo
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    rng = random.Random(seed)
    cx = int(width * rng.uniform(0.32, 0.68))
    cy = int(height * rng.uniform(0.28, 0.56))
    rad = int(min(width, height) * 0.55)
    gd.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(*c_acc1, 70))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=90))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle halftone grid
    dot_step = max(22, width // 46)
    for y in range(0, height, dot_step):
        for x in range(0, width, dot_step):
            dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
            alpha = max(6, min(32, int(36 * (dist / max(width, height)))))
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 255, alpha))

    # Diagonal manga speedlines
    for _ in range(32):
        angle_offset = rng.randint(-width // 2, width)
        alpha = rng.randint(14, 42)
        lw = rng.randint(2, 6)
        col = c_acc1 if rng.random() > 0.35 else c_acc2
        draw.line(
            [(angle_offset, height), (angle_offset + int(width * 0.45), 0)],
            fill=(*col, alpha),
            width=lw,
        )

    # Documentary subtle framing border
    pad = max(24, width // 36)
    draw.rectangle([pad, pad, width - pad, height - pad], outline=(*c_acc1, 140), width=4)
    draw.rectangle([pad + 12, pad + 12, width - pad - 12, height - pad - 12], outline=(*c_acc2, 65), width=2)

    # Subtle watermark headline
    font_path = find_display_font()
    if font_path and title_hint:
        try:
            fnt = ImageFont.truetype(font_path, size=max(26, width // 26))
            draw.text((pad + 34, height // 2 - 20), title_hint[:34].upper(), font=fnt, fill=(255, 255, 255, 28))
        except Exception:
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path, "JPEG", quality=92)
    return out_path


def _transform_image_to_clip(
    image_path: Path,
    out_mp4: Path,
    width: int,
    height: int,
    fps: int,
    duration_sec: float,
    accent_hex: str,
    credit_text: str,
    direction_idx: int = 0,
) -> Path:
    """Apply copyright-safe Ken Burns zoom/pan, crop, dark grade, border & credit."""
    total_frames = max(1, int(round(duration_sec * fps)))
    # Slight pre-crop + zoompan inside oversized canvas so pan never hits black edges
    oversize_w = int(width * 1.18)
    oversize_h = int(height * 1.18)
    # Keep even dimensions for libx264
    oversize_w += oversize_w % 2
    oversize_h += oversize_h % 2

    mode = direction_idx % 4
    if mode == 0:  # Slow dramatic zoom-in
        z_expr = "min(zoom+0.0022,1.16)"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif mode == 1:  # Slow zoom-out
        z_expr = "if(lte(on,1),1.15,max(1.02,zoom-0.0020))"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif mode == 2:  # Left-to-right pan with gentle zoom
        z_expr = "1.12"
        x_expr = f"(iw-iw/zoom)*on/{total_frames}"
        y_expr = "ih/2-(ih/zoom/2)"
    else:  # Right-to-left pan with gentle zoom
        z_expr = "1.12"
        x_expr = f"(iw-iw/zoom)*(1-on/{total_frames})"
        y_expr = "ih/2-(ih/zoom/2)"

    border_col = hex_to_ffmpeg_color(accent_hex, 0.78)
    font_path = find_display_font()
    credit_filter = ""
    if font_path and credit_text:
        esc_font = _escape_fontfile(str(font_path))
        esc_txt = _escape_drawtext(credit_text)
        fsize = max(20, width // 54)
        credit_filter = (
            f",drawtext=fontfile='{esc_font}':text='{esc_txt}':"
            f"fontsize={fsize}:fontcolor=white@0.78:"
            f"box=1:boxcolor=black@0.48:boxborderw=8:"
            f"x=w-tw-34:y=34"
        )

    vf = (
        f"scale={oversize_w}:{oversize_h}:force_original_aspect_ratio=increase,"
        f"crop={oversize_w}:{oversize_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={width}x{height}:fps={fps},"
        f"eq=contrast=1.08:brightness=-0.04:saturation=1.12,"
        f"vignette=PI/4.5,"
        f"drawbox=x=16:y=16:w=iw-32:h=ih-32:color={border_col}:t=4"
        f"{credit_filter},"
        f"format=yuv420p"
    )

    run_ffmpeg(
        [
            "-loop", "1",
            "-i", str(image_path),
            "-vf", vf,
            "-t", f"{duration_sec:.3f}",
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        logger=logger,
    )
    return out_mp4


def _transform_video_snippet(
    src_video: Path,
    out_mp4: Path,
    start_sec: float,
    cut_sec: float,
    width: int,
    height: int,
    fps: int,
    accent_hex: str,
    credit_text: str,
) -> Path:
    """Extract a muted 2-4s copyright-safe anime snippet with slight crop, zoom, grade & credit."""
    # Slight 6% crop removes edge broadcaster bugs/letterboxing
    border_col = hex_to_ffmpeg_color(accent_hex, 0.80)
    font_path = find_display_font()
    credit_filter = ""
    if font_path and credit_text:
        esc_font = _escape_fontfile(str(font_path))
        esc_txt = _escape_drawtext(credit_text)
        fsize = max(20, width // 54)
        credit_filter = (
            f",drawtext=fontfile='{esc_font}':text='{esc_txt}':"
            f"fontsize={fsize}:fontcolor=white@0.82:"
            f"box=1:boxcolor=black@0.52:boxborderw=8:"
            f"x=w-tw-34:y=34"
        )

    vf = (
        f"crop=iw*0.92:ih*0.92:iw*0.04:ih*0.04,"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"eq=contrast=1.10:brightness=-0.03:saturation=1.14,"
        f"vignette=PI/4.2,"
        f"drawbox=x=16:y=16:w=iw-32:h=ih-32:color={border_col}:t=4"
        f"{credit_filter},"
        f"fps={fps},format=yuv420p"
    )

    run_ffmpeg(
        [
            "-ss", f"{max(0.0, start_sec):.3f}",
            "-i", str(src_video),
            "-t", f"{cut_sec:.3f}",
            "-an",  # Strictly mute original trailer audio for copyright safety
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        logger=logger,
    )
    return out_mp4


def _matches_current_anime(path: Path, raw_root: Path, tokens: list[str], min_match: int = 1) -> bool:
    """Return True if a raw_clips file or subfolder matches the current news anime."""
    if not tokens:
        return False
    import re as _re

    rel_str = str(path.relative_to(raw_root)).lower()
    norm = _re.sub(r"[^a-z0-9]+", " ", rel_str)
    # Require token hits in filename or anime subfolder name
    hits = sum(1 for tok in tokens if len(tok) >= 3 and tok in norm)
    return hits >= max(1, min_match)


def fetch_and_prepare_media(
    video_format: Optional[str] = None,
    news_path: Path = CURRENT_NEWS_PATH,
    output_manifest: Path = MEDIA_MANIFEST_PATH,
) -> dict[str, Any]:
    """Download promo visuals, cut ONLY matching anime raw clips, transform copyright-safe assets."""
    ensure_workspace()
    config = load_config()
    fmt_name = video_format or config.get("video", {}).get("default_format", "shorts")
    fmt_cfg = config["video"]["formats"][fmt_name]
    media_cfg = config.get("media", {})
    strict_topic = bool(media_cfg.get("strict_topic_media_only", True))
    min_token_match = int(media_cfg.get("min_token_match_for_raw_clips", 1))
    max_topic_images = int(media_cfg.get("max_topic_images", 10))

    width = int(fmt_cfg["width"])
    height = int(fmt_cfg["height"])
    fps = int(fmt_cfg.get("fps", 30))
    cut_min = float(fmt_cfg.get("clip_duration_min_sec", 2.0))
    cut_max = float(fmt_cfg.get("clip_duration_max_sec", 3.8))
    credit_text = config.get("channel", {}).get("source_credit_text", "Source: Official Trailer")
    style = load_json(STYLE_CONFIG_PATH, default={})
    accent_hex = (
        style.get("color_palette", {}).get("accent_primary")
        or config.get("aesthetic", {}).get("accent_primary", "#FF2E54")
    )

    # Clear previous prepared media files
    for old in PREPARED_MEDIA_DIR.glob("*"):
        if old.is_file():
            old.unlink(missing_ok=True)

    news = load_json(news_path, default={})
    title_hint = news.get("anime_name") or news.get("title", "ANIME NEWS UPDATE")
    image_urls: list[str] = list(news.get("image_urls") or [])
    match_tokens: list[str] = [str(t).lower() for t in (news.get("anime_match_tokens") or [])]
    if not match_tokens:
        import re as _re

        match_tokens = [
            w.lower()
            for w in _re.findall(r"[A-Za-z0-9]{4,}", title_hint)
            if w.lower() not in {"anime", "news", "season", "trailer", "official", "update", "reveal", "reveals"}
        ][:5]

    raw_images: list[Path] = []
    skipped_raw_images: list[str] = []
    # 1. Include user-provided stills in raw_clips/ (strictly ONLY matching the current news anime)
    for p in sorted(RAW_CLIPS_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if strict_topic and not _matches_current_anime(p, RAW_CLIPS_DIR, match_tokens, min_token_match):
            skipped_raw_images.append(str(p.relative_to(RAW_CLIPS_DIR)))
            logger.info("Skipping unrelated raw still (strict topic mode): %s", p.name)
            continue
        raw_images.append(p)
        logger.info("Matched topic-specific raw still: %s", p.relative_to(RAW_CLIPS_DIR))

    # 2. Download official promo stills linked to current_news.json (article + exact MAL gallery)
    dl_dir = PREPARED_MEDIA_DIR / "_downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    for old in dl_dir.glob("*"):
        old.unlink(missing_ok=True)

    for idx, url in enumerate(image_urls[:max_topic_images]):
        h = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
        dest = dl_dir / f"promo_{idx:02d}_{h}.jpg"
        if _download_image(url, dest, timeout=int(config.get("news", {}).get("request_timeout_sec", 15))):
            raw_images.append(dest)
            logger.info("Downloaded promo still for '%s': %s", title_hint[:40], dest.name)

    # 3. If fewer than 3 visuals exist for this anime, fill ONLY with neutral documentary backdrops (never other anime)
    if len(raw_images) < 3:
        needed = 3 - len(raw_images)
        for i in range(needed):
            bg_path = PREPARED_MEDIA_DIR / f"backdrop_still_{i:02d}.jpg"
            create_documentary_backdrop(
                bg_path,
                width=width,
                height=height,
                style=style,
                seed=100 + i,
                title_hint=title_hint,
            )
            raw_images.append(bg_path)
            logger.info("Generated neutral documentary backdrop (no other anime): %s", bg_path.name)

    # Save primary hero still for thumbnail_generator.py
    hero_still = PREPARED_MEDIA_DIR / "hero_still.jpg"
    with Image.open(raw_images[0]) as im:
        im.convert("RGB").save(hero_still, "JPEG", quality=93)

    # 4. Prepare 2-4s copyright-safe video cuts from raw_clips/ (STRICTLY matching this anime only!)
    prepared_clips: list[dict[str, Any]] = []
    matched_raw_videos: list[Path] = []
    skipped_raw_videos: list[str] = []
    for p in sorted(RAW_CLIPS_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        if strict_topic and not _matches_current_anime(p, RAW_CLIPS_DIR, match_tokens, min_token_match):
            skipped_raw_videos.append(str(p.relative_to(RAW_CLIPS_DIR)))
            logger.info("Skipping unrelated raw clip (strict topic mode): %s", p.relative_to(RAW_CLIPS_DIR))
            continue
        matched_raw_videos.append(p)
        logger.info("Matched topic-specific raw clip: %s", p.relative_to(RAW_CLIPS_DIR))

    clip_counter = 0
    rng = random.Random(42)

    for rv in matched_raw_videos[:4]:
        dur = get_media_duration(rv)
        if dur < cut_min + 0.3:
            continue
        # Sample up to 3 short non-overlapping 2-4s cuts per trailer
        max_cuts = 3 if dur >= 15 else 1
        step = max(cut_max + 1.0, dur / (max_cuts + 1))
        for c_idx in range(max_cuts):
            cut_len = round(rng.uniform(cut_min, min(cut_max, dur)), 2)
            start = min(max(0.5, step * (c_idx + 0.5)), max(0.0, dur - cut_len - 0.1))
            out_mp4 = PREPARED_MEDIA_DIR / f"clip_cut_{clip_counter:02d}.mp4"
            try:
                _transform_video_snippet(
                    rv, out_mp4, start, cut_len, width, height, fps, accent_hex, credit_text
                )
                prepared_clips.append(
                    {
                        "path": str(out_mp4),
                        "kind": "CLIP_CUT",
                        "source_file": str(rv.relative_to(RAW_CLIPS_DIR)),
                        "duration_sec": cut_len,
                        "credit": credit_text,
                    }
                )
                clip_counter += 1
                logger.info("Prepared muted copyright-safe cut: %s (%.2fs)", out_mp4.name, cut_len)
            except Exception as exc:
                logger.warning("Failed transforming video snippet %s: %s", rv.name, exc)

    # 5. Transform promo stills into Ken Burns 2.5-4s motion clips
    prepared_stills: list[dict[str, Any]] = []
    for idx, img_path in enumerate(raw_images[:6]):
        still_len = round(rng.uniform(max(2.6, cut_min), min(4.0, cut_max + 0.2)), 2)
        out_mp4 = PREPARED_MEDIA_DIR / f"still_zoom_{idx:02d}.mp4"
        try:
            _transform_image_to_clip(
                img_path,
                out_mp4,
                width,
                height,
                fps,
                still_len,
                accent_hex,
                credit_text if not img_path.name.startswith("backdrop_still_") else "AutoAnimeStudio Original",
                direction_idx=idx,
            )
            prepared_stills.append(
                {
                    "path": str(out_mp4),
                    "image_path": str(img_path),
                    "kind": "STILL_ZOOM",
                    "duration_sec": still_len,
                    "credit": credit_text,
                }
            )
            logger.info("Prepared Ken Burns still clip: %s (%.2fs)", out_mp4.name, still_len)
        except Exception as exc:
            logger.warning("Failed transforming still %s: %s", img_path.name, exc)

    # 6. Dedicated base documentary canvas still (used behind feedback cards)
    base_bg = PREPARED_MEDIA_DIR / "documentary_base_bg.jpg"
    create_documentary_backdrop(base_bg, width, height, style=style, seed=777, title_hint="")

    manifest = {
        "format": fmt_name,
        "width": width,
        "height": height,
        "fps": fps,
        "strict_topic_media_only": strict_topic,
        "anime_name": title_hint,
        "anime_match_tokens": match_tokens,
        "skipped_raw_videos": skipped_raw_videos,
        "skipped_raw_images": skipped_raw_images,
        "hero_still": str(hero_still),
        "base_bg": str(base_bg),
        "raw_images": [str(p) for p in raw_images],
        "clip_cuts": prepared_clips,
        "still_zooms": prepared_stills,
    }
    save_json(output_manifest, manifest)
    logger.info(
        "Media manifest ready: %d clip cuts, %d Ken Burns stills.",
        len(prepared_clips),
        len(prepared_stills),
    )
    return manifest




def _jikan_fetch_character_or_anime_image(query: str, jikan_base: str, timeout: int = 10) -> Optional[str]:
    """Fetch matching character or anime official image URL from Jikan/MyAnimeList."""
    q = (query or "").strip()
    if not q:
        return None
    for endpoint in ("characters", "anime"):
        try:
            resp = requests.get(
                f"{jikan_base}/{endpoint}",
                params={"q": q, "limit": 1},
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            if resp.status_code == 200:
                rows = resp.json().get("data") or []
                if rows:
                    imgs = rows[0].get("images") or {}
                    jpg = imgs.get("jpg") or {}
                    url = jpg.get("large_image_url") or jpg.get("image_url")
                    if url:
                        return str(url)
        except Exception as exc:
            logger.debug("Jikan %s lookup skipped for '%s': %s", endpoint, q, exc)
    return None


def fetch_scene_character_media(
    plan_path: Optional[Path] = None,
    manifest_path: Path = MEDIA_MANIFEST_PATH,
) -> dict[str, str]:
    """After script + audio exist, fetch matching character/anime photo per scene and render Ken Burns clip."""
    import time as _time
    from utils import CURRENT_PLAN_PATH as _PLAN_PATH

    ensure_workspace()
    config = load_config()
    p_path = plan_path or _PLAN_PATH
    if not p_path.exists() or not manifest_path.exists():
        return {}
    plan = load_json(p_path, default={})
    manifest = load_json(manifest_path, default={})
    scenes = plan.get("scenes") or []
    width = int(manifest.get("width", 1080))
    height = int(manifest.get("height", 1920))
    fps = int(manifest.get("fps", 30))
    jikan_base = config.get("news", {}).get("jikan_api_base", "https://api.jikan.moe/v4").rstrip("/")
    style = load_json(STYLE_CONFIG_PATH, default={})
    accent_hex = (
        style.get("color_palette", {}).get("accent_primary")
        or config.get("aesthetic", {}).get("accent_primary", "#FF2E54")
    )
    credit_text = config.get("channel", {}).get("source_credit_text", "Source: Official Media")

    dl_dir = PREPARED_MEDIA_DIR / "_scene_chars"
    dl_dir.mkdir(parents=True, exist_ok=True)

    url_cache: dict[str, Optional[str]] = {}
    clip_cache: dict[str, str] = {}
    scene_media_map: dict[str, str] = {}

    for idx, sc in enumerate(scenes, start=1):
        sid = str(int(sc.get("scene_id", idx)))
        query = str(sc.get("visual_search_query", "")).strip()
        if not query:
            continue
        q_key = query.lower()
        if q_key in clip_cache:
            scene_media_map[sid] = clip_cache[q_key]
            continue

        if q_key not in url_cache:
            url_cache[q_key] = _jikan_fetch_character_or_anime_image(query, jikan_base)
            _time.sleep(0.35)  # Gentle Jikan rate-limit spacing
        img_url = url_cache[q_key]
        if not img_url:
            continue

        h = hashlib.md5(img_url.encode("utf-8")).hexdigest()[:8]
        img_path = dl_dir / f"char_{sid}_{h}.jpg"
        clip_path = PREPARED_MEDIA_DIR / f"scene_char_{sid}_{h}.mp4"
        if not clip_path.exists():
            if not _download_image(img_url, img_path, timeout=12):
                continue
            try:
                _transform_image_to_clip(
                    img_path,
                    clip_path,
                    width,
                    height,
                    fps,
                    duration_sec=4.0,
                    accent_hex=accent_hex,
                    credit_text=f"{query[:24]} | {credit_text}",
                    direction_idx=idx,
                )
            except Exception as exc:
                logger.warning("Failed transforming scene %s char clip (%s): %s", sid, query, exc)
                continue
        clip_cache[q_key] = str(clip_path)
        scene_media_map[sid] = str(clip_path)
        logger.info("Matched scene %s background to '%s' -> %s", sid, query, clip_path.name)

    manifest["scene_media_map"] = scene_media_map
    save_json(manifest_path, manifest)
    logger.info("Per-scene character media ready: %d/%d scenes matched.", len(scene_media_map), len(scenes))
    return scene_media_map


if __name__ == "__main__":
    m = fetch_and_prepare_media()
    logger.info("Manifest saved with hero_still=%s", m.get("hero_still"))
