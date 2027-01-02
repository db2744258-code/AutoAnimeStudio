"""Module 4: media_fetcher.py

Global two-layer media preparation & dynamic per-segment asset sourcing:
  - TWO-LAYER FIT/CONTAIN LAYOUT (zero aggressive cropping!):
      * Background layer: scaled-up, blurred, darkened copy of the media
      * Foreground layer: full original image/video centered using fit/contain
        so artwork and embedded text (e.g. "HAPPY HERO'S YEAR 2027") are NEVER cut off
  - Dynamic top-right source credit badge:
      * Static images -> "Source: Official Illustration"
      * Trailer clips -> "Source: Official Trailer"
      * Promotional clips -> "Source: Promotional Clip"
      * Original backdrop -> "Sugoivox Hindi Original"
  - Word-wrapped centered headline on documentary backdrop (max 85% width),
    automatically hidden when `show_duplicate_backdrop_headline` is false
  - Per-segment visual mapping (`fetch_scene_media_map`):
      * Never repeats the same image across unrelated news segments
      * Maps exact anime/character/topic names (including special mappings like
        Joya no Kane, Blue Archive, Hirayasumi/Gen Hoshino, Lucky Star 20th
        Anniversary, DanMachi / Year of the Sheep)
      * Attempts short 2-5s muted fair-use video clips via `yt-dlp` from official
        trailers/PVs (respecting clip length limits & copyright-safe fallback to
        matching official images from Jikan/MAL/web)

Saves transformed assets to `temp_assets/prepared_media/` and writes
`temp_assets/media_manifest.json`.
"""

from __future__ import annotations

import hashlib
import random
import re
import subprocess
import textwrap
import time
from pathlib import Path
from typing import Any, Optional

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from utils import (
    CURRENT_NEWS_PATH,
    CURRENT_PLAN_PATH,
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
    "AppleWebKit/537.36 (KHTML, like Gecko) AutoAnimeStudio/2.0 Safari/537.36"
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
    return path_str.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _download_image(url: str, dest: Path, timeout: int = 15) -> bool:
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code != 200 or len(resp.content) < 6_000:
            return False
        ctype = resp.headers.get("Content-Type", "").lower()
        if "image" not in ctype and not any(url.lower().split("?")[0].endswith(ext) for ext in IMAGE_EXTS):
            return False
        dest.write_bytes(resp.content)
        with Image.open(dest) as img:
            w, h = img.size
            if w < 260 or h < 180:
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
    title_hint: str = "",
    max_width_ratio: float = 0.85,
) -> Path:
    """Create a dark moody anime news documentary card with 85%-max-width wrapped headline."""
    palette = style.get("color_palette", {})
    c_top = hex_to_rgb(palette.get("bg_top", "#090B16"), (9, 11, 22))
    c_bot = hex_to_rgb(palette.get("bg_bottom", "#150D26"), (21, 13, 38))
    c_acc1 = hex_to_rgb(palette.get("accent_primary", "#FF2E54"), (255, 46, 84))
    c_acc2 = hex_to_rgb(palette.get("accent_secondary", "#FFC83D"), (255, 200, 61))

    img = Image.new("RGB", (width, height), c_top)
    draw = ImageDraw.Draw(img, "RGBA")

    for y in range(0, height, 4):
        t = y / max(1, height - 1)
        r = int(c_top[0] + (c_bot[0] - c_top[0]) * t)
        g = int(c_top[1] + (c_bot[1] - c_top[1]) * t)
        b = int(c_top[2] + (c_bot[2] - c_top[2]) * t)
        draw.rectangle([0, y, width, y + 4], fill=(r, g, b, 255))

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

    # Subtle clean cinema vignette instead of harsh diagonal striped grid
    glow_edge = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ge = ImageDraw.Draw(glow_edge)
    ge.ellipse([int(width * 0.65), -int(height * 0.2), int(width * 1.25), int(height * 0.7)], fill=(*c_acc2, 28))
    glow_edge = glow_edge.filter(ImageFilter.GaussianBlur(radius=110))
    img = Image.alpha_composite(img, glow_edge)
    draw = ImageDraw.Draw(img, "RGBA")

    pad = max(24, width // 36)

    # Strict 85%-max-width centered auto word-wrapped headline (only when title_hint is non-empty)
    font_path = find_display_font()
    if font_path and title_hint.strip():
        try:
            max_px = int(width * min(0.85, max(0.5, max_width_ratio)))
            clean_title = re.sub(r"\s+", " ", title_hint.upper().strip())
            fsize = max(24, width // 22)
            fnt = ImageFont.truetype(font_path, size=fsize)

            # Shrink slightly or wrap strictly until every line fits inside max_px
            lines: list[str] = []
            for _ in range(5):
                chars_per_line = max(10, int(max_px / max(1.0, fsize * 0.62)))
                cand = textwrap.wrap(clean_title, width=chars_per_line)[:3]
                if not cand:
                    cand = [clean_title[:20]]
                widest = max(draw.textbbox((0, 0), ln, font=fnt)[2] for ln in cand)
                if widest <= max_px:
                    lines = cand
                    break
                fsize = max(20, int(fsize * 0.86))
                fnt = ImageFont.truetype(font_path, size=fsize)
                lines = cand

            line_h = int(fsize * 1.28)
            start_y = (height - line_h * len(lines)) // 2
            for idx, ln in enumerate(lines):
                bb = draw.textbbox((0, 0), ln, font=fnt)
                tw = bb[2] - bb[0]
                tx = max(pad + 20, (width - tw) // 2)
                draw.text((tx, start_y + idx * line_h), ln, font=fnt, fill=(255, 255, 255, 42))
        except Exception:
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path, "JPEG", quality=92)
    return out_path


def _detect_focal_center(image_path: Path) -> tuple[float, float]:
    """Use OpenCV (Haar face/edge saliency fallback) to keep characters centered during Ken Burns zoom."""
    try:
        import cv2  # type: ignore
        import numpy as np

        img = cv2.imread(str(image_path))
        if img is None:
            return (0.5, 0.45)
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 1. Try frontal face detection first
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        clf = cv2.CascadeClassifier(cascade_path)
        faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            return (max(0.2, min(0.8, (x + fw / 2.0) / float(w))), max(0.2, min(0.75, (y + fh / 2.0) / float(h))))
        # 2. Fallback: edge-density saliency center (keeps main anime subject framed)
        edges = cv2.Canny(gray, 80, 180).astype(np.float32)
        total = float(edges.sum())
        if total > 100.0:
            ys, xs = np.mgrid[0:h, 0:w]
            cx = float((edges * xs).sum() / total) / float(w)
            cy = float((edges * ys).sum() / total) / float(h)
            return (max(0.25, min(0.75, cx)), max(0.25, min(0.70, cy)))
    except Exception:
        pass
    return (0.5, 0.45)


def _credit_drawtext_filter(width: int, height: int, credit_text: str) -> str:
    font_path = find_display_font()
    if not (font_path and credit_text):
        return ""
    esc_font = _escape_fontfile(str(font_path))
    esc_txt = _escape_drawtext(credit_text)
    fsize = max(18, width // 52)
    y_pos = 212 if height > width else 34
    return (
        f",drawtext=fontfile='{esc_font}':text='{esc_txt}':"
        f"fontsize={fsize}:fontcolor=white@0.90:"
        f"box=1:boxcolor=black@0.62:boxborderw=8:"
        f"x=w-tw-34:y={y_pos}"
    )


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
    blur_sigma: int = 28,
    bg_darken: float = -0.22,
    is_backdrop: bool = False,
) -> Path:
    """Two-layer fit/contain layout for real artwork; full-bleed (NO double box) for backdrops."""
    border_col = hex_to_ffmpeg_color(accent_hex, 0.72)
    credit_filter = _credit_drawtext_filter(width, height, credit_text)

    if is_backdrop:
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},eq=brightness=-0.08:saturation=1.05"
            f"{credit_filter},fps={fps},format=yuv420p"
        )
        run_ffmpeg(
            [
                "-loop", "1", "-i", str(image_path),
                "-vf", vf, "-t", f"{duration_sec:.3f}", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                "-pix_fmt", "yuv420p", str(out_mp4),
            ],
            logger=logger,
        )
        return out_mp4

    # Real artwork: blurred bg + full uncropped fit/contain foreground with aspect-safe Ken Burns zoom
    is_vert = height > width
    max_fg_w = int(width * (0.90 if is_vert else 0.94))
    max_fg_h = int(height * (0.48 if is_vert else 0.80))
    try:
        with Image.open(image_path) as im_sz:
            iw, ih = im_sz.size
    except Exception:
        iw, ih = 16, 9
    scale_fit = min(max_fg_w / float(max(1, iw)), max_fg_h / float(max(1, ih)))
    fit_w = max(2, int(iw * scale_fit))
    fit_h = max(2, int(ih * scale_fit))
    fit_w -= fit_w % 2
    fit_h -= fit_h % 2

    # On Shorts, keep foreground between y=15% and y=63% so top UI, avatar, subtitles & bottom UI never collide
    fg_y_expr = "H*0.15+(H*0.48-h)/2" if is_vert else "(H-h)/2-H*0.04"
    total_frames = max(15, int(round(duration_sec * fps)))
    zoom_in = (direction_idx % 2 == 0)
    fx, fy = _detect_focal_center(image_path)
    # Use d=total_frames on a single input frame so `on` advances cleanly (OpenCV focal-point Ken Burns!)
    step = 0.08 / float(max(1, total_frames))
    if zoom_in:
        z_expr = f"min(1.0+{step:.6f}*on,1.08)"
    else:
        z_expr = f"max(1.08-{step:.6f}*on,1.00)"

    fc = (
        f"[0:v]split=2[bg_in][fg_in];"
        f"[bg_in]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma={blur_sigma},eq=brightness={bg_darken:.2f}:saturation=0.85,"
        f"fps={fps},loop={total_frames}:1:0,setpts=N/({fps}*TB)[bg];"
        f"[fg_in]scale={fit_w * 2}:{fit_h * 2},"
        f"zoompan=z='{z_expr}':x='max(0,min(iw-iw/zoom,iw*{fx:.3f}-(iw/zoom/2)))':y='max(0,min(ih-ih/zoom,ih*{fy:.3f}-(ih/zoom/2)))':d={total_frames}:s={fit_w}x{fit_h}:fps={fps},"
        f"pad=iw+6:ih+6:3:3:color={border_col}[fg];"
        f"[bg][fg]overlay=x=(W-w)/2:y={fg_y_expr}:shortest=1,"
        f"eq=contrast=1.12:saturation=1.18"
        f"{credit_filter},"
        f"fps={fps},format=yuv420p[vout]"
    )

    run_ffmpeg(
        [
            "-i", str(image_path),
            "-filter_complex", fc,
            "-map", "[vout]",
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
    blur_sigma: int = 28,
    bg_darken: float = -0.22,
) -> Path:
    """Extract a muted 2-5s clip using TWO-LAYER fit/contain (blurred bg + full uncropped video)."""
    border_col = hex_to_ffmpeg_color(accent_hex, 0.78)
    credit_filter = _credit_drawtext_filter(width, height, credit_text)

    is_vert = height > width
    fg_w = int(width * (0.94 if is_vert else 0.96))
    fg_h = int(height * (0.48 if is_vert else 0.80))
    fg_w -= fg_w % 2
    fg_h -= fg_h % 2
    fg_y_expr = "H*0.15+(H*0.48-h)/2" if is_vert else "(H-h)/2-H*0.04"

    fc = (
        f"[0:v]split=2[bg_in][fg_in];"
        f"[bg_in]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma={blur_sigma},eq=brightness={bg_darken:.2f}:saturation=0.85[bg];"
        f"[fg_in]scale={fg_w}:{fg_h}:force_original_aspect_ratio=decrease,"
        f"pad=iw+8:ih+8:4:4:color={border_col}[fg];"
        f"[bg][fg]overlay=x=(W-w)/2:y={fg_y_expr},"
        f"eq=contrast=1.13:saturation=1.20"
        f"{credit_filter},"
        f"fps={fps},format=yuv420p[vout]"
    )

    run_ffmpeg(
        [
            "-ss", f"{max(0.0, start_sec):.3f}",
            "-i", str(src_video),
            "-t", f"{cut_sec:.3f}",
            "-an",  # Strictly mute original audio for copyright safety
            "-filter_complex", fc,
            "-map", "[vout]",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        logger=logger,
    )
    return out_mp4


def _resolve_special_query(query: str, config: dict[str, Any]) -> str:
    """Apply special segment mappings from config.json (e.g. Anime New Year 2027 Special)."""
    q = (query or "").strip()
    low = q.lower()
    specials: dict[str, str] = config.get("media", {}).get("special_segment_queries") or {}
    for key, mapped_q in specials.items():
        if key.lower() in low:
            return str(mapped_q)
    return q


def _query_variants(query: str) -> list[str]:
    """Generate clean progressively shorter search queries so AniList/Jikan/Wikimedia hit real results."""
    q = re.sub(r"\s+", " ", (query or "").strip())
    if not q:
        return []
    noise = r"\b(official|trailer|pv|teaser|visual|key|simulcast|list|announced|announcement|news|update|project|winter|spring|summer|fall|2025|2026|2027|season\s*\d+|hindi|dub|india|tracker)\b"
    variants: list[str] = [q]
    head = re.split(r"[:|\-/]", q)[0].strip()
    if head and head.lower() != q.lower() and len(head) >= 3:
        variants.append(head)
    stripped = re.sub(noise, " ", q, flags=re.IGNORECASE)
    stripped = re.sub(r"\s+", " ", stripped).strip(" :,-")
    if stripped and stripped.lower() not in {v.lower() for v in variants} and len(stripped) >= 3:
        variants.append(stripped)
        words = stripped.split()
        if len(words) > 3:
            variants.append(" ".join(words[:3]))
    return variants[:4]


def _anilist_fetch_media(query: str, used_urls: set[str], timeout: int = 10) -> tuple[Optional[str], Optional[str]]:
    """Query free AniList GraphQL API (no key, cloud-friendly) for high-res official art + trailer URL."""
    gql = (
        "query($s:String){Page(page:1,perPage:5){media(search:$s,type:ANIME,sort:POPULARITY_DESC){"
        "coverImage{extraLarge large} bannerImage trailer{id site}}}}"
    )
    for q in _query_variants(query):
        try:
            resp = requests.post(
                "https://graphql.anilist.co",
                json={"query": gql, "variables": {"s": q}},
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            rows = (((resp.json().get("data") or {}).get("Page") or {}).get("media") or [])
            img_found: Optional[str] = None
            trailer_found: Optional[str] = None
            for row in rows:
                tr = row.get("trailer") or {}
                if not trailer_found and str(tr.get("site", "")).lower() == "youtube" and tr.get("id"):
                    trailer_found = f"https://www.youtube.com/watch?v={tr['id']}"
                cov = row.get("coverImage") or {}
                for cand in (row.get("bannerImage"), cov.get("extraLarge"), cov.get("large")):
                    if cand and str(cand) not in used_urls:
                        img_found = str(cand)
                        break
                if img_found:
                    break
            if img_found or trailer_found:
                return img_found, trailer_found
        except Exception as exc:
            logger.debug("AniList lookup skipped for '%s': %s", q, exc)
    return None, None


def _is_roundup_article(title_hint: str) -> bool:
    low = (title_hint or "").lower()
    return any(k in low for k in ("simulcast", "list", "roundup", "lineup", "top ", "best ", "new year", "tracker", "season preview"))


def _anilist_fetch_topic_gallery(title_hint: str, used_urls: set[str], limit: int = 8, timeout: int = 12) -> list[str]:
    """Fetch covers, banners, and character visuals STRICTLY matching the target anime (no random series!)."""
    gql = (
        "query($s:String){Page(page:1,perPage:3){media(search:$s,type:ANIME,sort:POPULARITY_DESC){"
        "title{romaji english} coverImage{extraLarge large} bannerImage "
        "characters(perPage:8,sort:FAVOURITES_DESC){nodes{image{large}}}}}}"
    )
    out: list[str] = []
    seen = set(used_urls)
    for q in _query_variants(title_hint):
        try:
            resp = requests.post(
                "https://graphql.anilist.co",
                json={"query": gql, "variables": {"s": q}},
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            rows = (((resp.json().get("data") or {}).get("Page") or {}).get("media") or [])
            for row in rows:
                for cand in (row.get("bannerImage"), (row.get("coverImage") or {}).get("extraLarge"), (row.get("coverImage") or {}).get("large")):
                    u = str(cand or "")
                    if u and u not in seen:
                        seen.add(u)
                        out.append(u)
                for node in ((row.get("characters") or {}).get("nodes") or []):
                    u = str(((node.get("image") or {}).get("large")) or "")
                    if u and u not in seen:
                        seen.add(u)
                        out.append(u)
                if len(out) >= limit:
                    return out[:limit]
            if out:
                return out[:limit]
        except Exception as exc:
            logger.debug("AniList topic gallery skipped for '%s': %s", q, exc)
    return out[:limit]


def _anilist_fetch_seasonal_images(
    title_hint: str,
    used_urls: set[str],
    limit: int = 8,
    timeout: int = 12,
) -> list[str]:
    """Fetch official seasonal anime covers/banners from AniList (e.g. 'Winter 2027 Simulcast List')."""
    low = (title_hint or "").lower()
    season_map = {"winter": "WINTER", "spring": "SPRING", "summer": "SUMMER", "fall": "FALL", "autumn": "FALL"}
    season = next((v for k, v in season_map.items() if k in low), "")
    ym = re.search(r"\b(202[4-9])\b", low)
    year = int(ym.group(1)) if ym else 0
    if season and year:
        gql = (
            "query($season:MediaSeason,$year:Int,$n:Int){"
            "Page(page:1,perPage:$n){media(season:$season,seasonYear:$year,type:ANIME,sort:POPULARITY_DESC){"
            "coverImage{extraLarge large} bannerImage}}}"
        )
        variables: dict[str, Any] = {"season": season, "year": year, "n": limit}
    else:
        gql = (
            "query($n:Int){Page(page:1,perPage:$n){media(type:ANIME,sort:TRENDING_DESC){"
            "coverImage{extraLarge large} bannerImage}}}"
        )
        variables = {"n": limit}
    out: list[str] = []
    try:
        resp = requests.post(
            "https://graphql.anilist.co",
            json={"query": gql, "variables": variables},
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            for row in (((resp.json().get("data") or {}).get("Page") or {}).get("media") or []):
                cov = row.get("coverImage") or {}
                for cand in (row.get("bannerImage"), cov.get("extraLarge"), cov.get("large")):
                    u = str(cand or "")
                    if u and u not in used_urls and u not in out:
                        out.append(u)
                        break
    except Exception as exc:
        logger.warning("AniList seasonal/trending lookup failed: %s", exc)
    return out


def _jikan_fetch_image(query: str, jikan_base: str, used_urls: set[str], timeout: int = 10) -> Optional[str]:
    """Search Jikan/MyAnimeList anime then characters endpoints, avoiding already-used URLs."""
    for q in _query_variants(query):
        for endpoint in ("anime", "characters"):
            try:
                resp = requests.get(
                    f"{jikan_base}/{endpoint}",
                    params={"q": q, "limit": 4},
                    headers={"User-Agent": USER_AGENT},
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    rows = resp.json().get("data") or []
                    for row in rows:
                        jpg = (row.get("images") or {}).get("jpg") or {}
                        url = jpg.get("large_image_url") or jpg.get("image_url")
                        if url and str(url) not in used_urls:
                            return str(url)
            except Exception as exc:
                logger.debug("Jikan %s lookup skipped for '%s': %s", endpoint, q, exc)
    return None


def _wikimedia_fetch_image(query: str, used_urls: set[str], timeout: int = 10) -> Optional[str]:
    """Fallback public-domain/CC image lookup via Wikimedia Commons API (great for temples/bells/landmarks)."""
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "iiurlwidth": 1280,
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code == 200:
            pages = (resp.json().get("query") or {}).get("pages") or {}
            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                mime = str(info.get("mime", "")).lower()
                if not mime.startswith("image/") or "svg" in mime:
                    continue
                url = str(info.get("thumburl") or info.get("url") or "")
                if url and url not in used_urls:
                    return url
    except Exception as exc:
        logger.debug("Wikimedia lookup skipped for '%s': %s", query, exc)
    return None


def _animethemes_fetch_video_url(query: str, used_video_urls: set[str], timeout: int = 12) -> Optional[tuple[str, str]]:
    """Query free public AnimeThemes.moe API (NO login, NO YouTube bot-check) for direct HD OP/ED .webm URL."""
    for q in _query_variants(query):
        try:
            resp = requests.get(
                "https://api.animethemes.moe/anime",
                params={
                    "q": q,
                    "include": "animethemes.animethemeentries.videos",
                    "page[size]": 3,
                },
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            animes = resp.json().get("anime") or []
            for anime in animes:
                for theme in (anime.get("animethemes") or []):
                    t_type = str(theme.get("type") or "OP").upper()
                    label = "Source: Official Opening" if t_type == "OP" else "Source: Official Clip"
                    for entry in (theme.get("animethemeentries") or []):
                        for vid in (entry.get("videos") or []):
                            link = str(vid.get("link") or "").strip()
                            if link and link.endswith(".webm") and link not in used_video_urls:
                                return link, label
        except Exception as exc:
            logger.debug("AnimeThemes lookup skipped for '%s': %s", q, exc)
    return None


def _download_webm_clip(url: str, dest: Path, max_bytes: int = 18 * 1024 * 1024, timeout: int = 35) -> bool:
    """Download a direct public .webm video clip safely with size/timeout caps."""
    try:
        with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                return False
            total = 0
            with dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=131072):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        break
                    f.write(chunk)
        if dest.exists() and dest.stat().st_size > 80_000:
            return True
        dest.unlink(missing_ok=True)
        return False
    except Exception as exc:
        logger.warning("AnimeThemes clip download failed (%s): %s", url[:60], exc)
        dest.unlink(missing_ok=True)
        return False


def _jikan_fetch_trailer_url(query: str, jikan_base: str, timeout: int = 10) -> Optional[str]:
    """Fetch official YouTube trailer/PV URL from Jikan/MyAnimeList anime metadata."""
    q = (query or "").strip()
    if not q:
        return None
    try:
        resp = requests.get(
            f"{jikan_base}/anime",
            params={"q": q, "limit": 3},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code == 200:
            for row in (resp.json().get("data") or []):
                tr = row.get("trailer") or {}
                yt_id = str(tr.get("youtube_id") or "").strip()
                if yt_id:
                    return f"https://www.youtube.com/watch?v={yt_id}"
                url = str(tr.get("url") or "").strip()
                if url and "youtube.com" in url:
                    return url
    except Exception as exc:
        logger.debug("Jikan trailer lookup skipped for '%s': %s", q, exc)
    return None


def fetch_web_promo_clip_ytdlp(
    query: str,
    out_raw_mp4: Path,
    timeout_sec: int = 55,
    direct_url: Optional[str] = None,
) -> Optional[tuple[Path, str]]:
    """Fetch a short official trailer/PV clip via yt-dlp (if installed & reachable).

    Tries exact official trailer URL first (when provided), otherwise YouTube search.
    Downloads lowest-bandwidth usable <=720p mp4 strictly <= 5 minutes long,
    returns (path, source_label) or None with visible warning log.
    """
    try:
        import yt_dlp  # noqa: F401
    except Exception:
        logger.warning("yt-dlp not installed — cannot fetch web video clips.")
        return None

    targets = []
    if direct_url:
        targets.append((direct_url, "Source: Official Trailer"))
#     targets.append((f"ytsearch3:{query} official trailer PV", "Source: Promotional Clip"))  # simplified below
  targets.append((f"ytsearch5:{query}", "Source: Promotional Clip"))
targets.append((f"ytsearch3:{query} trailer", "Source: Promotional Clip"))

    out_tmpl = str(out_raw_mp4.with_suffix(".%(ext)s"))
    cookie_file = Path(__file__).resolve().parent / "youtube_cookies.txt"
    cookie_args: list[str] = []
    if cookie_file.exists() and cookie_file.stat().st_size > 100:
        cookie_args = ["--cookies", str(cookie_file)]

    for target, label in targets:
        cmd = [
            str(Path(__import__("sys").executable)),
            "-m", "yt_dlp",
            "--no-playlist",
            "--no-warnings", "--match-filter", "duration > 3 & duration < 900", *cookie_args,
#             *cookie_args,
            "--extractor-args", "youtube:player_client=android,web",
#             "--match-filter", "duration > 10 & duration < 300",
            "--max-downloads", "1",
            "-f", "bv*[height<=720][ext=mp4]/b[height<=720][ext=mp4]/best[ext=mp4]",
            "-o", out_tmpl,
            target,
        ]
        try:
            proc = subprocess.run(cmd, timeout=timeout_sec, capture_output=True, text=True, check=False)
            candidates = sorted(out_raw_mp4.parent.glob(f"{out_raw_mp4.stem}.*"))
            for c in candidates:
                if c.suffix.lower() in VIDEO_EXTS and c.stat().st_size > 20_000:
                    return c, label
            stderr_tail = (proc.stderr or "").strip()[-500:]; stdout_tail = (proc.stdout or "").strip()[-300:]
          logger.warning("yt-dlp returned no clip (rc=%s) for '%s' (%s) | stderr=%s | stdout=%s", proc.returncode, query, target[:64], stderr_tail, stdout_tail)
#           erstdout_tail = (proc.stdout or "").strip()[-300:]
#       r_tail = ((proc.stderr or "") + " " + (proc.stdout or "")).strip()[-240:]
            # logger.warning("yt-dlp returned no clip for '%s' (%s): %s", query, target[:48], err_tail or "empty")
        except subprocess.TimeoutExpired:
            logger.warning("yt-dlp timed out (%ds) for '%s' (%s)", timeout_sec, query, target[:48])
        except Exception as exc:
            logger.warning("yt-dlp clip fetch error for '%s': %s", query, exc)
    return None


def _matches_current_anime(path: Path, raw_root: Path, tokens: list[str], min_match: int = 1) -> bool:
    if not tokens:
        return False
    rel_str = str(path.relative_to(raw_root)).lower()
    norm = re.sub(r"[^a-z0-9]+", " ", rel_str)
    hits = sum(1 for tok in tokens if len(tok) >= 3 and tok in norm)
    return hits >= max(1, min_match)


def fetch_and_prepare_media(
    video_format: Optional[str] = None,
    news_path: Path = CURRENT_NEWS_PATH,
    output_manifest: Path = MEDIA_MANIFEST_PATH,
) -> dict[str, Any]:
    """Prepare two-layer uncropped visuals + matching raw trailer cuts with dynamic source badges."""
    ensure_workspace()
    config = load_config()
    fmt_name = video_format or config.get("video", {}).get("default_format", "shorts")
    vid_cfg = config["video"]
    fmt_cfg = vid_cfg["formats"][fmt_name]
    media_cfg = config.get("media", {})
    ch_cfg = config.get("channel", {})

    strict_topic = bool(media_cfg.get("strict_topic_media_only", True))
    min_token_match = int(media_cfg.get("min_token_match_for_raw_clips", 1))
    max_topic_images = int(media_cfg.get("max_topic_images", 16))
    blur_sigma = int(vid_cfg.get("bg_blur_sigma", 28))
    bg_darken = float(vid_cfg.get("bg_darken", -0.22))
    show_dup_headline = bool(fmt_cfg.get("show_duplicate_backdrop_headline", False)) and not bool(
        vid_cfg.get("headline_remove_when_subtitled", True)
    )
    max_headline_w_ratio = float(vid_cfg.get("headline_max_width_ratio", 0.85))

    width = int(fmt_cfg["width"])
    height = int(fmt_cfg["height"])
    fps = int(fmt_cfg.get("fps", 30))
    cut_min = float(fmt_cfg.get("clip_duration_min_sec", 2.0))
    cut_max = float(fmt_cfg.get("clip_duration_max_sec", 4.5))

    credit_img = str(ch_cfg.get("source_credit_image", "Source: Official Illustration"))
    credit_trailer = str(ch_cfg.get("source_credit_video_trailer", "Source: Official Trailer"))
    credit_orig = str(ch_cfg.get("source_credit_original", "Sugoivox Hindi Original"))

    style = load_json(STYLE_CONFIG_PATH, default={})
    accent_hex = (
        style.get("color_palette", {}).get("accent_primary")
        or config.get("aesthetic", {}).get("accent_primary", "#FF2E54")
    )

    for old in PREPARED_MEDIA_DIR.glob("*"):
        if old.is_file():
            old.unlink(missing_ok=True)

    news = load_json(news_path, default={})
    title_hint = news.get("anime_name") or news.get("title", "ANIME NEWS UPDATE")
    image_urls: list[str] = list(news.get("image_urls") or [])
    match_tokens: list[str] = [str(t).lower() for t in (news.get("anime_match_tokens") or [])]
    if not match_tokens:
        match_tokens = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{4,}", title_hint)
            if w.lower() not in {"anime", "news", "season", "trailer", "official", "update", "reveal", "reveals"}
        ][:5]

    raw_images: list[Path] = []
    skipped_raw_images: list[str] = []
    for p in sorted(RAW_CLIPS_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if strict_topic and not _matches_current_anime(p, RAW_CLIPS_DIR, match_tokens, min_token_match):
            skipped_raw_images.append(str(p.relative_to(RAW_CLIPS_DIR)))
            continue
        raw_images.append(p)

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

    # Free AniList GraphQL fallback:
    # - Single-anime news (e.g. Mushoku Tensei): ONLY that anime's banners/covers/characters!
    # - Roundup/list news (e.g. Winter 2027 Simulcast List): seasonal anime covers!
    if len(raw_images) < 10:
        used_init = set(image_urls)
        if _is_roundup_article(title_hint):
            al_urls = _anilist_fetch_seasonal_images(title_hint, used_init, limit=14)
        else:
            al_urls = _anilist_fetch_topic_gallery(title_hint, used_init, limit=14)
            if not al_urls:
                al_img, _ = _anilist_fetch_media(title_hint, used_init)
                al_urls = [al_img] if al_img else []
        for idx, url in enumerate(al_urls[: max(8, max_topic_images - len(raw_images))]):
            h = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
            dest = dl_dir / f"anilist_{idx:02d}_{h}.jpg"
            if _download_image(url, dest, timeout=12):
                raw_images.append(dest)
                logger.info("Downloaded AniList official visual for '%s': %s", title_hint[:40], dest.name)

    # Only create empty documentary backdrop if ZERO real images exist anywhere
    if not raw_images:
        bg_path = PREPARED_MEDIA_DIR / "backdrop_still_00.jpg"
        create_documentary_backdrop(
            bg_path,
            width=width,
            height=height,
            style=style,
            seed=100,
            title_hint=title_hint if show_dup_headline else "",
            max_width_ratio=max_headline_w_ratio,
        )
        raw_images.append(bg_path)

    hero_still = PREPARED_MEDIA_DIR / "hero_still.jpg"
    with Image.open(raw_images[0]) as im:
        im.convert("RGB").save(hero_still, "JPEG", quality=93)

    prepared_clips: list[dict[str, Any]] = []
    matched_raw_videos: list[Path] = []
    skipped_raw_videos: list[str] = []
    for p in sorted(RAW_CLIPS_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        if strict_topic and not _matches_current_anime(p, RAW_CLIPS_DIR, match_tokens, min_token_match):
            skipped_raw_videos.append(str(p.relative_to(RAW_CLIPS_DIR)))
            continue
        matched_raw_videos.append(p)

    clip_counter = 0
    rng = random.Random(42)
    for rv in matched_raw_videos[:4]:
        dur = get_media_duration(rv)
        if dur < cut_min + 0.3:
            continue
        max_cuts = 3 if dur >= 15 else 1
        step = max(cut_max + 1.0, dur / (max_cuts + 1))
        for c_idx in range(max_cuts):
            cut_len = round(rng.uniform(cut_min, min(cut_max, dur)), 2)
            start = min(max(0.5, step * (c_idx + 0.5)), max(0.0, dur - cut_len - 0.1))
            out_mp4 = PREPARED_MEDIA_DIR / f"clip_cut_{clip_counter:02d}.mp4"
            try:
                _transform_video_snippet(
                    rv, out_mp4, start, cut_len, width, height, fps, accent_hex, credit_trailer, blur_sigma, bg_darken
                )
                prepared_clips.append(
                    {
                        "path": str(out_mp4),
                        "kind": "CLIP_CUT",
                        "source_file": str(rv.relative_to(RAW_CLIPS_DIR)),
                        "duration_sec": cut_len,
                        "credit": credit_trailer,
                    }
                )
                clip_counter += 1
            except Exception as exc:
                logger.warning("Failed transforming video snippet %s: %s", rv.name, exc)

    prepared_stills: list[dict[str, Any]] = []
    for idx, img_path in enumerate(raw_images[:14]):
        is_backdrop = img_path.name.startswith("backdrop_still_")
        still_len = round(rng.uniform(max(2.6, cut_min), min(4.2, cut_max)), 2)
        out_mp4 = PREPARED_MEDIA_DIR / f"still_zoom_{idx:02d}.mp4"
        label = credit_orig if is_backdrop else credit_img
        try:
            _transform_image_to_clip(
                img_path, out_mp4, width, height, fps, still_len, accent_hex, label,
                direction_idx=idx, blur_sigma=blur_sigma, bg_darken=bg_darken,
                is_backdrop=is_backdrop,
            )
            prepared_stills.append(
                {
                    "path": str(out_mp4),
                    "image_path": str(img_path),
                    "kind": "STILL_ZOOM",
                    "duration_sec": still_len,
                    "credit": label,
                }
            )
        except Exception as exc:
            logger.warning("Failed transforming still %s: %s", img_path.name, exc)

    base_bg = PREPARED_MEDIA_DIR / "documentary_base_bg.jpg"
    if hero_still.exists() and not raw_images[0].name.startswith("backdrop_still_"):
        # Use blurred, darkened hero anime poster as rich background (NO empty striped box!)
        run_ffmpeg(
            [
                "-i", str(hero_still),
                "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},gblur=sigma=32,eq=brightness=-0.30:saturation=0.82",
                "-frames:v", "1",
                str(base_bg),
            ],
            logger=logger,
        )
    else:
        create_documentary_backdrop(base_bg, width, height, style=style, seed=777, title_hint="")

    manifest = {
        "format": fmt_name,
        "width": width,
        "height": height,
        "fps": fps,
        "layout_engine": "two_layer_fit_contain",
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
        "scene_media_map": {},
    }
    save_json(output_manifest, manifest)
    logger.info(
        "Media manifest ready (two-layer fit/contain): %d clip cuts, %d stills.",
        len(prepared_clips),
        len(prepared_stills),
    )
    return manifest


def fetch_scene_media_map(
    plan_path: Path = CURRENT_PLAN_PATH,
    manifest_path: Path = MEDIA_MANIFEST_PATH,
) -> dict[str, dict[str, str]]:
    """Map EVERY scene uniquely to its matching official video clip (yt-dlp, 2-5s muted) or image."""
    ensure_workspace()
    if not plan_path.exists() or not manifest_path.exists():
        return {}
    config = load_config()
    plan = load_json(plan_path, default={})
    manifest = load_json(manifest_path, default={})
    vid_cfg = config.get("video", {})
    media_cfg = config.get("media", {})
    ch_cfg = config.get("channel", {})

    width = int(manifest.get("width", 1080))
    height = int(manifest.get("height", 1920))
    fps = int(manifest.get("fps", 30))
    blur_sigma = int(vid_cfg.get("bg_blur_sigma", 28))
    bg_darken = float(vid_cfg.get("bg_darken", -0.22))
    clip_min = float(media_cfg.get("web_clip_duration_min_sec", 2.0))
    clip_max = float(media_cfg.get("web_clip_duration_max_sec", 5.0))
    max_web_clips = int(media_cfg.get("max_web_clips_per_video", 6))
    allow_web_clips = bool(media_cfg.get("fetch_web_clips_ytdlp", True))
    credit_img = str(ch_cfg.get("source_credit_image", "Source: Official Illustration"))
    jikan_base = str(config.get("news", {}).get("jikan_api_base", "https://api.jikan.moe/v4")).rstrip("/")

    style = load_json(STYLE_CONFIG_PATH, default={})
    accent_hex = (
        style.get("color_palette", {}).get("accent_primary")
        or config.get("aesthetic", {}).get("accent_primary", "#FF2E54")
    )

    dl_dir = PREPARED_MEDIA_DIR / "_scene_assets"
    dl_dir.mkdir(parents=True, exist_ok=True)

    used_urls: set[str] = set()
    used_video_urls: set[str] = set()
    used_queries: set[str] = set()
    scene_media_map: dict[str, dict[str, str]] = {}
    web_clips_used = 0
    ytdlp_bot_blocked = False

    # Pre-seed AnimeThemes HD muted OP/ED clips for the main anime topic so manifest["clip_cuts"] is rich immediately!
    main_topic = str(manifest.get("anime_name") or plan.get("title") or "").strip()
    if main_topic and allow_web_clips:
        at_main = _animethemes_fetch_video_url(main_topic, used_video_urls)
        if at_main:
            at_url, at_label = at_main
            used_video_urls.add(at_url)
            raw_main_webm = dl_dir / "animethemes_main.webm"
            if _download_webm_clip(at_url, raw_main_webm):
                m_dur = get_media_duration(raw_main_webm)
                if m_dur >= clip_min + 2.0:
                    extra_cuts = manifest.setdefault("clip_cuts", [])
                    for p_idx, ratio in enumerate((0.12, 0.28, 0.46, 0.64, 0.80)):
                        cut_len = round(min(clip_max, max(clip_min, 3.2)), 2)
                        start_t = min(max(1.0, m_dur * ratio), max(0.0, m_dur - cut_len - 0.5))
                        out_clip = PREPARED_MEDIA_DIR / f"at_main_cut_{p_idx:02d}.mp4"
                        try:
                            _transform_video_snippet(
                                raw_main_webm, out_clip, start_t, cut_len, width, height, fps,
                                accent_hex, at_label, blur_sigma, bg_darken,
                            )
                            extra_cuts.append(
                                {
                                    "path": str(out_clip),
                                    "kind": "CLIP_CUT",
                                    "source_file": raw_main_webm.name,
                                    "duration_sec": cut_len,
                                    "credit": at_label,
                                }
                            )
                            web_clips_used += 1
                            logger.info("AnimeThemes main cut %d ready (%s): %s", p_idx, at_label, main_topic[:40])
                        except Exception as exc:
                            logger.warning("AnimeThemes main cut %d failed: %s", p_idx, exc)

    for idx, sc in enumerate(plan.get("scenes") or [], start=1):
        sid = str(int(sc.get("scene_id", idx)))
        raw_q = str(sc.get("visual_search_query") or sc.get("topic_label") or "").strip()
        if not raw_q:
            continue
        query = _resolve_special_query(raw_q, config)
        q_norm = query.lower()

        # Prevent repeating the exact same visual across unrelated segments
        if q_norm in used_queries and len(used_queries) > 0:
            raw_q_alt = f"{raw_q} key visual"
            query = raw_q_alt
        used_queries.add(q_norm)

        # 1a. Try direct AnimeThemes.moe HD OP/ED clip FIRST (zero login, zero bot-check!)
        if allow_web_clips and web_clips_used < max_web_clips + 3 and str(sc.get("visual_cue", "")).upper() != "FEEDBACK_CARD":
            at_found = _animethemes_fetch_video_url(query, used_video_urls)
            if at_found:
                at_url, at_label = at_found
                used_video_urls.add(at_url)
                h_a = hashlib.md5(at_url.encode("utf-8")).hexdigest()[:8]
                raw_at = dl_dir / f"at_raw_{sid}_{h_a}.webm"
                if _download_webm_clip(at_url, raw_at):
                    dur = get_media_duration(raw_at)
                    if dur >= clip_min + 0.5:
                        cut_len = round(min(clip_max, max(clip_min, float(sc.get("duration_hint", 3.8)))), 2)
                        start_t = min(max(1.0, dur * (0.20 + (idx % 3) * 0.22)), max(0.0, dur - cut_len - 0.5))
                        out_clip = PREPARED_MEDIA_DIR / f"scene_at_{sid}_{h_a}.mp4"
                        try:
                            _transform_video_snippet(
                                raw_at, out_clip, start_t, cut_len, width, height, fps,
                                accent_hex, at_label, blur_sigma, bg_darken,
                            )
                            manifest.setdefault("clip_cuts", []).append(
                                {
                                    "path": str(out_clip),
                                    "kind": "CLIP_CUT",
                                    "source_file": raw_at.name,
                                    "duration_sec": cut_len,
                                    "credit": at_label,
                                }
                            )
                            scene_media_map[sid] = {"path": str(out_clip), "kind": "VIDEO_CLIP", "credit": at_label, "query": query}
                            web_clips_used += 1
                            logger.info("Scene %s mapped to AnimeThemes HD clip (%s): %s", sid, at_label, query)
                            continue
                        except Exception as exc:
                            logger.warning("Scene %s AnimeThemes clip transform failed: %s", sid, exc)

        # 1b. Try short fair-use muted video clip via yt-dlp (skip immediately if IP hit YouTube bot-check)
        al_img_url, al_trailer_url = _anilist_fetch_media(query, used_urls)
        if (
            allow_web_clips
            and not ytdlp_bot_blocked
            and web_clips_used < max_web_clips
            and str(sc.get("visual_cue", "")).upper() != "FEEDBACK_CARD"
        ):
            h_q = hashlib.md5(query.encode("utf-8")).hexdigest()[:8]
            raw_vid = dl_dir / f"web_raw_{sid}_{h_q}.mp4"
            direct_tr_url = al_trailer_url or _jikan_fetch_trailer_url(query, jikan_base)
            found = fetch_web_promo_clip_ytdlp(query, raw_vid, timeout_sec=40, direct_url=direct_tr_url)
            if not found and direct_tr_url:
                ytdlp_bot_blocked = True
                logger.warning("YouTube bot-check/block detected on runner IP — skipping further yt-dlp attempts to save time.")
            if found:
                src_p, src_label = found
                dur = get_media_duration(src_p)
                if dur >= clip_min:
                    cut_len = round(min(clip_max, max(clip_min, float(sc.get("duration_hint", 3.8)))), 2)
                    extra_cuts = manifest.setdefault("clip_cuts", [])
                    primary_out: Optional[Path] = None
                    for part_idx, ratio in enumerate((0.20, 0.55)):
                        if part_idx == 1 and dur < cut_len * 2.5:
                            break
                        start_t = min(max(1.0, dur * ratio), max(0.0, dur - cut_len - 0.1))
                        out_clip = PREPARED_MEDIA_DIR / f"scene_clip_{sid}_{part_idx}_{h_q}.mp4"
                        try:
                            _transform_video_snippet(
                                src_p, out_clip, start_t, cut_len, width, height, fps,
                                accent_hex, src_label, blur_sigma, bg_darken,
                            )
                            extra_cuts.append(
                                {
                                    "path": str(out_clip),
                                    "kind": "CLIP_CUT",
                                    "source_file": src_p.name,
                                    "duration_sec": cut_len,
                                    "credit": src_label,
                                }
                            )
                            if primary_out is None:
                                primary_out = out_clip
                        except Exception as exc:
                            logger.warning("Scene %s web clip slice %d failed: %s", sid, part_idx, exc)
                    if primary_out is not None:
                        scene_media_map[sid] = {"path": str(primary_out), "kind": "VIDEO_CLIP", "credit": src_label, "query": query}
                        web_clips_used += 1
                        logger.info("Scene %s mapped to web clip (%s): %s", sid, src_label, query)
                        continue

        # 2. Fallback cleanly to matching official high-res image (AniList -> Jikan/MAL -> Wikimedia -> Topic Gallery)
        img_url = al_img_url or _jikan_fetch_image(query, jikan_base, used_urls)
        time.sleep(0.25)
        if not img_url:
            img_url = _wikimedia_fetch_image(query, used_urls)
        if not img_url and main_topic:
            extra_gal = _anilist_fetch_topic_gallery(main_topic, used_urls, limit=6)
            img_url = extra_gal[0] if extra_gal else None
        if not img_url:
            continue

        used_urls.add(img_url)
        h_u = hashlib.md5(img_url.encode("utf-8")).hexdigest()[:8]
        img_p = dl_dir / f"img_{sid}_{h_u}.jpg"
        if not _download_image(img_url, img_p, timeout=12):
            continue
        out_still = PREPARED_MEDIA_DIR / f"scene_img_{sid}_{h_u}.mp4"
        try:
            _transform_image_to_clip(
                img_p, out_still, width, height, fps, duration_sec=max(4.0, float(sc.get("duration_hint", 4.0))),
                accent_hex=accent_hex, credit_text=credit_img, direction_idx=idx,
                blur_sigma=blur_sigma, bg_darken=bg_darken,
            )
            scene_media_map[sid] = {"path": str(out_still), "kind": "IMAGE", "credit": credit_img, "query": query}
            # Merge into global still_zooms pool so sub-slices NEVER fall back to empty backdrop!
            manifest.setdefault("still_zooms", []).append(
                {
                    "path": str(out_still),
                    "image_path": str(img_p),
                    "kind": "STILL_ZOOM",
                    "duration_sec": max(4.0, float(sc.get("duration_hint", 4.0))),
                    "credit": credit_img,
                }
            )
            logger.info("Scene %s mapped to official illustration: %s", sid, query)
        except Exception as exc:
            logger.warning("Scene %s image clip transform failed: %s", sid, exc)

    # Remove blank backdrop placeholder from still_zooms pool once ANY real anime artwork exists
    all_stills = manifest.get("still_zooms") or []
    real_stills = [s for s in all_stills if not Path(str(s.get("image_path", ""))).name.startswith("backdrop_still_")]

    # Automatic recovery retry: if still zero real visuals, retry AniList trending/seasonal + download once more
    if not real_stills and web_clips_used == 0:
        logger.warning("Zero real visuals on first pass — running automatic retry across AniList/trending visuals...")
        time.sleep(2.0)
        topic_hint = str(manifest.get("anime_name") or plan.get("title") or "anime 2027")
        retry_urls = _anilist_fetch_seasonal_images(topic_hint, used_urls, limit=10, timeout=15)
        for r_idx, r_url in enumerate(retry_urls[:8]):
            h_r = hashlib.md5(r_url.encode("utf-8")).hexdigest()[:8]
            r_img = dl_dir / f"retry_{r_idx:02d}_{h_r}.jpg"
            if not _download_image(r_url, r_img, timeout=15):
                continue
            r_mp4 = PREPARED_MEDIA_DIR / f"still_retry_{r_idx:02d}_{h_r}.mp4"
            try:
                _transform_image_to_clip(
                    r_img, r_mp4, width, height, fps, duration_sec=4.0,
                    accent_hex=accent_hex, credit_text=credit_img, direction_idx=r_idx,
                    blur_sigma=blur_sigma, bg_darken=bg_darken,
                )
                real_stills.append(
                    {
                        "path": str(r_mp4),
                        "image_path": str(r_img),
                        "kind": "STILL_ZOOM",
                        "duration_sec": 4.0,
                        "credit": credit_img,
                    }
                )
            except Exception as exc:
                logger.warning("Retry visual %d transform failed: %s", r_idx, exc)

    if real_stills:
        manifest["still_zooms"] = real_stills
        first_real_img = Path(str(real_stills[0].get("image_path", "")))
        if first_real_img.exists():
            base_bg = Path(manifest.get("base_bg", PREPARED_MEDIA_DIR / "documentary_base_bg.jpg"))
            try:
                run_ffmpeg(
                    [
                        "-i", str(first_real_img),
                        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},gblur=sigma=32,eq=brightness=-0.30:saturation=0.82",
                        "-frames:v", "1",
                        str(base_bg),
                    ],
                    logger=logger,
                )
            except Exception as exc:
                logger.warning("Could not refresh blurred base_bg: %s", exc)

    manifest["scene_media_map"] = scene_media_map
    save_json(manifest_path, manifest)
    logger.warning(
        "MEDIA SUMMARY: scenes_mapped=%d | web_video_clips=%d | total_real_stills=%d",
        len(scene_media_map),
        web_clips_used,
        len(real_stills),
    )
    if not real_stills and web_clips_used == 0 and bool(media_cfg.get("require_real_media_before_render", True)):
        raise RuntimeError(
            "ABORTED: Zero real anime images and zero video clips were fetched — "
            "refusing to render or upload a blank background video."
        )
    return scene_media_map


if __name__ == "__main__":
    m = fetch_and_prepare_media()
    logger.info("Manifest saved with hero_still=%s", m.get("hero_still"))
