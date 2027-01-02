"""Module 9: video_renderer.py

Composites all documentary layers via FFmpeg (+ Pillow RGBA overlays; MoviePy
compatible) in strict z-order:
  1. Dark moody anime documentary background
  2. 2-4s copyright-safe transformed anime clips / Ken Burns stills
     (automatically swaps shots so NO single visual lingers > 4.5s)
  3. UI frames, chapter badges ("BREAKING UPDATE", "FAN REACTION"), & feedback cards
  4. Transparent talking anime avatar overlay (`temp_assets/avatar_overlay.mov`)
  5. Bold animated Hinglish/Hindi subtitle chunks on top

Audio mix:
  - Synthesizes subtle dark documentary ambient BGM automatically if
    `raw_clips/bgm.mp3` is missing (zero copyright risk)
  - Ducks BGM cleanly under `generated_videos/voiceover.wav` using FFmpeg
    `sidechaincompress`

Exports final `.mp4` (H.264/AAC, yuv420p, +faststart) and matching metadata `.json`
into `generated_videos/`.
"""

from __future__ import annotations

import math
import subprocess
import textwrap
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from seo_generator import generate_seo_metadata
from utils import (
    AVATAR_OVERLAY_PATH,
    BASE_DIR,
    CURRENT_PLAN_PATH,
    GENERATED_VIDEOS_DIR,
    MEDIA_MANIFEST_PATH,
    SCENE_TIMINGS_PATH,
    STYLE_CONFIG_PATH,
    TEMP_ASSETS_DIR,
    THUMBNAIL_PATH,
    VOICEOVER_PATH,
    ensure_workspace,
    find_display_font,
    get_logger,
    get_media_duration,
    hex_to_rgb,
    load_config,
    load_json,
    require_ffmpeg,
    run_ffmpeg,
    save_json,
    slugify,
    utc_now_iso,
)

logger = get_logger("video_renderer")


def _load_font(size: int, preferred: str = "", devanagari: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = find_display_font(preferred=preferred, require_devanagari=devanagari)
    if fp:
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097f" for ch in (text or ""))


def generate_ambient_bgm(out_wav: Path, duration_sec: float, sample_rate: int = 44100) -> Path:
    """Synthesize a subtle dark suspenseful documentary synth-pad pulse (100% copyright-free)."""
    dur = max(10.0, duration_sec + 2.0)
    n_samples = int(dur * sample_rate)
    t = np.linspace(0.0, dur, n_samples, endpoint=False, dtype=np.float32)

    # Dark minor-drone chord: D2 (73.42), A2 (110.0), F3 (174.61) + subtle sub pulse
    pad = (
        0.32 * np.sin(2.0 * np.pi * 73.42 * t)
        + 0.22 * np.sin(2.0 * np.pi * 110.00 * t + 0.4)
        + 0.14 * np.sin(2.0 * np.pi * 174.61 * t + 1.1)
    )
    # Slow breathing LFO modulation
    lfo = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.18 * t)
    # Subtle documentary heartbeat pulse (~88 BPM)
    beat_phase = np.mod(t * (88.0 / 60.0), 1.0)
    pulse = np.exp(-beat_phase * 14.0) * np.sin(2.0 * np.pi * 55.0 * t) * 0.35

    mix = (pad * lfo + pulse) * 0.26
    # Gentle fade-in / fade-out
    fade_n = min(int(sample_rate * 1.5), n_samples // 4)
    mix[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    logger.info("Synthesized copyright-free ambient documentary BGM: %s (%.1fs)", out_wav.name, dur)
    return out_wav


_VIGNETTE_CACHE: dict[tuple[int, int], Image.Image] = {}


def _get_vignette_layer(width: int, height: int) -> Image.Image:
    """Cached soft radial neo-noir cinema vignette (Flint_studio_07 / Vox documentary look)."""
    key = (width, height)
    if key in _VIGNETTE_CACHE:
        return _VIGNETTE_CACHE[key]
    yy, xx = np.ogrid[:height, :width]
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)
    dist = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((dist - 0.52) / 0.85, 0.0, 1.0) ** 1.55
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = 6
    rgba[..., 1] = 8
    rgba[..., 2] = 14
    rgba[..., 3] = (alpha * 155.0).astype(np.uint8)
    im = Image.fromarray(rgba, mode="RGBA")
    _VIGNETTE_CACHE[key] = im
    return im


def _build_2x2_anime_collage(
    still_paths: list[Path],
    width: int,
    height: int,
    fps: int,
    dur_sec: float,
    out_mp4: Path,
    accent_rgb: tuple[int, int, int] = (200, 16, 46),
) -> Optional[Path]:
    """Create a sleek 2x2 4-panel anime documentary collage clip (inspired by 4-panel showreel!)."""
    unique = [p for p in still_paths if p.exists() and not p.name.startswith("backdrop_still_")]
    if len(unique) < 4:
        return None
    canvas = Image.new("RGB", (width, height), (10, 12, 18))
    gap = 10
    cw = (width - gap * 3) // 2
    ch = (height - gap * 3) // 2
    coords = [
        (gap, gap),
        (gap * 2 + cw, gap),
        (gap, gap * 2 + ch),
        (gap * 2 + cw, gap * 2 + ch),
    ]
    from PIL import ImageEnhance
    for p, (ox, oy) in zip(unique[:4], coords):
        im = Image.open(p).convert("RGB")
        sw, sh = im.size
        sc = max(cw / float(sw), ch / float(sh))
        nw, nh = int(round(sw * sc)), int(round(sh * sc))
        rz = im.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - cw) // 2
        top = int((nh - ch) * 0.25)
        tile = rz.crop((left, top, left + cw, top + ch))
        tile = ImageEnhance.Contrast(tile).enhance(1.18)
        tile = ImageEnhance.Color(tile).enhance(1.14)
        canvas.paste(tile, (ox, oy))
    d = ImageDraw.Draw(canvas)
    # Thin crimson/charcoal investigative dividers
    d.rectangle([width // 2 - 2, 0, width // 2 + 2, height], fill=accent_rgb)
    d.rectangle([0, height // 2 - 2, width, height // 2 + 2], fill=accent_rgb)
    d.rectangle([0, 0, width - 1, height - 1], outline=accent_rgb, width=4)
    tmp_jpg = out_mp4.with_suffix(".jpg")
    canvas.save(tmp_jpg, "JPEG", quality=93)
    total_f = max(24, int(round(dur_sec * fps)))
    try:
        run_ffmpeg(
            [
                "-i", str(tmp_jpg),
                "-vf", (
                    f"scale={int(width*1.08)}:{int(height*1.08)},"
                    f"zoompan=z='min(1.08,1.0+0.0022*on)':d={total_f}:"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"s={width}x{height}:fps={fps},format=yuv420p"
                ),
                "-t", f"{dur_sec:.3f}",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                str(out_mp4),
            ],
            logger=logger,
        )
        return out_mp4 if out_mp4.exists() and out_mp4.stat().st_size > 10_000 else None
    except Exception as exc:
        logger.warning("2x2 collage clip skipped: %s", exc)
        return None


def _build_base_visual_track(
    timed_scenes: list[dict[str, Any]],
    scene_lookup: dict[int, dict[str, Any]],
    manifest: dict[str, Any],
    width: int,
    height: int,
    fps: int,
    max_static_sec: float,
    out_mp4: Path,
) -> Path:
    """Assemble unique segment-mapped two-layer visuals matching voiceover timestamps."""
    clip_cuts = manifest.get("clip_cuts") or []
    still_zooms = manifest.get("still_zooms") or []
    scene_media_map: dict[str, Any] = manifest.get("scene_media_map") or {}
    base_bg = Path(manifest.get("base_bg", ""))
    pool_all = clip_cuts + still_zooms

    seg_dir = TEMP_ASSETS_DIR / "_video_segs"
    seg_dir.mkdir(parents=True, exist_ok=True)
    for old in seg_dir.glob("*"):
        old.unlink(missing_ok=True)

    segments: list[Path] = []
    seg_counter = 0
    last_used_path: Optional[str] = None
    usage_counts: dict[str, int] = {}

    def _pick_least_used(candidates: list[dict[str, Any]]) -> Optional[Path]:
        nonlocal last_used_path
        valid = [Path(c["path"]) for c in candidates if c.get("path") and Path(c["path"]).exists()]
        if not valid:
            return None
        # Prefer least-used files first so EVERY downloaded clip/photo gets shown before ANY repeat!
        non_repeating = [p for p in valid if str(p) != last_used_path]
        pool = non_repeating if non_repeating else valid
        chosen = min(pool, key=lambda p: usage_counts.get(str(p), 0))
        last_used_path = str(chosen)
        usage_counts[str(chosen)] = usage_counts.get(str(chosen), 0) + 1
        return chosen

    def _next_media(cue: str) -> Optional[Path]:
        # Always prioritize unused downloaded video clips first, then unused unique photos
        unused_cuts = [c for c in clip_cuts if c.get("path") and Path(c["path"]).exists() and usage_counts.get(str(Path(c["path"])), 0) == 0]
        unused_stills = [s for s in still_zooms if s.get("path") and Path(s["path"]).exists() and usage_counts.get(str(Path(s["path"])), 0) == 0]
        if cue == "CLIP_CUT" and unused_cuts:
            return _pick_least_used(unused_cuts)
        if unused_cuts and unused_stills:
            return _pick_least_used(unused_cuts if seg_counter % 2 == 0 else unused_stills)
        if unused_cuts:
            return _pick_least_used(unused_cuts)
        if unused_stills:
            return _pick_least_used(unused_stills)
        if cue == "CLIP_CUT" and clip_cuts:
            return _pick_least_used(clip_cuts)
        if cue == "STILL_ZOOM" and still_zooms:
            return _pick_least_used(still_zooms)
        return _pick_least_used(pool_all)

    for s_idx, ts in enumerate(timed_scenes, start=1):
        sid = int(ts["scene_id"])
        sc = scene_lookup.get(sid, {})
        cue = str(sc.get("visual_cue", "STILL_ZOOM")).upper()
        needed = max(0.5, float(ts["duration"]))

        if cue == "FEEDBACK_CARD" and base_bg.exists():
            seg_out = seg_dir / f"seg_{seg_counter:03d}.mp4"
            run_ffmpeg(
                [
                    "-loop", "1",
                    "-i", str(base_bg),
                    "-t", f"{needed:.3f}",
                    "-vf", f"scale={width}:{height},fps={fps},format=yuv420p",
                    "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                    str(seg_out),
                ],
                logger=logger,
            )
            segments.append(seg_out)
            seg_counter += 1
            continue

        mapped_entry = scene_media_map.get(str(sid))
        mapped_path: Optional[Path] = None
        if isinstance(mapped_entry, dict) and mapped_entry.get("path"):
            cand = Path(mapped_entry["path"])
            if cand.exists():
                mapped_path = cand
        elif isinstance(mapped_entry, str):
            cand = Path(mapped_entry)
            if cand.exists():
                mapped_path = cand

        remaining = needed
        first_slice = True
        while remaining > 0.04:
            slice_dur = min(remaining, max(2.2, max_static_sec - 0.3))
            if first_slice and mapped_path:
                src = mapped_path
                last_used_path = str(src)
                usage_counts[str(src)] = usage_counts.get(str(src), 0) + 1
            else:
                src = _next_media(cue)
            first_slice = False
            seg_out = seg_dir / f"seg_{seg_counter:03d}.mp4"
            if src and src.exists():
                src_dur = get_media_duration(src)
                # Loop clip cleanly if needed for sub-slice while staying below max_static_sec
                if src_dur >= slice_dur:
                    run_ffmpeg(
                        [
                            "-i", str(src),
                            "-t", f"{slice_dur:.3f}",
                            "-vf", f"scale={width}:{height},fps={fps},format=yuv420p",
                            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                            str(seg_out),
                        ],
                        logger=logger,
                    )
                else:
                    run_ffmpeg(
                        [
                            "-stream_loop", "-1",
                            "-i", str(src),
                            "-t", f"{slice_dur:.3f}",
                            "-vf", f"scale={width}:{height},fps={fps},format=yuv420p",
                            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                            str(seg_out),
                        ],
                        logger=logger,
                    )
            else:
                run_ffmpeg(
                    [
                        "-f", "lavfi",
                        "-i", f"color=c=0x090B16:s={width}x{height}:r={fps}",
                        "-t", f"{slice_dur:.3f}",
                        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                        "-pix_fmt", "yuv420p",
                        str(seg_out),
                    ],
                    logger=logger,
                )
            segments.append(seg_out)
            seg_counter += 1
            remaining -= slice_dur

    # Pro-level smooth + pop-up xfade transitions between segments (fallback cleanly to concat copy)
    xfade_used = False
    if 2 <= len(segments) <= 36:
        try:
            xfade_dur = 0.28
            durs = [max(0.6, get_media_duration(s)) for s in segments]
            if all(d > xfade_dur * 2.2 for d in durs):
                transitions = (
                    "zoomin",
                    "smoothleft",
                    "circleopen",
                    "slideup",
                    "radial",
                    "smoothright",
                    "squeezeh",
                    "dissolve",
                    "wipeleft",
                    "pixelize",
                    "squeezev",
                    "wiperight",
                    "fade",
                )
                args: list[str] = []
                for s in segments:
                    args.extend(["-i", str(s)])
                fc_parts: list[str] = []
                for i in range(len(segments)):
                    pad_tail = xfade_dur if i < len(segments) - 1 else 0.0
                    if pad_tail > 0:
                        fc_parts.append(f"[{i}:v]tpad=stop_mode=clone:stop_duration={pad_tail:.2f},setpts=PTS-STARTPTS[p{i}]")
                    else:
                        fc_parts.append(f"[{i}:v]setpts=PTS-STARTPTS[p{i}]")
                cur = "[p0]"
                offset = durs[0]
                for i in range(1, len(segments)):
                    tr = transitions[(i - 1) % len(transitions)]
                    nxt = f"[x{i}]" if i < len(segments) - 1 else "[vout]"
                    fc_parts.append(
                        f"{cur}[p{i}]xfade=transition={tr}:duration={xfade_dur:.2f}:offset={offset:.3f}{nxt}"
                    )
                    cur = nxt
                    offset += durs[i]
                run_ffmpeg(
                    [
                        *args,
                        "-filter_complex", ";".join(fc_parts),
                        "-map", "[vout]",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                        "-pix_fmt", "yuv420p",
                        str(out_mp4),
                    ],
                    logger=logger,
                    timeout=300,
                )
                xfade_used = out_mp4.exists() and out_mp4.stat().st_size > 10_000
                if xfade_used:
                    logger.info("Applied pro xfade transitions across %d visual segments.", len(segments))
        except Exception as exc:
            logger.warning("xfade transition fallback to clean concat: %s", exc)
            xfade_used = False

    if not xfade_used:
        concat_txt = seg_dir / "concat.txt"
        with concat_txt.open("w", encoding="utf-8") as f:
            for seg in segments:
                safe_p = str(seg.resolve()).replace("\\", "/").replace("'", r"'\''")
                f.write(f"file '{safe_p}'\n")

        run_ffmpeg(
            [
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_txt),
                "-c", "copy",
                str(out_mp4),
            ],
            logger=logger,
        )
    return out_mp4


def _split_subtitle_chunks(text: str, words_per_chunk: int = 4) -> list[str]:
    words = (text or "").strip().split()
    if not words:
        return []
    chunks = [
        " ".join(words[i : i + words_per_chunk])
        for i in range(0, len(words), words_per_chunk)
    ]
    return chunks


def _draw_ui_overlay_image(
    width: int,
    height: int,
    badge_text: str,
    subtitle_chunk: str,
    feedback_headline: str,
    feedback_body: str,
    show_feedback_card: bool,
    palette: dict[str, str],
    sub_font_size: int,
    preferred_font: str,
    show_outro_cta: bool = False,
    backdrop_word: str = "",
) -> Image.Image:
    """Render neo-noir investigative documentary overlay (Flint_studio_07 / Vox aesthetic)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    # Subtle radial cinema vignette around edges for instant investigative depth
    img.alpha_composite(_get_vignette_layer(width, height))
    d = ImageDraw.Draw(img, "RGBA")
    is_vertical = height > width

    c_acc1 = hex_to_rgb(palette.get("accent_primary", "#D91E18"))
    c_acc2 = hex_to_rgb(palette.get("accent_secondary", "#FFD43B"))
    c_cyan = hex_to_rgb(palette.get("accent_cyan", "#00E5FF"))

    # Giant ghosted condensed backdrop headline on HOOK / FAN REACTION scenes (3-layer depth feel!)
    if backdrop_word and not is_vertical and (show_feedback_card or badge_text == "BREAKING UPDATE"):
        gw_font = _load_font(176, preferred=preferred_font, devanagari=False)
        gw = backdrop_word.upper()[:14]
        gb = d.textbbox((0, 0), gw, font=gw_font)
        gx = (width - (gb[2] - gb[0])) // 2
        gy = int(height * 0.09)
        d.text((gx, gy), gw, font=gw_font, fill=(255, 255, 255, 28))

    # Top & bottom razor-thin editorial bars
    d.rectangle([0, 0, width, 6], fill=(*c_acc1, 245))
    d.rectangle([0, height - 8, width, height], fill=(*c_acc1, 245))
    d.rectangle([0, height - 8, int(width * 0.25), height], fill=(*c_acc2, 255))

    # Chapter Badge ("BREAKING UPDATE", "FAN REACTION", etc.) — sharp crimson Vox/doc tag
    if badge_text:
        b_font = _load_font(32 if is_vertical else 27, preferred=preferred_font, devanagari=_has_devanagari(badge_text))
        bb = d.textbbox((0, 0), badge_text, font=b_font)
        bw = bb[2] - bb[0] + 58
        bh = bb[3] - bb[1] + 22
        bx = 38 if is_vertical else 52
        by = 206 if is_vertical else 44
        d.rectangle([bx + 4, by + 5, bx + bw + 4, by + bh + 5], fill=(0, 0, 0, 165))
        d.rectangle([bx, by, bx + bw, by + bh], fill=(*c_acc1, 250))
        d.ellipse([bx + 16, by + bh // 2 - 6, bx + 28, by + bh // 2 + 6], fill=(255, 255, 255, 255))
        d.text((bx + 38, by + 8), badge_text, font=b_font, fill=(255, 255, 255, 255))

    # Frosted white YouTube Outro CTA Pill (matches Flint_studio_07 0:33-0:35 reference!)
    if show_outro_cta:
        pw = 520 if not is_vertical else 580
        ph = 96
        px0 = (width - pw) // 2 if not is_vertical else (width - pw) // 2 - 36
        py0 = int(height * (0.34 if is_vertical else 0.16))
        d.rounded_rectangle([px0 + 4, py0 + 8, px0 + pw + 4, py0 + ph + 8], radius=ph // 2, fill=(0, 0, 0, 145))
        d.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=ph // 2, fill=(248, 249, 252, 236))
        cta_font = _load_font(30, preferred=preferred_font, devanagari=False)

        def _draw_centered_in(box: tuple[int, int, int, int], text: str, fill_c: tuple[int, int, int, int]) -> None:
            tb = d.textbbox((0, 0), text, font=cta_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = box[0] + (box[2] - box[0] - tw) // 2 - tb[0]
            ty = box[1] + (box[3] - box[1] - th) // 2 - tb[1]
            d.text((tx, ty), text, font=cta_font, fill=fill_c)

        sx0, sy0, sx1, sy1 = px0 + int(pw * 0.27), py0 + 16, px0 + int(pw * 0.73), py0 + ph - 16
        d.rounded_rectangle([sx0, sy0, sx1, sy1], radius=32, fill=(220, 24, 38, 255))
        _draw_centered_in((px0 + 12, py0, sx0, py0 + ph), "LIKE", (28, 32, 42, 255))
        _draw_centered_in((sx0, sy0, sx1, sy1), "SUBSCRIBE", (255, 255, 255, 255))
        _draw_centered_in((sx1, py0, px0 + pw - 12, py0 + ph), "BELL", (28, 32, 42, 255))

    # Case-File / YouTube-Comment Fan Feedback Card (investigative corkboard dark card)
    if show_feedback_card and (feedback_headline or feedback_body):
        card_w = int(width * (0.86 if is_vertical else 0.56))
        card_h = int(height * (0.24 if is_vertical else 0.34))
        cx0 = (width - card_w) // 2 if is_vertical else 68
        cy0 = int(height * (0.24 if is_vertical else 0.27))

        d.rectangle([cx0 + 10, cy0 + 14, cx0 + card_w + 10, cy0 + card_h + 14], fill=(0, 0, 0, 195))
        d.rectangle([cx0, cy0, cx0 + card_w, cy0 + card_h], fill=(12, 14, 22, 242), outline=(*c_acc1, 225), width=4)
        # Red pushpin / evidence bar accent
        d.rectangle([cx0, cy0, cx0 + card_w, cy0 + 10], fill=(*c_acc1, 255))
        av_r = 22
        av_cx = cx0 + 50
        av_cy = cy0 + 68
        d.ellipse([av_cx - av_r, av_cy - av_r, av_cx + av_r, av_cy + av_r], fill=(*c_cyan, 235))
        ic_font = _load_font(24, preferred=preferred_font, devanagari=False)
        d.text((av_cx - 9, av_cy - 14), "@", font=ic_font, fill=(10, 12, 22, 255))

        h_font = _load_font(38 if is_vertical else 35, preferred=preferred_font, devanagari=_has_devanagari(feedback_headline))
        b_font = _load_font(33 if is_vertical else 29, preferred=preferred_font, devanagari=_has_devanagari(feedback_body))
        head = (feedback_headline or "VIEWER COMMENT PULSE").upper()[:36]
        d.text((cx0 + 84, cy0 + 48), head, font=h_font, fill=(*c_acc2, 255))

        body_wrap = textwrap.wrap(feedback_body or "Anime fans are buzzing about this huge update!", width=34 if is_vertical else 40)[:4]
        yy = cy0 + 114
        for line in body_wrap:
            d.text((cx0 + 30, yy), line, font=b_font, fill=(244, 247, 255, 255))
            yy += 46

    # Sharp Crimson Highlight Strip Subtitles (Vox / Flint_studio_07 signature look!)
    if subtitle_chunk:
        use_dev = _has_devanagari(subtitle_chunk)
        s_font = _load_font(sub_font_size, preferred=preferred_font, devanagari=use_dev)
        wrapped = textwrap.wrap(subtitle_chunk.upper(), width=22 if is_vertical else 44)[:2]
        line_heights = []
        line_widths = []
        for ln in wrapped:
            lb = d.textbbox((0, 0), ln, font=s_font, stroke_width=4)
            line_widths.append(lb[2] - lb[0])
            line_heights.append(lb[3] - lb[1])

        sub_center_x = int(width * (0.45 if is_vertical else 0.50))
        y_center = int(height * (0.715 if is_vertical else 0.875))
        total_h = sum(line_heights) + max(0, len(wrapped) - 1) * 14
        yy = y_center - total_h // 2
        for idx, ln in enumerate(wrapped):
            lw = line_widths[idx]
            lh = line_heights[idx]
            pad_x, pad_y = 22, 10
            strip_x0 = max(24, sub_center_x - lw // 2 - pad_x)
            strip_x1 = min(width - (156 if is_vertical else 40), sub_center_x + lw // 2 + pad_x)
            # Line 1: signature crimson strip; Line 2: dark charcoal strip w/ gold text
            bg_col = (*c_acc1, 242) if idx == 0 else (12, 14, 22, 238)
            txt_col = (255, 255, 255, 255) if idx == 0 else (*c_acc2, 255)
            d.rectangle([strip_x0 + 5, yy - pad_y + 6, strip_x1 + 5, yy + lh + pad_y + 6], fill=(0, 0, 0, 175))
            d.rectangle([strip_x0, yy - pad_y, strip_x1, yy + lh + pad_y], fill=bg_col)
            tx = (strip_x0 + strip_x1) // 2 - lw // 2
            d.text((tx, yy), ln, font=s_font, fill=txt_col, stroke_width=3, stroke_fill=(0, 0, 0, 220))
            yy += lh + 26

    return img


def _render_ui_subtitle_overlay_mov(
    timed_scenes: list[dict[str, Any]],
    scene_lookup: dict[int, dict[str, Any]],
    width: int,
    height: int,
    fps: int,
    total_dur: float,
    palette: dict[str, str],
    sub_font_size: int,
    preferred_font: str,
    out_mov: Path,
) -> Path:
    """Render UI badges, feedback cards, and chunked subtitles as a transparent qtrle .mov."""
    # Pre-build timed display states so each state is rendered with Pillow only ONCE
    states: list[tuple[float, float, bytes]] = []
    for s_idx, ts in enumerate(timed_scenes, start=1):
        sid = int(ts["scene_id"])
        sc = scene_lookup.get(sid, {})
        s_start = float(ts["start"])
        s_end = float(ts["end"])
        badge_raw = str(sc.get("chapter_badge", "ANIME UPDATE")).upper()
        seg_raw = str(sc.get("segment", "UPDATE")).upper()
        subtitle = str(sc.get("subtitle_text", sc.get("narration_hindi", ""))).strip()
        narration = str(sc.get("narration_hindi", "")).strip()
        is_last_sc = ts is timed_scenes[-1]
        is_vert = height > width
        low_txt = f"{narration} {subtitle}".lower()
        if is_last_sc or seg_raw in ("OUTRO", "CTA", "SUBSCRIBE", "ENDING") or any(w in low_txt for w in ("subscribe", "bell icon")):
            badge = "SUBSCRIBE" if ("subscribe" in low_txt or "सब्सक्राइब" in low_txt) else "OUTRO"
        elif seg_raw == "HOOK":
            badge = "BREAKING UPDATE"
        elif badge_raw == "DEEP DIVE" and is_vert:
            badge = "ANIME UPDATE"
        else:
            badge = badge_raw
        is_fb = str(sc.get("visual_cue", "")).upper() == "FEEDBACK_CARD"
        fb_h = str(sc.get("feedback_card_headline", "")).strip()
        fb_b = str(sc.get("feedback_card_body", "")).strip()

        chunks = _split_subtitle_chunks(subtitle, words_per_chunk=4 if height > width else 7)
        if not chunks:
            chunks = [""]
        chunk_dur = max(0.35, (s_end - s_start) / float(len(chunks)))
        for c_idx, chunk in enumerate(chunks):
            cs = s_start + c_idx * chunk_dur
            ce = s_end if c_idx == len(chunks) - 1 else min(s_end, cs + chunk_dur)
            bg_word = "BREAKING" if seg_raw == "HOOK" else ("FAN PULSE" if is_fb else "")
            rgba_bytes = _draw_ui_overlay_image(
                width=width,
                height=height,
                badge_text=badge,
                subtitle_chunk=chunk,
                feedback_headline=fb_h,
                feedback_body=fb_b,
                show_feedback_card=is_fb,
                palette=palette,
                sub_font_size=sub_font_size,
                preferred_font=preferred_font,
                show_outro_cta=(badge == "SUBSCRIBE"),
                backdrop_word=bg_word,
            ).tobytes()
            states.append((cs, ce, rgba_bytes))

    n_frames = max(1, int(math.ceil(total_dur * fps)))
    blank = Image.new("RGBA", (width, height), (0, 0, 0, 0)).tobytes()

    ffmpeg = require_ffmpeg()
    cmd = [
        ffmpeg,
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgba",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "qtrle",
        "-pix_fmt", "argb",
        str(out_mov),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    state_idx = 0
    try:
        for f_idx in range(n_frames):
            sec = f_idx / float(fps)
            while state_idx < len(states) - 1 and sec >= states[state_idx][1]:
                state_idx += 1
            if states and states[state_idx][0] <= sec <= states[state_idx][1] + 0.05:
                proc.stdin.write(states[state_idx][2])
            else:
                proc.stdin.write(blank)
        proc.stdin.close()
        stderr = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"UI overlay encode failed ({rc}): {stderr.decode('utf-8', 'replace')[-600:]}")
    except Exception:
        proc.kill()
        raise
    return out_mov


def render_final_video(
    plan_path: Path = CURRENT_PLAN_PATH,
    timings_path: Path = SCENE_TIMINGS_PATH,
    manifest_path: Path = MEDIA_MANIFEST_PATH,
    voiceover_path: Path = VOICEOVER_PATH,
    avatar_overlay_path: Optional[Path] = AVATAR_OVERLAY_PATH,
    video_format: Optional[str] = None,
) -> tuple[Path, Path]:
    """Composite visual, UI, avatar, subtitle, and ducked audio layers into final MP4 + metadata JSON."""
    ensure_workspace()
    config = load_config()
    plan = load_json(plan_path)
    timings = load_json(timings_path)
    manifest = load_json(manifest_path)
    style = load_json(STYLE_CONFIG_PATH, default={})

    fmt_name = video_format or plan.get("video_format") or config.get("video", {}).get("default_format", "shorts")
    fmt_cfg = config["video"]["formats"][fmt_name]
    width = int(fmt_cfg["width"])
    height = int(fmt_cfg["height"])
    fps = int(fmt_cfg.get("fps", 30))
    max_static_sec = float(config.get("video", {}).get("max_static_visual_sec", 4.5))
    video_bitrate = str(config.get("video", {}).get("video_bitrate", "6000k"))
    audio_bitrate = str(config.get("video", {}).get("audio_bitrate", "192k"))
    preset = str(config.get("video", {}).get("preset", "medium"))

    aesthetic = config.get("aesthetic", {})
    palette = style.get("color_palette") or {
        "accent_primary": aesthetic.get("accent_primary", "#FF2E54"),
        "accent_secondary": aesthetic.get("accent_secondary", "#FFC83D"),
        "accent_cyan": aesthetic.get("accent_cyan", "#00E5FF"),
    }
    preferred_font = str(aesthetic.get("font_path", ""))
    sub_font_size = int(
        aesthetic.get(
            "subtitle_font_size_shorts" if fmt_name == "shorts" else "subtitle_font_size_documentary",
            56 if fmt_name == "shorts" else 44,
        )
    )

    timed_scenes = timings.get("scenes") or []
    total_dur = float(timings.get("total_duration_sec", get_media_duration(voiceover_path)))
    if not timed_scenes or total_dur <= 0.1:
        raise RuntimeError("Invalid scene timings or voiceover duration.")
    scene_lookup = {int(s["scene_id"]): s for s in plan.get("scenes", [])}

    # Layer 1 & 2: Dark documentary base + 2-4s copyright-safe clips/stills
    base_video = TEMP_ASSETS_DIR / "base_visual_track.mp4"
    logger.info("Building base visual track (%.2fs @ %dx%d)...", total_dur, width, height)
    _build_base_visual_track(
        timed_scenes, scene_lookup, manifest, width, height, fps, max_static_sec, base_video
    )

    # Layer 3 & 5: UI badges, feedback cards & animated subtitles
    ui_mov = TEMP_ASSETS_DIR / "ui_subtitles_overlay.mov"
    logger.info("Rendering documentary UI badges, feedback cards & Hinglish subtitles...")
    _render_ui_subtitle_overlay_mov(
        timed_scenes,
        scene_lookup,
        width,
        height,
        fps,
        total_dur,
        palette,
        sub_font_size,
        preferred_font,
        ui_mov,
    )

    # Audio BGM (user-provided or auto-synthesized dark documentary ambient bed)
    audio_cfg = config.get("audio", {})
    bgm_candidate = BASE_DIR / str(audio_cfg.get("bgm_path", "raw_clips/bgm.mp3"))
    bgm_path: Optional[Path] = None
    if bgm_candidate.exists():
        bgm_path = bgm_candidate
    elif audio_cfg.get("auto_generate_bgm", True):
        bgm_path = TEMP_ASSETS_DIR / "auto_bgm.wav"
        generate_ambient_bgm(bgm_path, duration_sec=total_dur)

    has_avatar = bool(avatar_overlay_path and avatar_overlay_path.exists())
    slug = slugify(plan.get("title", "anime_news"))
    out_mp4 = GENERATED_VIDEOS_DIR / f"{slug}.mp4"
    out_meta = GENERATED_VIDEOS_DIR / f"{slug}.json"

    # Build strict z-order FFmpeg filtergraph:
    #   [0:v] base clips/stills -> [3:v] avatar overlay (optional) -> [ui] badges/cards/subtitles
    inputs: list[str] = [
        "-i", str(base_video),
        "-i", str(voiceover_path),
    ]
    filter_parts: list[str] = []
    cur_v = "0:v"
    next_idx = 2

    if has_avatar:
        inputs.extend(["-i", str(avatar_overlay_path)])
        av_idx = next_idx
        next_idx += 1
        filter_parts.append(f"[{cur_v}][{av_idx}:v]overlay=0:0:eof_action=pass[v_av]")
        cur_v = "v_av"

    inputs.extend(["-i", str(ui_mov)])
    ui_idx = next_idx
    next_idx += 1
    filter_parts.append(f"[{cur_v}][{ui_idx}:v]overlay=0:0:eof_action=pass,format=yuv420p[v_final]")

    # Audio mixing with sidechain ducking under Hindi voiceover
    if bgm_path and bgm_path.exists():
        bgm_db = float(audio_cfg.get("bgm_volume_db", -22.0))
        duck_ratio = float(audio_cfg.get("duck_ratio", 6.0))
        duck_thresh = float(audio_cfg.get("duck_threshold", 0.025))
        inputs.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        bgm_idx = next_idx
        filter_parts.append(
            f"[1:a]aresample=44100,aformat=channel_layouts=stereo,asplit=2[vo_sc][vo_main];"
            f"[{bgm_idx}:a]aresample=44100,aformat=channel_layouts=stereo,volume={bgm_db:.1f}dB,atrim=0:{total_dur:.3f}[bgm_raw];"
            f"[bgm_raw][vo_sc]sidechaincompress=threshold={duck_thresh}:ratio={duck_ratio}:attack=20:release=320[bgm_duck];"
            f"[vo_main][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2,alimiter=limit=0.95[a_final]"
        )
    else:
        filter_parts.append("[1:a]aresample=44100,aformat=channel_layouts=stereo,alimiter=limit=0.95[a_final]")

    logger.info("Compositing final MP4 -> %s", out_mp4.name)
    run_ffmpeg(
        [
            *inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[v_final]",
            "-map", "[a_final]",
            "-t", f"{total_dur:.3f}",
            "-c:v", str(config.get("video", {}).get("video_codec", "libx264")),
            "-preset", preset,
            "-b:v", video_bitrate,
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-c:a", str(config.get("video", {}).get("audio_codec", "aac")),
            "-b:a", audio_bitrate,
            "-ar", "44100",
            str(out_mp4),
        ],
        logger=logger,
        timeout=600,
    )

    # Refresh YouTube SEO metadata with REAL voiceover scene timings/chapters
    news_doc = load_json(BASE_DIR / "current_news.json", default={})
    seo = generate_seo_metadata(
        plan=plan,
        news=news_doc,
        config=config,
        timed_scenes=timed_scenes,
    )
    metadata = {
        "rendered_at": utc_now_iso(),
        "video_path": str(out_mp4),
        "voiceover_path": str(voiceover_path),
        "thumbnail_path": str(THUMBNAIL_PATH) if THUMBNAIL_PATH.exists() else None,
        "video_format": fmt_name,
        "resolution": f"{width}x{height}",
        "fps": fps,
        "duration_sec": round(total_dur, 2),
        "title": seo["title"],
        "description": seo["description"],
        "tags": seo["tags"],
        "hashtags": seo["hashtags"],
        "chapters": seo["chapters"],
        "categoryId": plan.get("categoryId", "24"),
        "privacyStatus": plan.get("privacyStatus", config.get("youtube", {}).get("privacy_status", "private")),
        "publishAt": plan.get("publishAt") or None,
        "defaultLanguage": config.get("youtube", {}).get("default_language", "hi"),
        "madeForKids": bool(config.get("youtube", {}).get("made_for_kids", False)),
        "source_news_title": plan.get("source_news_title", ""),
        "source_news_url": plan.get("source_news_url", ""),
    }
    save_json(out_meta, metadata)
    logger.info(
        "Final video exported: %s (%.2f MB, %.1fs) | Metadata: %s",
        out_mp4.name,
        out_mp4.stat().st_size / (1024 * 1024),
        total_dur,
        out_meta.name,
    )
    return out_mp4, out_meta


if __name__ == "__main__":
    vid, meta = render_final_video()
    logger.info("Render complete: %s | %s", vid, meta)
