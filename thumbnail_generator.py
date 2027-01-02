"""Module 8: thumbnail_generator.py

Generates a PRO, high-CTR 1280x720 (<2MB) YouTube thumbnail strictly for
LONG-FORM documentary videos (`generated_videos/thumbnail.jpg`).
Shorts (`video_format == "shorts"`) automatically skip custom thumbnail creation!

Design (free Pillow + dynamic news-theme styling — NO boxy template borders):
  - Full-bleed high-contrast anime key visual with cinematic color pop & sharpness
  - Optional slanted secondary-scene collage strip when multiple official stills exist
  - Dynamic news-theme color & pill badge (e.g. "SEASON 3", "OFFICIAL", "RELEASE DATE",
    "EXPLAINED", "BREAKING") derived directly from the headline & plan
  - Soft editorial left-side vignette scrim (no harsh dark rectangle)
  - Massive mobile-readable 2-3 line magazine headline with 3-layer depth (ambient glow,
    hard offset drop shadow, crisp white + gold/crimson power words)
  - Tasteful rim-lit host cutout tucked neatly in bottom-right so anime art stays the hero
"""

from __future__ import annotations

import math
import random
import re
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from avatar_animator import ensure_avatar_sprites
from utils import (
    AVATAR_DIR,
    CURRENT_PLAN_PATH,
    MEDIA_MANIFEST_PATH,
    STYLE_CONFIG_PATH,
    THUMBNAIL_PATH,
    ensure_workspace,
    find_display_font,
    get_logger,
    hex_to_rgb,
    load_config,
    load_json,
)

logger = get_logger("thumbnail_generator")

THUMB_W = 1280
THUMB_H = 720
MAX_BYTES = 1_950_000  # Safely under YouTube's 2MB custom thumbnail limit


def _cover_crop(img: Image.Image, target_w: int, target_h: int, focus_x: float = 0.5, focus_y: float = 0.35) -> Image.Image:
    src_w, src_h = img.size
    scale = max(target_w / float(src_w), target_h / float(src_h))
    nw = int(round(src_w * scale))
    nh = int(round(src_h * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    max_l = max(0, nw - target_w)
    max_t = max(0, nh - target_h)
    left = int(round(max_l * max(0.0, min(1.0, focus_x))))
    top = int(round(max_t * max(0.0, min(1.0, focus_y))))
    return resized.crop((left, top, left + target_w, top + target_h))


def _load_font(size: int, preferred: str = "") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = find_display_font(preferred=preferred, require_devanagari=False)
    if fp:
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _detect_news_theme(plan: dict[str, Any], default_acc1: tuple[int, int, int], default_acc2: tuple[int, int, int]) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    """Choose dynamic badge text & accent mood matching the actual anime news story."""
    blob = " ".join([
        str(plan.get("title", "")),
        str(plan.get("source_news_title", "")),
        str(plan.get("topic_summary", "")),
        str(plan.get("thumbnail_concept", "")),
    ]).lower()

    if any(k in blob for k in ("season 3", "season 4", "season 2", "final season", "sequel", "returns", "comeback")):
        return "CONFIRMED", (255, 42, 78), (255, 212, 59)
    if any(k in blob for k in ("trailer", "pv", "teaser", "preview", "promo")):
        return "NEW TRAILER", (255, 65, 54), (0, 229, 255)
    if any(k in blob for k in ("release date", "airs", "premiere", "july", "october", "april", "january", "2027", "2026")):
        return "RELEASE DATE", (255, 119, 0), (255, 225, 86)
    if any(k in blob for k in ("delay", "postpone", "cancelled", "hiatus", "sad", "shock", "death", "controversy")):
        return "BIG SHOCK", (220, 20, 60), (255, 255, 255)
    if any(k in blob for k in ("movie", "film", "theatrical", "cinema")):
        return "NEW MOVIE", (168, 85, 247), (255, 212, 59)
    if any(k in blob for k in ("list", "lineup", "simulcast", "ranking", "top ", "explained", "deep dive")):
        return "FULL BREAKDOWN", (0, 198, 255), (255, 212, 59)
    return "BREAKING NEWS", default_acc1, default_acc2


def _collect_distinct_stills(manifest: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    hero_str = str(manifest.get("hero_still", "")).strip()
    if hero_str and Path(hero_str).exists():
        paths.append(Path(hero_str))
        seen.add(str(Path(hero_str).resolve()))
    for item in (manifest.get("still_zooms") or []):
        ip = str(item.get("image_path", "")).strip()
        if not ip:
            continue
        p = Path(ip)
        if p.exists() and not p.name.startswith("backdrop_still_"):
            rp = str(p.resolve())
            if rp not in seen:
                paths.append(p)
                seen.add(rp)
    for ip in (manifest.get("raw_images") or []):
        p = Path(str(ip))
        if p.exists() and not p.name.startswith("backdrop_still_"):
            rp = str(p.resolve())
            if rp not in seen:
                paths.append(p)
                seen.add(rp)
    return paths


def _smart_headline_lines(plan: dict[str, Any]) -> list[str]:
    raw = str(plan.get("thumbnail_concept") or "").strip().upper()
    raw = re.sub(r"[^A-Z0-9\!\?\&\'\:\-\s]", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    words = raw.split()
    if not words:
        title_words = re.findall(r"[A-Za-z0-9']+", str(plan.get("source_news_title") or plan.get("title") or "HUGE ANIME NEWS"))
        words = [w.upper() for w in title_words[:4]]
    words = words[:4]
    if len(words) == 1:
        return words
    if len(words) == 2:
        return [words[0], words[1]]
    if len(words) == 3:
        return [f"{words[0]} {words[1]}", words[2]]
    return [f"{words[0]} {words[1]}", f"{words[2]} {words[3]}"]


def generate_thumbnail(
    plan_path: Path = CURRENT_PLAN_PATH,
    manifest_path: Path = MEDIA_MANIFEST_PATH,
    output_path: Path = THUMBNAIL_PATH,
    video_format: Optional[str] = None,
) -> Optional[Path]:
    """Create pro 1280x720 (<2MB) documentary thumbnail (returns None for Shorts!)."""
    ensure_workspace()
    config = load_config()
    plan = load_json(plan_path, default={})
    fmt = str(video_format or plan.get("video_format") or config.get("video", {}).get("default_format", "shorts")).lower()

    if fmt == "shorts":
        logger.info("Shorts format detected — skipping custom thumbnail generation (as configured).")
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        return None

    style = load_json(STYLE_CONFIG_PATH, default={})
    manifest = load_json(manifest_path, default={})

    palette = style.get("color_palette", {})
    aesthetic = config.get("aesthetic", {})
    c_top = hex_to_rgb(palette.get("bg_top", aesthetic.get("bg_top", "#080B14")))
    default_acc1 = hex_to_rgb(palette.get("accent_primary", aesthetic.get("accent_primary", "#FF2E54")))
    default_acc2 = hex_to_rgb(palette.get("accent_secondary", aesthetic.get("accent_secondary", "#FFD43B")))
    preferred_font = aesthetic.get("font_path", "")

    badge_text, c_acc1, c_acc2 = _detect_news_theme(plan, default_acc1, default_acc2)
    stills = _collect_distinct_stills(manifest)

    # 1. Full-bleed vibrant hero anime artwork (shifted slightly right so face/action shines!)
    if stills:
        bg_raw = Image.open(stills[0]).convert("RGB")
        # Place anime artwork crisp on the right 72% over blurred dramatic backing for zero awkward crops
        blur_base = _cover_crop(bg_raw, THUMB_W, THUMB_H, focus_x=0.5, focus_y=0.35)
        blur_base = blur_base.filter(ImageFilter.GaussianBlur(radius=22))
        blur_base = ImageEnhance.Brightness(blur_base).enhance(0.45)
        blur_base = ImageEnhance.Color(blur_base).enhance(1.25)

        hero = _cover_crop(bg_raw, int(THUMB_W * 0.78), THUMB_H, focus_x=0.55, focus_y=0.25)
        hero = ImageEnhance.Contrast(hero).enhance(1.18)
        hero = ImageEnhance.Color(hero).enhance(1.22)
        hero = ImageEnhance.Sharpness(hero).enhance(1.25)

        # Feather left edge of hero into blurred base seamlessly
        mask = Image.new("L", hero.size, 255)
        md = ImageDraw.Draw(mask)
        fade_w = 240
        for x in range(fade_w):
            a = int(255 * ((x / float(fade_w)) ** 1.45))
            md.line([(x, 0), (x, THUMB_H)], fill=a)
        canvas = blur_base.convert("RGBA")
        canvas.paste(hero.convert("RGBA"), (THUMB_W - hero.width, 0), mask)
    else:
        canvas = Image.new("RGBA", (THUMB_W, THUMB_H), (*c_top, 255))

    # 2. Optional sleek diagonal second-scene slice when >=2 distinct official stills exist
    if len(stills) >= 2:
        sec_raw = Image.open(stills[1]).convert("RGB")
        sec = _cover_crop(sec_raw, 420, THUMB_H, focus_x=0.5, focus_y=0.28)
        sec = ImageEnhance.Contrast(sec).enhance(1.20)
        sec = ImageEnhance.Color(sec).enhance(1.15)
        slice_mask = Image.new("L", (THUMB_W, THUMB_H), 0)
        smd = ImageDraw.Draw(slice_mask)
        smd.polygon([(955, 0), (THUMB_W, 0), (THUMB_W, THUMB_H), (835, THUMB_H)], fill=165)
        sec_layer = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
        sec_layer.paste(sec.convert("RGBA"), (THUMB_W - 420, 0))
        sec_layer.putalpha(slice_mask)
        canvas = Image.alpha_composite(canvas, sec_layer)

        # Crisp glowing white/accent slash separator
        slash = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
        sld = ImageDraw.Draw(slash)
        sld.line([(955, 0), (835, THUMB_H)], fill=(*c_acc2, 230), width=6)
        canvas = Image.alpha_composite(canvas, slash)

    # 3. Soft editorial vignette scrim on left + separate smooth bottom fade (zero horizontal seam!)
    left_scrim = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
    lsd = ImageDraw.Draw(left_scrim)
    fade_x_end = int(THUMB_W * 0.72)
    for x in range(0, fade_x_end, 2):
        t = x / float(fade_x_end)
        alpha = int(238 * ((1.0 - t) ** 1.35))
        lsd.line([(x, 0), (x, THUMB_H)], fill=(c_top[0], c_top[1], c_top[2], alpha), width=2)
    canvas = Image.alpha_composite(canvas, left_scrim)

    bot_scrim = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
    bsd = ImageDraw.Draw(bot_scrim)
    fade_y_start = THUMB_H - 220
    for y in range(fade_y_start, THUMB_H, 2):
        t = (y - fade_y_start) / 220.0
        bsd.line([(0, y), (THUMB_W, y)], fill=(4, 6, 12, int(170 * (t ** 1.3))), width=2)
    canvas = Image.alpha_composite(canvas, bot_scrim)

    # 4. Cinematic rim glow + energy sparks behind text & subject
    glow_fx = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_fx)
    gd.ellipse([-120, 120, 620, 680], fill=(*c_acc1, 78))
    gd.ellipse([860, 200, 1380, 780], fill=(*c_acc2, 58))
    glow_fx = glow_fx.filter(ImageFilter.GaussianBlur(radius=95))
    canvas = Image.alpha_composite(canvas, glow_fx)

    # 5. Subtle rim-lit host cutout tucked neatly bottom-right (anime artwork stays the star!)
    sprites = ensure_avatar_sprites(
        AVATAR_DIR,
        auto_create=bool(config.get("avatar", {}).get("auto_create_placeholders", True)),
    )
    av_path = sprites.get("shocked") or sprites.get("excited") or sprites.get("talking") or sprites.get("idle")
    if av_path and av_path.exists():
        av = Image.open(av_path).convert("RGBA")
        # Crop transparent padding so scale is predictable
        bbox_a = av.getbbox()
        if bbox_a:
            av = av.crop(bbox_a)
        target_h = int(THUMB_H * 0.62)
        target_w = int(av.width * (target_h / float(av.height)))
        av = av.resize((target_w, target_h), Image.Resampling.LANCZOS)
        ax = THUMB_W - target_w - 22
        ay = THUMB_H - target_h + 10

        sil = Image.new("RGBA", av.size, (*c_acc1, 220))
        sil.putalpha(av.getchannel("A"))
        rim = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
        rim.paste(sil, (ax - 5, ay - 3), sil)
        rim = rim.filter(ImageFilter.GaussianBlur(radius=14))
        canvas = Image.alpha_composite(canvas, rim)
        canvas.alpha_composite(av, dest=(ax, ay))

    # 6. Dynamic news-theme pill badge (top-left, crisp live indicator dot)
    draw = ImageDraw.Draw(canvas, "RGBA")
    b_font = _load_font(31, preferred_font)
    bb = draw.textbbox((0, 0), badge_text, font=b_font)
    bw = bb[2] - bb[0] + 62
    bh = bb[3] - bb[1] + 24
    bx, by = 58, 56
    # Shadow + pill
    draw.rounded_rectangle([bx + 4, by + 6, bx + bw + 4, by + bh + 6], radius=12, fill=(0, 0, 0, 150))
    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=12, fill=(*c_acc1, 250))
    draw.ellipse([bx + 18, by + bh // 2 - 7, bx + 32, by + bh // 2 + 7], fill=(255, 255, 255, 255))
    draw.text((bx + 42, by + 9), badge_text, font=b_font, fill=(255, 255, 255, 255))

    # 7. Ultra-bold mobile-readable 2-line magazine headline with 3-layer depth
    lines = _smart_headline_lines(plan)
    max_text_w = 720
    font_size = 136 if max(len(l) for l in lines) <= 10 else 114
    hl_font = _load_font(font_size, preferred_font)
    while font_size > 68:
        hl_font = _load_font(font_size, preferred_font)
        widest = max(draw.textbbox((0, 0), ln, font=hl_font, stroke_width=10)[2] for ln in lines)
        if widest <= max_text_w:
            break
        font_size -= 6

    line_colors = [(255, 255, 255, 255), (*c_acc2, 255)]
    y_cursor = 178 if len(lines) == 2 else 210
    text_glow = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
    tgd = ImageDraw.Draw(text_glow)
    tmp_y = y_cursor
    for idx, line in enumerate(lines):
        g_col = (*c_acc1, 120) if idx == 0 else (*c_acc2, 130)
        tgd.text((58, tmp_y), line, font=hl_font, fill=g_col, stroke_width=16, stroke_fill=g_col)
        lb = draw.textbbox((0, 0), line, font=hl_font)
        tmp_y += (lb[3] - lb[1]) + 28
    text_glow = text_glow.filter(ImageFilter.GaussianBlur(radius=18))
    canvas = Image.alpha_composite(canvas, text_glow)

    draw = ImageDraw.Draw(canvas, "RGBA")
    for idx, line in enumerate(lines):
        color = line_colors[idx % len(line_colors)]
        # Hard offset shadow for instant pop on phone screens
        draw.text(
            (66, y_cursor + 10),
            line,
            font=hl_font,
            fill=(0, 0, 0, 225),
            stroke_width=13,
            stroke_fill=(0, 0, 0, 225),
        )
        # Main crisp text
        draw.text(
            (58, y_cursor),
            line,
            font=hl_font,
            fill=color,
            stroke_width=9,
            stroke_fill=(8, 10, 18, 255),
        )
        lb = draw.textbbox((0, 0), line, font=hl_font)
        y_cursor += (lb[3] - lb[1]) + 28

    # 8. Sleek accent underline & channel signature (clean editorial finish — NO cheesy border!)
    sub_font = _load_font(27, preferred_font)
    ch_handle = str(config.get("channel", {}).get("handle", "@SugoivoxHindi"))
    draw.rectangle([58, THUMB_H - 90, 148, THUMB_H - 81], fill=(*c_acc2, 255))
    draw.rectangle([156, THUMB_H - 90, 198, THUMB_H - 81], fill=(*c_acc1, 255))
    draw.text((58, THUMB_H - 70), f"{ch_handle}  •  HINDI DOCUMENTARY", font=sub_font, fill=(240, 244, 252, 240))

    # 9. Tiny bottom accent bar across full width for YouTube dark/light feed polish
    draw.rectangle([0, THUMB_H - 10, THUMB_W, THUMB_H], fill=(*c_acc1, 245))

    # 10. Save JPEG strictly under 2MB
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = canvas.convert("RGB")
    for q in (95, 90, 84, 76, 68):
        rgb.save(output_path, "JPEG", quality=q, optimize=True)
        if output_path.stat().st_size <= MAX_BYTES:
            break

    logger.info(
        "PRO documentary thumbnail saved: %s (%.1f KB | badge=%s | stills=%d)",
        output_path.name,
        output_path.stat().st_size / 1024.0,
        badge_text,
        len(stills),
    )
    return output_path


if __name__ == "__main__":
    p = generate_thumbnail()
    logger.info("Thumbnail ready at %s", p)
