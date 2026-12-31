"""Module 8: thumbnail_generator.py

Generates a crisp 1280x720 (<2MB) high-contrast documentary YouTube thumbnail
(`generated_videos/thumbnail.jpg`) using Pillow:
  - High-contrast anime key visual background with dark cinematic gradient
  - Subtle halftone & speed-line texture + glowing documentary border
  - Talking/shocked/excited avatar cutout cleanly positioned on one side
  - Breaking badge + bold 2-4 word headline text (white/gold/red accent with
    thick outline and drop shadow) readable on mobile screens.
"""

from __future__ import annotations

import random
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


def _cover_crop(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_w, src_h = img.size
    scale = max(target_w / float(src_w), target_h / float(src_h))
    nw = int(round(src_w * scale))
    nh = int(round(src_h * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _load_font(size: int, preferred: str = "") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = find_display_font(preferred=preferred, require_devanagari=False)
    if fp:
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def generate_thumbnail(
    plan_path: Path = CURRENT_PLAN_PATH,
    manifest_path: Path = MEDIA_MANIFEST_PATH,
    output_path: Path = THUMBNAIL_PATH,
) -> Path:
    """Create 1280x720 (<2MB) high-contrast documentary thumbnail."""
    ensure_workspace()
    config = load_config()
    style = load_json(STYLE_CONFIG_PATH, default={})
    plan = load_json(plan_path, default={})
    manifest = load_json(manifest_path, default={})

    palette = style.get("color_palette", {})
    aesthetic = config.get("aesthetic", {})
    c_top = hex_to_rgb(palette.get("bg_top", aesthetic.get("bg_top", "#090B16")))
    c_acc1 = hex_to_rgb(palette.get("accent_primary", aesthetic.get("accent_primary", "#FF2E54")))
    c_acc2 = hex_to_rgb(palette.get("accent_secondary", aesthetic.get("accent_secondary", "#FFC83D")))
    preferred_font = aesthetic.get("font_path", "")

    # 1. Background anime key visual with moody contrast boost
    hero_path_str = manifest.get("hero_still", "")
    hero_path = Path(hero_path_str) if hero_path_str else None
    if hero_path and hero_path.exists():
        bg = Image.open(hero_path).convert("RGB")
        bg = _cover_crop(bg, THUMB_W, THUMB_H)
        bg = ImageEnhance.Contrast(bg).enhance(1.22)
        bg = ImageEnhance.Color(bg).enhance(1.18)
        bg = ImageEnhance.Brightness(bg).enhance(0.76)
    else:
        bg = Image.new("RGB", (THUMB_W, THUMB_H), c_top)

    canvas = bg.convert("RGBA")

    # 2. Directional dark cinematic gradient (heavy left side for bold mobile-readable text)
    grad = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for x in range(0, THUMB_W, 4):
        t = x / float(THUMB_W)
        alpha = int(230 * max(0.0, 1.0 - t * 1.15))
        gd.rectangle([x, 0, x + 4, THUMB_H], fill=(c_top[0], c_top[1], c_top[2], alpha))
    for y in range(THUMB_H - 180, THUMB_H, 4):
        t = (y - (THUMB_H - 180)) / 180.0
        gd.rectangle([0, y, THUMB_W, y + 4], fill=(0, 0, 0, int(140 * t)))
    canvas = Image.alpha_composite(canvas, grad)

    # 3. Diagonal manga speedlines & glowing accent halo behind avatar
    fx = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fx)
    fd.ellipse([760, 40, 1340, 680], fill=(*c_acc1, 105))
    fx = fx.filter(ImageFilter.GaussianBlur(radius=65))
    fd2 = ImageDraw.Draw(fx)
    rng = random.Random(99)
    for _ in range(18):
        x0 = rng.randint(0, THUMB_W)
        fd2.line([(x0, THUMB_H), (x0 + 280, 0)], fill=(*c_acc2, 34), width=rng.randint(2, 5))
    canvas = Image.alpha_composite(canvas, fx)

    # 4. Avatar cutout on the right side with soft rim glow
    sprites = ensure_avatar_sprites(
        AVATAR_DIR,
        auto_create=bool(config.get("avatar", {}).get("auto_create_placeholders", True)),
    )
    av_path = sprites.get("shocked") or sprites.get("excited") or sprites.get("talking") or sprites.get("idle")
    if av_path and av_path.exists():
        av = Image.open(av_path).convert("RGBA")
        target_h = int(THUMB_H * 0.96)
        target_w = int(av.width * (target_h / float(av.height)))
        av = av.resize((target_w, target_h), Image.Resampling.LANCZOS)
        ax = THUMB_W - target_w - 10
        ay = THUMB_H - target_h + 18

        # Drop glow behind cutout
        sil = Image.new("RGBA", av.size, (*c_acc1, 200))
        sil.putalpha(av.getchannel("A"))
        glow = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
        glow.paste(sil, (ax - 8, ay - 4), sil)
        glow = glow.filter(ImageFilter.GaussianBlur(radius=20))
        canvas = Image.alpha_composite(canvas, glow)
        canvas.alpha_composite(av, dest=(ax, ay))

    # 5. Glowing documentary frame border
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([14, 14, THUMB_W - 14, THUMB_H - 14], outline=(*c_acc1, 235), width=9)
    draw.rectangle([28, 28, THUMB_W - 28, THUMB_H - 28], outline=(*c_acc2, 110), width=3)

    # 6. Top-left "BREAKING UPDATE" pill badge
    badge_text = "BREAKING UPDATE"
    badge_font = _load_font(34, preferred_font)
    bbox = draw.textbbox((0, 0), badge_text, font=badge_font)
    bw = bbox[2] - bbox[0] + 46
    bh = bbox[3] - bbox[1] + 24
    bx, by = 64, 62
    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=10, fill=(*c_acc1, 250))
    draw.text((bx + 23, by + 10), badge_text, font=badge_font, fill=(255, 255, 255, 255))

    # 7. Bold 2-4 word headline (white/gold/red accent with thick outline & drop shadow)
    raw_headline = str(plan.get("thumbnail_concept", "BIG ANIME SHOCK")).strip().upper()
    words = raw_headline.split()[:4] or ["BIG", "ANIME", "NEWS"]
    if len(words) <= 2:
        lines = words
    elif len(words) == 3:
        lines = [words[0], f"{words[1]} {words[2]}"]
    else:
        lines = [f"{words[0]} {words[1]}", f"{words[2]} {words[3]}"]

    font_size = 132 if len(lines) <= 2 else 112
    # Auto-shrink so text never collides with avatar side
    max_text_w = 720
    hl_font = _load_font(font_size, preferred_font)
    while font_size > 68:
        hl_font = _load_font(font_size, preferred_font)
        widest = max(draw.textbbox((0, 0), ln, font=hl_font)[2] for ln in lines)
        if widest <= max_text_w:
            break
        font_size -= 6

    line_colors = [(255, 255, 255, 255), (*c_acc2, 255), (*c_acc1, 255)]
    y_cursor = 190 if len(lines) >= 3 else 225
    for idx, line in enumerate(lines):
        color = line_colors[idx % len(line_colors)]
        # Hard drop shadow
        draw.text(
            (72, y_cursor + 10),
            line,
            font=hl_font,
            fill=(0, 0, 0, 215),
            stroke_width=12,
            stroke_fill=(0, 0, 0, 215),
        )
        # Main text with thick black stroke
        draw.text(
            (64, y_cursor),
            line,
            font=hl_font,
            fill=color,
            stroke_width=9,
            stroke_fill=(10, 10, 18, 255),
        )
        lb = draw.textbbox((0, 0), line, font=hl_font)
        y_cursor += (lb[3] - lb[1]) + 34

    # 8. Subtle bottom accent bar & channel tag
    sub_font = _load_font(28, preferred_font)
    ch_name = config.get("channel", {}).get("name", "AutoAnimeStudio").upper()
    draw.rectangle([64, THUMB_H - 96, 128, THUMB_H - 88], fill=(*c_acc2, 255))
    draw.text((64, THUMB_H - 76), f"{ch_name}  |  HINDI UPDATE", font=sub_font, fill=(230, 234, 245, 230))

    # 9. Save JPEG strictly under 2MB
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = canvas.convert("RGB")
    for q in (94, 88, 82, 74, 65):
        rgb.save(output_path, "JPEG", quality=q, optimize=True)
        if output_path.stat().st_size <= MAX_BYTES:
            break

    logger.info(
        "Thumbnail saved: %s (%.1f KB)",
        output_path.name,
        output_path.stat().st_size / 1024.0,
    )
    return output_path


if __name__ == "__main__":
    p = generate_thumbnail()
    logger.info("Thumbnail ready at %s", p)
