"""Module 7: avatar_animator.py

Analyzes `generated_videos/voiceover.wav` frame-by-frame using numpy (with pydub
fallback) and renders a smooth transparent talking anime avatar overlay
(`temp_assets/avatar_overlay.mov`, lossless RGBA `qtrle`) ready for compositing.

Features:
  - Amplitude-based lip-sync (`idle.png` <-> `talking.png`) with hysteresis smoothing
  - Optional expressions (`shocked.png`, `excited.png`, `blinking.png`)
  - Subtle breathing float, energy-reactive talk bounce, and periodic natural blinks
  - Per-scene dynamic placement: `center`, `bottom_left`, `bottom_right`,
    `left_half`, `right_half`, `hidden`
  - Eased anime-style transitions: `slide`, `fade`, `pop_zoom`, `glitch`,
    `speedline_dash`, `none` (cubic ease-in-out keyframe interpolation)
"""

from __future__ import annotations

import math
import random
import subprocess
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw

from utils import (
    AVATAR_DIR,
    AVATAR_OVERLAY_PATH,
    CURRENT_PLAN_PATH,
    SCENE_TIMINGS_PATH,
    STYLE_CONFIG_PATH,
    VOICEOVER_PATH,
    ensure_workspace,
    get_logger,
    hex_to_rgb,
    load_config,
    load_json,
    require_ffmpeg,
)

logger = get_logger("avatar_animator")


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def _ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1 + c3 * ((t - 1) ** 3) + c1 * ((t - 1) ** 2)


def ensure_avatar_sprites(avatar_dir: Path = AVATAR_DIR, auto_create: bool = True) -> dict[str, Path]:
    """Load avatar expression PNGs, optionally generating clean stylized placeholders."""
    avatar_dir.mkdir(parents=True, exist_ok=True)
    idle_p = avatar_dir / "idle.png"
    talking_p = avatar_dir / "talking.png"

    if auto_create and (not idle_p.exists() or not talking_p.exists()):
        logger.warning(
            "avatar/idle.png or talking.png missing — generating stylized transparent "
            "anime host placeholder sprites in %s (replace with your own PNG cutouts!).",
            avatar_dir,
        )
        _generate_placeholder_sprites(avatar_dir)

    sprites: dict[str, Path] = {}
    for key in ("idle", "talking", "shocked", "excited", "blinking"):
        p = avatar_dir / f"{key}.png"
        if p.exists():
            sprites[key] = p
    return sprites


def _generate_placeholder_sprites(avatar_dir: Path) -> None:
    """Create crisp transparent anime news-anchor bust sprites for instant testing."""
    w, h = 640, 760
    variants = ["idle", "talking", "shocked", "excited", "blinking"]
    for var in variants:
        out_p = avatar_dir / f"{var}.png"
        if out_p.exists():
            continue
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        # Glowing back rim aura
        d.ellipse([90, 60, 550, 520], fill=(255, 46, 84, 38))

        # Dark hoodie / jacket shoulders
        d.polygon([(70, 760), (140, 480), (500, 480), (570, 760)], fill=(20, 22, 38, 255))
        d.polygon([(220, 480), (320, 640), (420, 480)], fill=(255, 46, 84, 240))
        d.line([(140, 480), (220, 760)], fill=(0, 229, 255, 190), width=6)
        d.line([(500, 480), (420, 760)], fill=(255, 200, 61, 190), width=6)

        # Neck
        d.rectangle([280, 415, 360, 505], fill=(242, 208, 184, 255))

        # Back hair silhouette (anime spikes)
        d.polygon(
            [
                (145, 290), (110, 180), (195, 130), (245, 55), (325, 95),
                (405, 52), (455, 130), (535, 185), (495, 310), (460, 430),
                (180, 430),
            ],
            fill=(18, 20, 34, 255),
        )

        # Face
        d.rounded_rectangle([198, 165, 442, 435], radius=105, fill=(248, 218, 194, 255))
        d.line([(206, 175), (434, 175)], fill=(210, 175, 152, 160), width=4)

        # Front bangs
        d.polygon(
            [(182, 250), (205, 150), (318, 118), (445, 155), (462, 255), (390, 210), (335, 265), (275, 205)],
            fill=(26, 28, 48, 255),
        )
        # Anime highlight streak
        d.line([(235, 158), (288, 145), (350, 148)], fill=(255, 46, 84, 220), width=8)

        # Headphones
        d.rounded_rectangle([156, 248, 206, 362], radius=20, fill=(32, 36, 56, 255), outline=(255, 46, 84, 255), width=5)
        d.rounded_rectangle([434, 248, 484, 362], radius=20, fill=(32, 36, 56, 255), outline=(0, 229, 255, 255), width=5)
        d.arc([165, 108, 475, 360], start=185, end=355, fill=(28, 32, 48, 255), width=18)

        # Eyes
        if var == "blinking":
            d.arc([230, 270, 298, 310], start=10, end=170, fill=(22, 22, 30, 255), width=8)
            d.arc([342, 270, 410, 310], start=10, end=170, fill=(22, 22, 30, 255), width=8)
        elif var == "shocked":
            for ex in (264, 376):
                d.ellipse([ex - 30, 255, ex + 30, 322], fill=(255, 255, 255, 255), outline=(20, 20, 30, 255), width=5)
                d.ellipse([ex - 11, 276, ex + 11, 298], fill=(255, 46, 84, 255))
        elif var == "excited":
            for ex in (264, 376):
                d.ellipse([ex - 30, 258, ex + 30, 318], fill=(255, 255, 255, 255), outline=(20, 20, 30, 255), width=5)
                d.ellipse([ex - 18, 266, ex + 18, 310], fill=(255, 195, 45, 255))
                d.ellipse([ex - 8, 275, ex + 8, 296], fill=(20, 20, 30, 255))
                d.ellipse([ex - 14, 268, ex - 4, 278], fill=(255, 255, 255, 255))
        else:
            for ex in (264, 376):
                d.ellipse([ex - 28, 262, ex + 28, 316], fill=(255, 255, 255, 255), outline=(20, 20, 30, 255), width=5)
                d.ellipse([ex - 17, 268, ex + 17, 309], fill=(25, 145, 210, 255))
                d.ellipse([ex - 8, 278, ex + 8, 298], fill=(16, 18, 28, 255))
                d.ellipse([ex - 13, 271, ex - 4, 280], fill=(255, 255, 255, 255))

        # Mouth
        if var == "talking":
            d.rounded_rectangle([284, 354, 356, 404], radius=22, fill=(138, 28, 42, 255), outline=(40, 18, 22, 255), width=4)
            d.rounded_rectangle([298, 380, 342, 399], radius=10, fill=(235, 92, 108, 255))
        elif var == "shocked":
            d.ellipse([296, 354, 344, 412], fill=(120, 24, 38, 255), outline=(40, 18, 22, 255), width=4)
        elif var == "excited":
            d.chord([278, 346, 362, 408], start=0, end=180, fill=(142, 30, 44, 255), outline=(40, 18, 22, 255), width=4)
        else:
            d.arc([286, 356, 354, 386], start=10, end=170, fill=(68, 34, 34, 255), width=5)

        img.save(out_p, "PNG")


def analyze_audio_amplitude(wav_path: Path, fps: int, smooth_frames: int = 3) -> np.ndarray:
    """Compute normalized per-frame RMS amplitude envelope from voiceover.wav."""
    samples: np.ndarray
    sample_rate: int

    try:
        with wave.open(str(wav_path), "rb") as wf:
            sample_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            samp_width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
            if samp_width == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif samp_width == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if n_channels > 1:
                arr = arr.reshape(-1, n_channels).mean(axis=1)
            samples = arr
    except Exception:
        from pydub import AudioSegment  # type: ignore

        seg = AudioSegment.from_file(str(wav_path)).set_channels(1)
        sample_rate = seg.frame_rate
        arr = np.array(seg.get_array_of_samples(), dtype=np.float32)
        max_val = float(1 << (8 * seg.sample_width - 1))
        samples = arr / max(1.0, max_val)

    samples_per_frame = max(1, int(round(sample_rate / float(fps))))
    n_frames = max(1, int(math.ceil(len(samples) / float(samples_per_frame))))
    padded = np.zeros(n_frames * samples_per_frame, dtype=np.float32)
    padded[: len(samples)] = samples
    frames = padded.reshape(n_frames, samples_per_frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1))

    # Normalize robustly against 95th percentile so loud peaks don't crush lip-sync
    ref = float(np.percentile(rms, 95)) if len(rms) > 5 else float(np.max(rms))
    if ref > 1e-5:
        rms = np.clip(rms / ref, 0.0, 1.5)

    # Smooth envelope with moving average
    k = max(1, smooth_frames)
    if k > 1 and len(rms) >= k:
        kernel = np.ones(k, dtype=np.float32) / float(k)
        rms = np.convolve(rms, kernel, mode="same")
    return rms


def _target_geometry(position: str, canvas_w: int, canvas_h: int) -> tuple[int, int, float, bool]:
    """Return (center_x, bottom_y, scale_height_ratio, visible) for each avatar placement."""
    is_vertical = canvas_h > canvas_w
    if position == "hidden":
        return (canvas_w // 2, canvas_h + 200, 0.42 if is_vertical else 0.62, False)
    if position == "center":
        return (canvas_w // 2, int(canvas_h * (0.84 if is_vertical else 0.96)), 0.46 if is_vertical else 0.72, True)
    if position == "bottom_left":
        return (int(canvas_w * (0.28 if is_vertical else 0.19)), int(canvas_h * (0.85 if is_vertical else 0.99)), 0.36 if is_vertical else 0.58, True)
    if position == "bottom_right":
        return (int(canvas_w * (0.72 if is_vertical else 0.81)), int(canvas_h * (0.85 if is_vertical else 0.99)), 0.36 if is_vertical else 0.58, True)
    if position == "left_half":
        return (int(canvas_w * 0.27), int(canvas_h * (0.84 if is_vertical else 0.98)), 0.42 if is_vertical else 0.68, True)
    if position == "right_half":
        return (int(canvas_w * 0.73), int(canvas_h * (0.84 if is_vertical else 0.98)), 0.42 if is_vertical else 0.68, True)
    return (int(canvas_w * 0.72), int(canvas_h * 0.85), 0.38 if is_vertical else 0.60, True)


def _apply_glitch_effect(sprite: Image.Image, progress: float, seed: int) -> Image.Image:
    """Apply brief RGB chromatic split & horizontal slice jitter during glitch transition."""
    arr = np.array(sprite, dtype=np.uint8)
    h, w, _ = arr.shape
    intensity = max(0.0, 1.0 - progress)
    shift = int(22 * intensity)
    if shift <= 0:
        return sprite

    out = arr.copy()
    # RGB horizontal split
    out[:, shift:, 0] = arr[:, : w - shift, 0]
    out[:, : w - shift, 2] = arr[:, shift:, 2]

    rng = random.Random(seed + int(progress * 100))
    for _ in range(5):
        y0 = rng.randint(0, max(0, h - 24))
        sh = rng.randint(8, min(42, h - y0))
        dx = rng.randint(-shift * 2, shift * 2)
        out[y0 : y0 + sh] = np.roll(out[y0 : y0 + sh], dx, axis=1)
    return Image.fromarray(out, mode="RGBA")


def _draw_speedline_trail(canvas_draw: ImageDraw.ImageDraw, cx: int, by: int, h: int, progress: float, accent_rgb: tuple[int, int, int]) -> None:
    alpha = int(180 * max(0.0, 1.0 - progress))
    if alpha < 12:
        return
    for i in range(6):
        yy = int(by - h * (0.18 + i * 0.12))
        span = int(190 * (1.0 - progress) + 60)
        canvas_draw.line([(cx - span, yy), (cx + span * 0.4, yy)], fill=(*accent_rgb, alpha), width=6 - (i % 3))


def render_avatar_overlay(
    plan_path: Path = CURRENT_PLAN_PATH,
    timings_path: Path = SCENE_TIMINGS_PATH,
    voiceover_path: Path = VOICEOVER_PATH,
    output_mov: Path = AVATAR_OVERLAY_PATH,
    video_format: Optional[str] = None,
) -> Optional[Path]:
    """Render transparent RGBA anime avatar overlay synchronized to voiceover.wav."""
    ensure_workspace()
    config = load_config()
    avatar_cfg = config.get("avatar", {})
    if not avatar_cfg.get("enabled", True):
        logger.info("Avatar disabled in config.json — skipping overlay render.")
        return None

    fmt_name = video_format or config.get("video", {}).get("default_format", "shorts")
    fmt_cfg = config["video"]["formats"][fmt_name]
    canvas_w = int(fmt_cfg["width"])
    canvas_h = int(fmt_cfg["height"])
    fps = int(fmt_cfg.get("fps", 30))

    style = load_json(STYLE_CONFIG_PATH, default={})
    accent_rgb = hex_to_rgb(
        style.get("color_palette", {}).get("accent_primary")
        or config.get("aesthetic", {}).get("accent_primary", "#FF2E54")
    )

    sprites_map = ensure_avatar_sprites(
        AVATAR_DIR,
        auto_create=bool(avatar_cfg.get("auto_create_placeholders", True)),
    )
    if "idle" not in sprites_map or "talking" not in sprites_map:
        logger.warning("Missing avatar/idle.png or avatar/talking.png — skipping avatar overlay.")
        return None

    loaded_sprites: dict[str, Image.Image] = {
        k: Image.open(p).convert("RGBA") for k, p in sprites_map.items()
    }
    sprite_cache: dict[tuple[str, int], Image.Image] = {}

    def _get_scaled_sprite(key: str, target_h: int) -> Image.Image:
        th = max(64, (target_h // 8) * 8)
        ck = (key, th)
        if ck not in sprite_cache:
            base = loaded_sprites.get(key) or loaded_sprites["idle"]
            ratio = th / float(base.height)
            tw = max(32, int(round(base.width * ratio)))
            sprite_cache[ck] = base.resize((tw, th), Image.Resampling.LANCZOS)
        return sprite_cache[ck]

    plan = load_json(plan_path)
    timings = load_json(timings_path)
    scene_lookup = {int(s["scene_id"]): s for s in plan.get("scenes", [])}
    timed_scenes = timings.get("scenes") or []
    total_dur = float(timings.get("total_duration_sec", 0.0))

    rms = analyze_audio_amplitude(
        voiceover_path,
        fps=fps,
        smooth_frames=int(avatar_cfg.get("mouth_smooth_frames", 3)),
    )
    n_frames = max(len(rms), int(round(total_dur * fps)))

    # Hysteresis lip-sync state prevents rapid chatter
    open_thresh = float(avatar_cfg.get("mouth_open_threshold", 0.045)) * 2.2
    close_thresh = open_thresh * 0.62
    mouth_open_flags = np.zeros(n_frames, dtype=bool)
    is_open = False
    for i in range(n_frames):
        amp = float(rms[i]) if i < len(rms) else 0.0
        if not is_open and amp >= open_thresh:
            is_open = True
        elif is_open and amp <= close_thresh:
            is_open = False
        mouth_open_flags[i] = is_open

    # Blink schedule
    rng = random.Random(2026)
    blink_min = float(avatar_cfg.get("blink_interval_min_sec", 2.8))
    blink_max = float(avatar_cfg.get("blink_interval_max_sec", 4.8))
    blink_len_frames = max(2, int(round(float(avatar_cfg.get("blink_duration_sec", 0.14)) * fps)))
    blink_frames: set[int] = set()
    t_blink = rng.uniform(blink_min, blink_max)
    while t_blink < total_dur:
        bf = int(round(t_blink * fps))
        for k in range(blink_len_frames):
            blink_frames.add(bf + k)
        t_blink += rng.uniform(blink_min, blink_max)

    breath_hz = float(avatar_cfg.get("breath_speed_hz", 0.45))
    breath_amp = float(avatar_cfg.get("breath_amplitude_px", 6))
    talk_bounce = float(avatar_cfg.get("talk_bounce_px", 10))
    trans_dur = float(avatar_cfg.get("transition_duration_sec", 0.42))

    # Build timeline list of scene directives
    timeline: list[dict[str, Any]] = []
    prev_pos = "center"
    for ts in timed_scenes:
        sid = int(ts["scene_id"])
        sc = scene_lookup.get(sid, {})
        pos = str(sc.get("avatar_position", "bottom_right")).lower()
        trans = str(sc.get("avatar_transition", "slide")).lower()
        expr = str(sc.get("avatar_expression", "talking")).lower()
        timeline.append(
            {
                "scene_id": sid,
                "start": float(ts["start"]),
                "end": float(ts["end"]),
                "position": pos,
                "prev_position": prev_pos,
                "transition": trans,
                "expression": expr,
            }
        )
        prev_pos = pos

    def _active_segment(sec: float) -> dict[str, Any]:
        for seg in timeline:
            if seg["start"] <= sec <= seg["end"]:
                return seg
        return timeline[-1] if timeline else {
            "scene_id": 1,
            "start": 0.0,
            "end": total_dur,
            "position": "bottom_right",
            "prev_position": "bottom_right",
            "transition": "fade",
            "expression": "talking",
        }

    # Stream raw RGBA frames directly into FFmpeg qtrle lossless alpha .mov
    ffmpeg = require_ffmpeg()
    output_mov.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgba",
        "-s", f"{canvas_w}x{canvas_h}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "qtrle",
        "-pix_fmt", "argb",
        str(output_mov),
    ]
    logger.info(
        "Rendering transparent avatar overlay: %d frames @ %dx%d (%dfps) -> %s",
        n_frames,
        canvas_w,
        canvas_h,
        fps,
        output_mov.name,
    )
    stderr_log = output_mov.with_suffix(".ffmpeg.log")
    stderr_f = stderr_log.open("wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr_f)
    assert proc.stdin is not None

    blank_bytes = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0)).tobytes()

    try:
        for f_idx in range(n_frames):
            sec = f_idx / float(fps)
            seg = _active_segment(sec)
            pos = seg["position"]
            prev_p = seg["prev_position"]
            trans = seg["transition"]
            expr = seg["expression"]
            local_t = sec - seg["start"]

            t_prog = 1.0 if trans == "none" or trans_dur <= 0 else min(1.0, max(0.0, local_t / trans_dur))
            eased = _ease_in_out_cubic(t_prog)

            cx1, by1, ratio1, vis1 = _target_geometry(pos, canvas_w, canvas_h)
            cx0, by0, ratio0, vis0 = _target_geometry(prev_p, canvas_w, canvas_h)

            if not vis1 and (not vis0 or t_prog >= 1.0):
                proc.stdin.write(blank_bytes)
                continue

            opacity = 1.0
            scale_mult = 1.0
            cx = cx1
            by = by1
            target_ratio = ratio1
            draw_speedline = False
            do_glitch = False

            if t_prog < 1.0:
                if trans == "slide":
                    if not vis1 and vis0:
                        cx = int(cx0 + (canvas_w * 0.5 - cx0) * eased)
                        by = int(by0 + (canvas_h + 400 - by0) * eased)
                        target_ratio = ratio0
                        opacity = 1.0 - eased
                    else:
                        if not vis0:
                            start_x = -240 if cx1 < canvas_w // 2 else canvas_w + 240
                            cx = int(start_x + (cx1 - start_x) * eased)
                        else:
                            cx = int(cx0 + (cx1 - cx0) * eased)
                            by = int(by0 + (by1 - by0) * eased)
                            target_ratio = ratio0 + (ratio1 - ratio0) * eased
                elif trans == "fade":
                    opacity = (1.0 - eased) if (not vis1 and vis0) else eased
                    if not vis1 and vis0:
                        cx, by, target_ratio = cx0, by0, ratio0
                elif trans == "pop_zoom":
                    if not vis1 and vis0:
                        scale_mult = max(0.05, 1.0 - eased)
                        opacity = 1.0 - eased
                        cx, by, target_ratio = cx0, by0, ratio0
                    else:
                        scale_mult = max(0.15, _ease_out_back(t_prog))
                        opacity = min(1.0, t_prog * 2.2)
                elif trans == "glitch":
                    do_glitch = True
                    if not vis1 and vis0:
                        cx, by, target_ratio = cx0, by0, ratio0
                        opacity = 1.0 - eased
                    else:
                        opacity = min(1.0, 0.35 + t_prog * 0.85)
                elif trans == "speedline_dash":
                    draw_speedline = True
                    if not vis1 and vis0:
                        cx = int(cx0 + (canvas_w + 480 - cx0) * eased)
                        opacity = 1.0 - eased * 0.8
                        by, target_ratio = by0, ratio0
                    else:
                        start_x = -380 if cx1 <= canvas_w // 2 else canvas_w + 380
                        cx = int(start_x + (cx1 - start_x) * eased)
                        opacity = min(1.0, 0.4 + t_prog * 0.8)

            # Choose sprite expression + lip-sync + natural blink
            amp = float(rms[f_idx]) if f_idx < len(rms) else 0.0
            speaking = bool(mouth_open_flags[f_idx])
            if f_idx in blink_frames and "blinking" in loaded_sprites and not speaking:
                sprite_key = "blinking"
            elif expr in ("shocked", "excited") and expr in loaded_sprites:
                # Alternate expression with talking frame when loud so lip-sync stays alive
                sprite_key = "talking" if (speaking and f_idx % 6 < 3) else expr
            else:
                sprite_key = "talking" if speaking else "idle"

            base_h = int(canvas_h * target_ratio * scale_mult)
            sprite = _get_scaled_sprite(sprite_key, base_h)

            if do_glitch and t_prog < 1.0:
                sprite = _apply_glitch_effect(sprite, t_prog, seed=f_idx)

            if opacity < 0.99:
                alpha_ch = sprite.getchannel("A").point(lambda px: int(px * max(0.0, opacity)))
                sprite = sprite.copy()
                sprite.putalpha(alpha_ch)

            # Subtle breathing + energy-reactive bounce while talking
            breath_dy = math.sin(2.0 * math.pi * breath_hz * sec) * breath_amp
            talk_dy = -abs(amp) * talk_bounce if speaking else 0.0
            px = int(cx - sprite.width // 2)
            py = int(by - sprite.height + breath_dy + talk_dy)

            frame = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
            if draw_speedline:
                d = ImageDraw.Draw(frame)
                _draw_speedline_trail(d, cx, by, sprite.height, t_prog, accent_rgb)
            frame.alpha_composite(sprite, dest=(max(-sprite.width, px), max(-sprite.height, py)))
            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        rc = proc.wait(timeout=180)
        stderr_f.close()
        if rc != 0:
            err_txt = stderr_log.read_text(encoding="utf-8", errors="replace")[-800:] if stderr_log.exists() else ""
            raise RuntimeError(f"FFmpeg avatar overlay encode failed ({rc}): {err_txt}")
        stderr_log.unlink(missing_ok=True)
    except Exception:
        proc.kill()
        try:
            stderr_f.close()
        except Exception:
            pass
        raise

    logger.info("Avatar overlay ready: %s (%.2f MB)", output_mov.name, output_mov.stat().st_size / (1024 * 1024))
    return output_mov


if __name__ == "__main__":
    out = render_avatar_overlay()
    if out:
        logger.info("Avatar overlay saved to %s", out)
