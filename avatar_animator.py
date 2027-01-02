"""Module 7: avatar_animator.py

Restored original dynamic anime avatar engine (from O5gtxSQMiVU) with clean
borderless transparent real-photo cutouts (NO dark gray box!) and Shorts
bottom safe-zone clearance:
  - Per-scene dynamic placement: `center`, `bottom_left`, `bottom_right`,
    `left_half`, `right_half`, `hidden` (appears/disappears cleanly per scene!)
  - Full anime-style eased transitions: `slide`, `fade`, `pop_zoom`, `glitch`,
    `speedline_dash`, `none` (RGB chromatic split + speedline trails + back ease)
  - Amplitude-based hysteresis lip-sync (`idle.png` <-> `talking.png`) +
    optional expressions (`shocked.png`, `excited.png`, `blinking.png`)
  - Subtle breathing float, energy-reactive talk bounce, and periodic natural blinks
"""

from __future__ import annotations

import math
import random
import subprocess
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
    """Load avatar expression PNGs, ensuring idle/talking exist."""
    avatar_dir.mkdir(parents=True, exist_ok=True)
    sprites: dict[str, Path] = {}
    for key in ("idle", "talking", "shocked", "excited", "blinking"):
        p = avatar_dir / f"{key}.png"
        if p.exists():
            sprites[key] = p
    if auto_create and ("idle" not in sprites or "talking" not in sprites):
        _generate_minimal_fallback_sprites(avatar_dir)
        for key in ("idle", "talking"):
            p = avatar_dir / f"{key}.png"
            if p.exists():
                sprites[key] = p
    return sprites


def _generate_minimal_fallback_sprites(avatar_dir: Path) -> None:
    w, h = 480, 480
    for name in ("idle", "talking"):
        p = avatar_dir / f"{name}.png"
        if p.exists():
            continue
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.ellipse([40, 40, 440, 440], fill=(24, 28, 48, 255), outline=(255, 46, 84, 255), width=8)
        d.ellipse([175, 190, 215, 230], fill=(255, 255, 255, 255))
        d.ellipse([265, 190, 305, 230], fill=(255, 255, 255, 255))
        if name == "talking":
            d.ellipse([205, 290, 275, 345], fill=(255, 46, 84, 255))
        else:
            d.arc([205, 285, 275, 330], start=10, end=170, fill=(255, 200, 61, 255), width=7)
        im.save(p, "PNG")


def analyze_audio_amplitude(wav_path: Path, fps: int, smooth_frames: int = 3) -> np.ndarray:
    """Compute normalized per-frame RMS amplitude envelope from voiceover.wav."""
    import wave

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
        samples = arr / max(1.0, float(1 << (8 * seg.sample_width - 1)))

    samples_per_frame = max(1, int(round(sample_rate / float(fps))))
    n_frames = max(1, int(math.ceil(len(samples) / float(samples_per_frame))))
    padded = np.zeros(n_frames * samples_per_frame, dtype=np.float32)
    padded[: len(samples)] = samples
    frames = padded.reshape(n_frames, samples_per_frame)
    rms = np.sqrt(np.mean(frames * frames, axis=1))

    ref = float(np.percentile(rms, 95)) if len(rms) > 5 else float(np.max(rms))
    if ref > 1e-5:
        rms = np.clip(rms / ref, 0.0, 1.5)

    k = max(1, smooth_frames)
    if k > 1 and len(rms) >= k:
        rms = np.convolve(rms, np.ones(k, dtype=np.float32) / float(k), mode="same")
    return rms


def _target_geometry(position: str, canvas_w: int, canvas_h: int) -> tuple[int, int, float, bool]:
    """Return (center_x, bottom_y, scale_height_ratio, visible) matching original O5gtxSQMiVU feel."""
    is_vertical = canvas_h > canvas_w
    # Keep Shorts avatar cleanly above the subtitle bar (y=0.715) while preserving dynamic placement!
    if position == "hidden":
        return (canvas_w // 2, canvas_h + 200, 0.30 if is_vertical else 0.62, False)
    if position == "center":
        return (canvas_w // 2, int(canvas_h * (0.655 if is_vertical else 0.86)), 0.28 if is_vertical else 0.66, True)
    if position == "bottom_left":
        return (int(canvas_w * (0.27 if is_vertical else 0.20)), int(canvas_h * (0.655 if is_vertical else 0.88)), 0.24 if is_vertical else 0.56, True)
    if position == "bottom_right":
        return (int(canvas_w * (0.68 if is_vertical else 0.80)), int(canvas_h * (0.655 if is_vertical else 0.88)), 0.24 if is_vertical else 0.56, True)
    if position == "left_half":
        return (int(canvas_w * (0.27 if is_vertical else 0.24)), int(canvas_h * (0.655 if is_vertical else 0.87)), 0.27 if is_vertical else 0.62, True)
    if position == "right_half":
        return (int(canvas_w * (0.68 if is_vertical else 0.76)), int(canvas_h * (0.655 if is_vertical else 0.87)), 0.27 if is_vertical else 0.62, True)
    return (int(canvas_w * (0.27 if is_vertical else 0.80)), int(canvas_h * (0.655 if is_vertical else 0.88)), 0.24 if is_vertical else 0.56, True)


def _apply_glitch_effect(sprite: Image.Image, progress: float, seed: int) -> Image.Image:
    """Apply brief RGB chromatic split & horizontal slice jitter during glitch transition."""
    arr = np.array(sprite, dtype=np.uint8)
    h, w, _ = arr.shape
    intensity = max(0.0, 1.0 - progress)
    shift = int(22 * intensity)
    if shift <= 0 or shift >= w:
        return sprite

    out = arr.copy()
    out[:, shift:, 0] = arr[:, : w - shift, 0]
    out[:, : w - shift, 2] = arr[:, shift:, 2]

    rng = random.Random(seed + int(progress * 100))
    for _ in range(5):
        y0 = rng.randint(0, max(0, h - 24))
        sh = rng.randint(8, min(42, h - y0))
        dx = rng.randint(-shift * 2, shift * 2)
        out[y0 : y0 + sh] = np.roll(out[y0 : y0 + sh], dx, axis=1)
    return Image.fromarray(out, mode="RGBA")


def _draw_speedline_trail(
    canvas_draw: ImageDraw.ImageDraw,
    cx: int,
    by: int,
    h: int,
    progress: float,
    accent_rgb: tuple[int, int, int],
) -> None:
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
    """Render original dynamic borderless transparent avatar overlay (O5gtxSQMiVU effects)."""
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

    # Build dynamic timeline preserving per-scene position, hide/appear, & anime transitions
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
        "Rendering restored dynamic avatar overlay (O5gtxSQMiVU effects, NO box): %d frames @ %dx%d (%dfps) -> %s",
        n_frames,
        canvas_w,
        canvas_h,
        fps,
        output_mov.name,
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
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

            amp = float(rms[f_idx]) if f_idx < len(rms) else 0.0
            speaking = bool(mouth_open_flags[f_idx])
            if f_idx in blink_frames and "blinking" in loaded_sprites and not speaking:
                sprite_key = "blinking"
            elif expr in ("shocked", "excited") and expr in loaded_sprites:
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
        stderr = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg avatar overlay encode failed ({rc}): {stderr.decode('utf-8', 'replace')[-800:]}")
    except Exception:
        proc.kill()
        raise

    logger.info("Avatar overlay ready: %s (%.2f MB)", output_mov.name, output_mov.stat().st_size / (1024 * 1024))
    return output_mov


if __name__ == "__main__":
    out = render_avatar_overlay()
    if out:
        logger.info("Avatar overlay saved to %s", out)
