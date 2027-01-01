"""Module 7: avatar_animator.py

Voice-synced talking-avatar engine with free AI cloud support + reliable AMD/CPU fallback:
  1. Primary (FREE / NO CUDA REQUIRED):
     Tries free Hugging Face Spaces via `gradio_client` (`vinthony/SadTalker`,
     `KwaiVGI/LivePortrait`, `TMElyralab/MuseTalk`) to generate a real AI talking-avatar
     video clip (lip-sync, blinking, natural head motion) from your base photo + Hindi TTS WAV.
     Works cleanly on AMD GPUs (HP Victus 15) and CPU-only GitHub Actions runners.
  2. Reliable Automatic Fallback:
     If a free Space hits a queue, rate limit, or timeout, falls back cleanly to a
     smooth animated zoom + breathing + amplitude lip-sync + natural blinking overlay.
     - NEVER flips horizontally (consistent facing direction)
     - NEVER pops in/out abruptly (uses smooth fade / slide transitions only)
  3. Dual-Format Global Templates:
     - Vertical Shorts (9:16): clean framed bubble in bottom corner above subtitles
     - Horizontal Long-Form (16:9): clean right-side PiP / larger intro-outro side frame
"""

from __future__ import annotations

import concurrent.futures
import math
import random
import shutil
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
    TEMP_ASSETS_DIR,
    VOICEOVER_PATH,
    ensure_workspace,
    get_logger,
    get_media_duration,
    hex_to_rgb,
    load_config,
    load_json,
    require_ffmpeg,
    run_ffmpeg,
)

logger = get_logger("avatar_animator")


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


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


def try_generate_free_ai_talking_video(
    base_photo: Path,
    audio_wav: Path,
    out_mp4: Path,
    avatar_cfg: dict[str, Any],
) -> Optional[Path]:
    """Attempt free Hugging Face Space / Gradio API talking-avatar generation (no CUDA needed)."""
    if not avatar_cfg.get("enable_ai_talking_video", True):
        return None
    if not base_photo.exists() or not audio_wav.exists():
        return None
    audio_dur = get_media_duration(audio_wav)
    max_audio_sec = float(avatar_cfg.get("ai_max_audio_sec", 60))
    if audio_dur > max_audio_sec:
        logger.info(
            "Audio duration %.1fs exceeds free AI Space cap %.1fs — using smooth breathing/lip-sync fallback.",
            audio_dur,
            max_audio_sec,
        )
        return None

    try:
        from gradio_client import Client, handle_file  # type: ignore
    except Exception:
        logger.info("gradio_client not installed — using smooth breathing/lip-sync fallback.")
        return None

    timeout_sec = int(avatar_cfg.get("ai_timeout_sec", 120))
    spaces = avatar_cfg.get("hf_spaces") or [
        {"name": "SadTalker", "space": "vinthony/SadTalker", "kind": "sadtalker"}
    ]

    for sp in spaces:
        space_id = str(sp.get("space", "")).strip()
        kind = str(sp.get("kind", "sadtalker")).lower()
        if not space_id:
            continue
        logger.info("Trying free AI talking-avatar Space: %s (%s)...", space_id, kind)

        def _call_space() -> Optional[str]:
            cli = Client(space_id, verbose=False)
            if kind == "sadtalker":
                res = cli.predict(
                    source_image=handle_file(str(base_photo)),
                    driven_audio=handle_file(str(audio_wav)),
                    preprocess="crop",
                    still_mode=True,
                    enhancer=False,
                    batch_size=1,
                    size_of_image=256,
                    pose_style=0,
                    api_name="/predict",
                )
            elif kind == "musetalk":
                res = cli.predict(
                    video_path=handle_file(str(base_photo)),
                    audio_path=handle_file(str(audio_wav)),
                    api_name="/inference",
                )
            else:
                res = cli.predict(
                    handle_file(str(base_photo)),
                    handle_file(str(audio_wav)),
                )
            if isinstance(res, dict) and res.get("video"):
                return str(res["video"])
            if isinstance(res, (list, tuple)) and res:
                first = res[0]
                return str(first.get("video") if isinstance(first, dict) else first)
            if isinstance(res, str):
                return res
            return None

        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_call_space)
        try:
            result_path_str = fut.result(timeout=timeout_sec)
        except Exception as exc:
            ex.shutdown(wait=False, cancel_futures=True)
            logger.warning("Free Space %s unavailable/queued (%s) — trying next option.", space_id, exc)
            continue
        else:
            ex.shutdown(wait=False)

        if result_path_str and Path(result_path_str).exists():
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(result_path_str, out_mp4)
            logger.info("AI talking-avatar video generated via %s -> %s", space_id, out_mp4.name)
            return out_mp4

    logger.info("All free AI talking-avatar Spaces busy/unreachable — using reliable smooth fallback.")
    return None


def analyze_audio_amplitude(wav_path: Path, fps: int, smooth_frames: int = 4) -> np.ndarray:
    """Compute normalized per-frame RMS amplitude envelope from voiceover.wav."""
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

    spf = max(1, int(round(sample_rate / float(fps))))
    n_frames = max(1, int(math.ceil(len(samples) / float(spf))))
    padded = np.zeros(n_frames * spf, dtype=np.float32)
    padded[: len(samples)] = samples
    rms = np.sqrt(np.mean(padded.reshape(n_frames, spf) ** 2, axis=1))
    ref = float(np.percentile(rms, 95)) if len(rms) > 5 else float(np.max(rms))
    if ref > 1e-5:
        rms = np.clip(rms / ref, 0.0, 1.5)
    k = max(1, smooth_frames)
    if k > 1 and len(rms) >= k:
        rms = np.convolve(rms, np.ones(k, dtype=np.float32) / float(k), mode="same")
    return rms


def _target_geometry(
    fmt_name: str,
    segment: str,
    canvas_w: int,
    canvas_h: int,
    fmt_cfg: dict[str, Any],
) -> tuple[int, int, int]:
    """Return consistent (center_x, bottom_y, target_height_px) with NO horizontal flipping or abrupt jumps."""
    is_vertical = canvas_h > canvas_w
    scale_ratio = float(fmt_cfg.get("avatar_scale_ratio", 0.24 if is_vertical else 0.36))
    seg_u = (segment or "").upper()

    if is_vertical:
        # Clean bottom-right corner framed bubble above subtitles, never covering main anime artwork
        target_h = int(canvas_h * min(0.24, max(0.18, scale_ratio)))
        cx = int(canvas_w * 0.78)
        by = int(canvas_h * 0.78)
        return (cx, by, target_h)

    # Horizontal 16:9 Long-Form: clean right-side PiP (larger split-screen feel on intro/outro)
    if fmt_cfg.get("intro_outro_split_screen", True) and seg_u in ("HOOK", "INTRO", "OUTRO", "CTA", "SUBSCRIBE"):
        target_h = int(canvas_h * 0.56)
        cx = int(canvas_w * 0.80)
        by = int(canvas_h * 0.86)
    else:
        target_h = int(canvas_h * min(0.40, max(0.28, scale_ratio)))
        cx = int(canvas_w * 0.84)
        by = int(canvas_h * 0.83)
    return (cx, by, target_h)


def _make_framed_bubble(sprite: Image.Image, target_h: int, accent_rgb: tuple[int, int, int], is_vertical: bool) -> Image.Image:
    """Place avatar cutout inside a sleek, consistent rounded dark-studio badge/bubble (never flips)."""
    th = max(120, (target_h // 4) * 4)
    ratio = th / float(max(1, sprite.height))
    tw = max(120, int(round(sprite.width * ratio)))
    # Clamp width cleanly so bubble stays compact in Shorts
    max_w = int(th * (1.28 if is_vertical else 1.38))
    if tw > max_w:
        tw = max_w
        th = max(100, int(round(sprite.height * (tw / float(max(1, sprite.width))))))

    resized = sprite.resize((tw, th), Image.Resampling.LANCZOS)
    pad = 10
    bw, bh = tw + pad * 2, th + pad * 2
    radius = 28

    card = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=radius, fill=(10, 12, 24, 218), outline=(*accent_rgb, 240), width=5)

    mask = Image.new("L", (bw, bh), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([4, 4, bw - 5, bh - 5], radius=radius - 3, fill=255)

    inner = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    inner.alpha_composite(resized, dest=(pad, pad))
    masked = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    masked.paste(inner, (0, 0), mask)
    card.alpha_composite(masked, (0, 0))
    return card


def _wrap_ai_video_as_overlay(
    ai_mp4: Path,
    output_mov: Path,
    canvas_w: int,
    canvas_h: int,
    fps: int,
    total_dur: float,
    fmt_name: str,
    fmt_cfg: dict[str, Any],
    accent_rgb: tuple[int, int, int],
) -> Path:
    """Place free AI talking-head MP4 into the exact Shorts bubble / Long-Form side-panel transparent overlay."""
    is_vertical = canvas_h > canvas_w
    cx, by, target_h = _target_geometry(fmt_name, "UPDATE", canvas_w, canvas_h, fmt_cfg)
    vid_w = int(target_h * 1.25)
    vid_w -= vid_w % 2
    vid_h = target_h - (target_h % 2)
    x = max(20, min(canvas_w - vid_w - 20, cx - vid_w // 2))
    y = max(20, min(canvas_h - vid_h - 20, by - vid_h))

    border_hex = f"0x{accent_rgb[0]:02X}{accent_rgb[1]:02X}{accent_rgb[2]:02X}@0.95"
    fc = (
        f"color=c=black@0.0:s={canvas_w}x{canvas_h}:r={fps}:d={total_dur:.3f},format=rgba[bg];"
        f"[0:v]scale={vid_w}:{vid_h}:force_original_aspect_ratio=increase,crop={vid_w}:{vid_h},"
        f"pad=iw+8:ih+8:4:4:color={border_hex},fps={fps},format=rgba,"
        f"fade=t=in:st=0:d=0.45:alpha=1,fade=t=out:st={max(0.5, total_dur - 0.5):.3f}:d=0.45:alpha=1[fg];"
        f"[bg][fg]overlay=x={x}:y={y}:shortest=1,format=argb[vout]"
    )
    run_ffmpeg(
        [
            "-stream_loop", "-1",
            "-i", str(ai_mp4),
            "-filter_complex", fc,
            "-map", "[vout]",
            "-t", f"{total_dur:.3f}",
            "-c:v", "qtrle",
            "-pix_fmt", "argb",
            str(output_mov),
        ],
        logger=logger,
        timeout=240,
    )
    return output_mov


def render_avatar_overlay(
    plan_path: Path = CURRENT_PLAN_PATH,
    timings_path: Path = SCENE_TIMINGS_PATH,
    voiceover_path: Path = VOICEOVER_PATH,
    output_mov: Path = AVATAR_OVERLAY_PATH,
    video_format: Optional[str] = None,
) -> Optional[Path]:
    """Render consistent, smooth talking-avatar overlay (free AI Space video -> breathing/lip-sync fallback)."""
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
    is_vertical = canvas_h > canvas_w

    style = load_json(STYLE_CONFIG_PATH, default={})
    accent_rgb = hex_to_rgb(
        style.get("color_palette", {}).get("accent_primary")
        or config.get("aesthetic", {}).get("accent_primary", "#FF2E54")
    )

    plan = load_json(plan_path)
    timings = load_json(timings_path)
    total_dur = float(timings.get("total_duration_sec", 0.0))

    # 1. Try FREE Hugging Face Space talking-avatar video first (no CUDA required)
    base_photo = Path(avatar_cfg.get("base_photo", str(AVATAR_DIR / "talking.png")))
    if not base_photo.is_absolute():
        base_photo = Path(__file__).resolve().parent / base_photo
    ai_mp4 = TEMP_ASSETS_DIR / "ai_talking_avatar.mp4"
    ai_result = try_generate_free_ai_talking_video(base_photo, voiceover_path, ai_mp4, avatar_cfg)
    if ai_result and ai_result.exists():
        try:
            _wrap_ai_video_as_overlay(
                ai_result, output_mov, canvas_w, canvas_h, fps, total_dur, fmt_name, fmt_cfg, accent_rgb
            )
            logger.info("AI talking-avatar overlay ready: %s", output_mov.name)
            return output_mov
        except Exception as exc:
            logger.warning("Failed wrapping AI avatar video (%s) — falling back to smooth sprite animation.", exc)

    # 2. Reliable smooth animated fallback (NO horizontal flip, NO abrupt pop-in/out, NO glitch jitter)
    sprites_map = ensure_avatar_sprites(AVATAR_DIR, auto_create=bool(avatar_cfg.get("auto_create_placeholders", True)))
    if "idle" not in sprites_map or "talking" not in sprites_map:
        return None

    loaded_sprites: dict[str, Image.Image] = {k: Image.open(p).convert("RGBA") for k, p in sprites_map.items()}
    bubble_cache: dict[tuple[str, int], Image.Image] = {}

    def _get_bubble(key: str, target_h: int) -> Image.Image:
        th = max(120, (target_h // 8) * 8)
        ck = (key, th)
        if ck not in bubble_cache:
            base = loaded_sprites.get(key) or loaded_sprites["idle"]
            bubble_cache[ck] = _make_framed_bubble(base, th, accent_rgb, is_vertical)
        return bubble_cache[ck]

    scene_lookup = {int(s["scene_id"]): s for s in plan.get("scenes", [])}
    timed_scenes = timings.get("scenes") or []
    rms = analyze_audio_amplitude(voiceover_path, fps=fps, smooth_frames=int(avatar_cfg.get("mouth_smooth_frames", 4)))
    n_frames = max(1, int(round(total_dur * fps)))

    open_thresh = float(avatar_cfg.get("mouth_open_threshold", 0.045)) * 2.1
    close_thresh = open_thresh * 0.60
    mouth_open = np.zeros(n_frames, dtype=bool)
    is_open = False
    for i in range(n_frames):
        amp = float(rms[i]) if i < len(rms) else 0.0
        if not is_open and amp >= open_thresh:
            is_open = True
        elif is_open and amp <= close_thresh:
            is_open = False
        mouth_open[i] = is_open

    rng = random.Random(2027)
    blink_min = float(avatar_cfg.get("blink_interval_min_sec", 2.8))
    blink_max = float(avatar_cfg.get("blink_interval_max_sec", 4.8))
    blink_len = max(2, int(round(float(avatar_cfg.get("blink_duration_sec", 0.14)) * fps)))
    blink_frames: set[int] = set()
    tb = rng.uniform(blink_min, blink_max)
    while tb < total_dur:
        bf = int(round(tb * fps))
        for k in range(blink_len):
            blink_frames.add(bf + k)
        tb += rng.uniform(blink_min, blink_max)

    breath_hz = float(avatar_cfg.get("breath_speed_hz", 0.38))
    breath_amp = float(avatar_cfg.get("breath_amplitude_px", 5))
    zoom_amp = float(avatar_cfg.get("zoom_amplitude_ratio", 0.025))
    talk_bounce = float(avatar_cfg.get("talk_bounce_px", 4))
    fade_dur = float(avatar_cfg.get("transition_duration_sec", 0.48))

    def _active_segment(sec: float) -> str:
        for ts in timed_scenes:
            if float(ts["start"]) <= sec <= float(ts["end"]):
                sc = scene_lookup.get(int(ts["scene_id"]), {})
                return str(sc.get("segment", "UPDATE")).upper()
        return "UPDATE"

    ffmpeg = require_ffmpeg()
    output_mov.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{canvas_w}x{canvas_h}", "-r", str(fps), "-i", "-",
        "-c:v", "qtrle", "-pix_fmt", "argb", str(output_mov),
    ]
    logger.info("Rendering smooth talking-avatar fallback (%d frames @ %dx%d, NO flip) -> %s", n_frames, canvas_w, canvas_h, output_mov.name)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for f_idx in range(n_frames):
            sec = f_idx / float(fps)
            seg_name = _active_segment(sec)
            cx, by, target_h = _target_geometry(fmt_name, seg_name, canvas_w, canvas_h, fmt_cfg)

            # Smooth global fade-in / fade-out (never pops in/out abruptly mid-video!)
            if sec < fade_dur:
                opacity = _ease_in_out_cubic(sec / max(0.05, fade_dur))
                slide_dx = int((1.0 - opacity) * 48)
            elif total_dur - sec < fade_dur:
                opacity = _ease_in_out_cubic((total_dur - sec) / max(0.05, fade_dur))
                slide_dx = int((1.0 - opacity) * 48)
            else:
                opacity = 1.0
                slide_dx = 0

            amp = float(rms[f_idx]) if f_idx < len(rms) else 0.0
            speaking = bool(mouth_open[f_idx])
            if f_idx in blink_frames and "blinking" in loaded_sprites and not speaking:
                key = "blinking"
            else:
                key = "talking" if speaking else "idle"

            # Subtle gentle breathing zoom (consistent facing direction — NEVER flipped!)
            zoom = 1.0 + math.sin(2.0 * math.pi * breath_hz * sec) * zoom_amp
            base_card = _get_bubble(key, int(round(target_h * zoom)))
            if opacity < 0.99:
                a_ch = base_card.getchannel("A").point(lambda px: int(px * max(0.0, opacity)))
                card = base_card.copy()
                card.putalpha(a_ch)
            else:
                card = base_card

            breath_dy = math.sin(2.0 * math.pi * breath_hz * sec) * breath_amp
            talk_dy = -abs(amp) * talk_bounce if speaking else 0.0
            px = int(cx - card.width // 2 + slide_dx)
            py = int(by - card.height + breath_dy + talk_dy)
            px = max(12, min(canvas_w - card.width - 12, px))
            py = max(12, min(canvas_h - card.height - 12, py))

            frame = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
            frame.alpha_composite(card, dest=(px, py))
            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        stderr = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait(timeout=240)
        if rc != 0:
            raise RuntimeError(f"FFmpeg avatar overlay encode failed ({rc}): {stderr.decode('utf-8', 'replace')[-800:]}")
    except Exception:
        proc.kill()
        raise

    logger.info("Smooth avatar overlay ready: %s (%.2f MB)", output_mov.name, output_mov.stat().st_size / (1024 * 1024))
    return output_mov


if __name__ == "__main__":
    out = render_avatar_overlay()
    if out:
        logger.info("Avatar overlay saved to %s", out)
