"""Module 6: voice_generator.py

Generates expressive Hindi/Hinglish documentary narration scene-by-scene using
Google AI Studio / Gemini 3.8 TTS (`gemini-3.8-flash-tts`, fallback
`gemini-3.8-flash-lite-tts`) via the `google-genai` Interactions API (`v1beta`).

Each scene is rendered separately (preventing timeouts and making rate-limit
retries clean), normalized to a consistent loudness & sample rate via FFmpeg,
stitched with crisp inter-scene breaths into `generated_videos/voiceover.wav`,
and timed frame-accurately in `temp_assets/scene_timings.json`.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from utils import (
    CURRENT_PLAN_PATH,
    SCENE_AUDIO_DIR,
    SCENE_TIMINGS_PATH,
    VOICEOVER_PATH,
    emit_ci_notice,
    ensure_workspace,
    get_genai_client,
    get_logger,
    get_media_duration,
    load_config,
    load_json,
    retry_call,
    run_ffmpeg,
    save_json,
)

logger = get_logger("voice_generator")


def _synthesize_scene_wav(
    client: Any,
    model_name: str,
    fallback_model: str,
    voice_name: str,
    text: str,
    style_prompt: str,
    out_raw_wav: Path,
    sample_rate: int,
    max_retries: int,
    base_delay: float,
) -> Path:
    """Call Gemini 3.8 TTS for a single scene and save decoded WAV bytes."""
    import time

    def _request_with_model(chosen_model: str) -> bytes:
        import concurrent.futures

        t0 = time.monotonic()

        def _invoke():
            return client.interactions.create(
                model=chosen_model,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": text,
                                "annotations": [
                                    {
                                        "type": "speech_metadata",
                                        "style": style_prompt,
                                    }
                                ],
                            }
                        ],
                    }
                ],
                response_format={"type": "audio"},
                generation_config={
                    "speech_config": [
                        {"voice": voice_name},
                    ]
                },
            )

        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_invoke)
        try:
            interaction = fut.result(timeout=45)
        except concurrent.futures.TimeoutError as exc:
            ex.shutdown(wait=False, cancel_futures=True)
            raise TimeoutError(f"Hard 45s timeout on TTS model {chosen_model}") from exc
        else:
            ex.shutdown(wait=False)

        audio_out = getattr(interaction, "output_audio", None)
        if not audio_out or not getattr(audio_out, "data", None):
            raise RuntimeError(f"Gemini TTS ({chosen_model}) returned no audio data.")
        logger.info("  -> %s responded in %.1fs", chosen_model, time.monotonic() - t0)
        return base64.b64decode(audio_out.data)

    capped_retries = 1
    try:
        audio_bytes = retry_call(
            lambda: _request_with_model(model_name),
            max_retries=capped_retries,
            base_delay=base_delay,
            max_delay=10.0,
            logger=logger,
            label=f"TTS[{model_name}]",
        )
    except Exception as exc:
        logger.warning("Primary TTS %s failed: %s", model_name, exc)
        emit_ci_notice(f"TTS {model_name} failed: {str(exc)[:220]}", level="warning")
        if fallback_model and fallback_model != model_name:
            logger.warning(
                "Trying fallback TTS model %s.",
                fallback_model,
            )
            audio_bytes = retry_call(
                lambda: _request_with_model(fallback_model),
                max_retries=capped_retries,
                base_delay=base_delay,
                max_delay=10.0,
                logger=logger,
                label=f"TTS[{fallback_model}]",
            )
        else:
            raise

    out_raw_wav.write_bytes(audio_bytes)
    return out_raw_wav


def _normalize_scene_wav(raw_wav: Path, clean_wav: Path, target_lufs: float = -16.0) -> Path:
    """Standardize sample rate (24kHz mono 16-bit PCM), trim trailing dead air, and normalize loudness."""
    af = (
        "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,"
        f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=9,"
        "aresample=24000"
    )
    run_ffmpeg(
        [
            "-i", str(raw_wav),
            "-af", af,
            "-ac", "1",
            "-ar", "24000",
            "-c:a", "pcm_s16le",
            str(clean_wav),
        ],
        logger=logger,
    )
    return clean_wav


def _generate_silence_wav(dest: Path, duration_sec: float, sample_rate: int = 24000) -> Path:
    run_ffmpeg(
        [
            "-f", "lavfi",
            "-i", f"anullsrc=r={sample_rate}:cl=mono",
            "-t", f"{max(0.02, duration_sec):.3f}",
            "-c:a", "pcm_s16le",
            str(dest),
        ],
        logger=logger,
    )
    return dest


def _compute_proportional_scene_timings(
    wav_path: Path,
    scenes: list[dict[str, Any]],
    total_dur: float,
) -> list[dict[str, Any]]:
    """Map scene boundaries proportionally by spoken text length, snapped to nearby quiet valleys."""
    import wave as _wave

    import numpy as _np

    weights = [max(1, len(str(s.get("narration_hindi", "")).strip())) for s in scenes]
    total_w = float(sum(weights))

    # Optional RMS envelope (20ms bins) for snapping cuts onto natural breathing pauses
    env = None
    bin_sec = 0.02
    try:
        with _wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            arr = _np.frombuffer(raw, dtype=_np.int16).astype(_np.float32) / 32768.0
            step = max(1, int(sr * bin_sec))
            n_bins = max(1, len(arr) // step)
            env = _np.sqrt(_np.mean(arr[: n_bins * step].reshape(n_bins, step) ** 2, axis=1))
    except Exception:
        env = None

    boundaries = [0.0]
    acc = 0.0
    for idx, w in enumerate(weights[:-1]):
        acc += w / total_w
        est = acc * total_dur
        if env is not None and len(env) > 10:
            lo = max(1, int((est - 0.55) / bin_sec))
            hi = min(len(env) - 2, int((est + 0.55) / bin_sec))
            if hi > lo:
                valley_idx = lo + int(_np.argmin(env[lo : hi + 1]))
                est = max(boundaries[-1] + 1.2, min(total_dur - 0.8, valley_idx * bin_sec))
        boundaries.append(round(est, 3))
    boundaries.append(round(total_dur, 3))

    timings: list[dict[str, Any]] = []
    for idx, scene in enumerate(scenes):
        sid = int(scene.get("scene_id", idx + 1))
        st = boundaries[idx]
        en = max(st + 0.5, boundaries[idx + 1])
        timings.append(
            {
                "scene_id": sid,
                "start": round(st, 3),
                "speech_end": round(en, 3),
                "end": round(en, 3),
                "duration": round(en - st, 3),
                "audio_file": str(wav_path),
            }
        )
    return timings


def generate_voiceover(
    plan_path: Path = CURRENT_PLAN_PATH,
    output_wav: Path = VOICEOVER_PATH,
    timings_path: Path = SCENE_TIMINGS_PATH,
) -> dict[str, Any]:
    """Generate Hindi narration via Gemini 3.8 TTS (single-pass for Shorts to stay fast & avoid RPM limits)."""
    ensure_workspace()
    config = load_config()
    plan = load_json(plan_path)
    scenes = [s for s in (plan.get("scenes") or []) if str(s.get("narration_hindi", "")).strip()]
    if not scenes:
        raise RuntimeError("current_plan.json has no scenes to narrate.")

    gemini_cfg = config.get("gemini", {})
    audio_cfg = config.get("audio", {})
    model_name = str(gemini_cfg.get("tts_model", "gemini-3.8-flash-tts"))
    fallback_model = str(gemini_cfg.get("tts_fallback_model", "gemini-3.8-flash-lite-tts"))
    voice_name = str(gemini_cfg.get("tts_voice", "Charon"))
    sample_rate = int(gemini_cfg.get("tts_sample_rate", 24000))
    max_retries = int(gemini_cfg.get("max_retries", 2))
    base_delay = float(gemini_cfg.get("retry_base_delay_sec", 2.5))
    gap_sec = float(gemini_cfg.get("scene_audio_gap_sec", 0.18))
    target_lufs = float(audio_cfg.get("voice_lufs", -16.0))
    base_direction = (
        plan.get("voice_direction")
        or gemini_cfg.get(
            "tts_style_default",
            "gripping, energetic Hindi anime news documentary narrator, clear articulation",
        )
    )

    # Clear old scene audio
    for old in SCENE_AUDIO_DIR.glob("*.wav"):
        old.unlink(missing_ok=True)
    for old_txt in SCENE_AUDIO_DIR.glob("*.txt"):
        old_txt.unlink(missing_ok=True)

    # Gemini 3.8 TTS uses v1beta API surface
    client = get_genai_client(api_version="v1beta", timeout_ms=45_000)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    full_script_text = " ... ".join(str(s["narration_hindi"]).strip() for s in scenes)

    # Fast single-pass mode when total script is concise (Shorts & short updates <= ~1800 chars)
    if len(full_script_text) <= 1800:
        logger.info(
            "Single-pass TTS for %d scenes (%d chars, %s | voice=%s)...",
            len(scenes),
            len(full_script_text),
            model_name,
            voice_name,
        )
        raw_full = SCENE_AUDIO_DIR / "full_raw.wav"
        _synthesize_scene_wav(
            client=client,
            model_name=model_name,
            fallback_model=fallback_model,
            voice_name=voice_name,
            text=full_script_text,
            style_prompt=base_direction,
            out_raw_wav=raw_full,
            sample_rate=sample_rate,
            max_retries=max_retries,
            base_delay=base_delay,
        )
        _normalize_scene_wav(raw_full, output_wav, target_lufs=target_lufs)
        total_dur = get_media_duration(output_wav)
        if total_dur <= 0.5:
            raise RuntimeError(f"Single-pass TTS produced invalid duration: {total_dur:.2f}s")
        timings = _compute_proportional_scene_timings(output_wav, scenes, total_dur)
        timing_doc = {
            "voiceover_path": str(output_wav),
            "total_duration_sec": round(total_dur, 3),
            "sample_rate": sample_rate,
            "voice_name": voice_name,
            "model": model_name,
            "mode": "single_pass",
            "scenes": timings,
        }
        save_json(timings_path, timing_doc)
        logger.info("Single-pass voiceover ready: %s (%.2fs, %d scenes)", output_wav.name, total_dur, len(timings))
        emit_ci_notice(f"Single-pass TTS OK: {total_dur:.1f}s across {len(timings)} scenes")
        return timing_doc

    # Multi-batch mode for longer documentaries (>1800 chars)
    silence_wav = SCENE_AUDIO_DIR / "_gap.wav"
    _generate_silence_wav(silence_wav, gap_sec, sample_rate=sample_rate)

    concat_list: list[Path] = []
    timings = []
    cursor = 0.0

    for idx, scene in enumerate(scenes, start=1):
        sid = int(scene.get("scene_id", idx))
        narration = str(scene.get("narration_hindi", "")).strip()
        scene_style = str(scene.get("scene_voice_style", "")).strip()
        combined_style = f"{base_direction}; {scene_style}" if scene_style else base_direction

        raw_wav = SCENE_AUDIO_DIR / f"scene_{sid:02d}_raw.wav"
        clean_wav = SCENE_AUDIO_DIR / f"scene_{sid:02d}.wav"

        logger.info("Synthesizing scene %02d/%02d (%s | voice=%s)...", idx, len(scenes), model_name, voice_name)
        _synthesize_scene_wav(
            client=client,
            model_name=model_name,
            fallback_model=fallback_model,
            voice_name=voice_name,
            text=narration,
            style_prompt=combined_style,
            out_raw_wav=raw_wav,
            sample_rate=sample_rate,
            max_retries=max_retries,
            base_delay=base_delay,
        )
        _normalize_scene_wav(raw_wav, clean_wav, target_lufs=target_lufs)
        dur = get_media_duration(clean_wav)
        if dur <= 0.1:
            raise RuntimeError(f"Scene {sid} audio rendered invalid duration: {dur:.3f}s")

        start_t = round(cursor, 3)
        end_t = round(cursor + dur, 3)
        concat_list.append(clean_wav)

        if idx < len(scenes) and gap_sec > 0:
            concat_list.append(silence_wav)
            cursor = end_t + gap_sec
            scene_total_end = round(cursor, 3)
        else:
            cursor = end_t
            scene_total_end = end_t

        timings.append(
            {
                "scene_id": sid,
                "start": start_t,
                "speech_end": end_t,
                "end": scene_total_end,
                "duration": round(scene_total_end - start_t, 3),
                "audio_file": str(clean_wav),
            }
        )
        logger.info("  -> Scene %02d duration: %.2fs (timeline %.2f -> %.2f)", sid, dur, start_t, scene_total_end)

    # Stitch all scene WAV files seamlessly via FFmpeg concat demuxer
    concat_file = SCENE_AUDIO_DIR / "concat.txt"
    with concat_file.open("w", encoding="utf-8") as f:
        for wav_path in concat_list:
            safe_p = str(wav_path.resolve()).replace("\\", "/").replace("'", r"'\''")
            f.write(f"file '{safe_p}'\n")

    run_ffmpeg(
        [
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-c:a", "pcm_s16le",
            "-ar", str(sample_rate),
            "-ac", "1",
            str(output_wav),
        ],
        logger=logger,
    )

    total_dur = get_media_duration(output_wav)
    timing_doc = {
        "voiceover_path": str(output_wav),
        "total_duration_sec": round(total_dur, 3),
        "sample_rate": sample_rate,
        "voice_name": voice_name,
        "model": model_name,
        "mode": "per_scene",
        "scenes": timings,
    }
    save_json(timings_path, timing_doc)
    logger.info("Stitched voiceover saved: %s (%.2fs total)", output_wav, total_dur)
    return timing_doc


if __name__ == "__main__":
    info = generate_voiceover()
    logger.info("Voiceover ready: %.2fs across %d scenes", info["total_duration_sec"], len(info["scenes"]))
