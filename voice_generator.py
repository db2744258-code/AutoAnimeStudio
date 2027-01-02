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

import asyncio
import base64
import re
import threading
from pathlib import Path
from typing import Any, Optional

from utils import (
    CURRENT_PLAN_PATH,
    SCENE_AUDIO_DIR,
    SCENE_TIMINGS_PATH,
    VOICEOVER_PATH,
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
try:
    from utils import get_gemini_api_keys, rotate_gemini_api_key  # type: ignore
except ImportError:  # pragma: no cover - local legacy utils compatibility
    get_gemini_api_keys = lambda: []  # type: ignore
    rotate_gemini_api_key = lambda: None  # type: ignore

logger = get_logger("voice_generator")


def apply_pronunciation_fixes(text: str, config: dict[str, Any]) -> str:
    """Apply TTS pronunciation dictionary (longest terms first) before synthesis."""
    pron_cfg = config.get("tts_pronunciation", {})
    if not pron_cfg.get("enabled", True):
        return text
    mapping: dict[str, str] = dict(pron_cfg.get("dictionary") or {})
    if not mapping:
        return text
    out = text or ""
    # Replace longer multi-word phrases first so 'Year of the Sheep' beats shorter keys
    for term in sorted(mapping.keys(), key=len, reverse=True):
        phonetic = str(mapping[term]).strip()
        if not term or not phonetic:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags=re.IGNORECASE)
        out = pattern.sub(phonetic, out)
    return out


def _synthesize_edge_tts_fallback(
    text: str,
    out_raw_wav: Path,
    voice: str = "hi-IN-MadhurNeural",
    sample_rate: int = 24000,
) -> Path:
    """Free unlimited Hindi neural TTS fallback via edge-tts (used ONLY if Gemini TTS times out)."""
    import edge_tts  # type: ignore

    tmp_mp3 = out_raw_wav.with_suffix(".edge.mp3")

    async def _run() -> None:
        comm = edge_tts.Communicate(text, voice=voice, rate="+4%")
        await comm.save(str(tmp_mp3))

    asyncio.run(_run())
    if not tmp_mp3.exists() or tmp_mp3.stat().st_size < 1000:
        raise RuntimeError("edge-tts produced empty audio file.")
    run_ffmpeg(
        ["-i", str(tmp_mp3), "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out_raw_wav)],
        logger=logger,
    )
    tmp_mp3.unlink(missing_ok=True)
    return out_raw_wav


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
    hard_timeout_sec: int = 60,
    edge_voice: str = "hi-IN-MadhurNeural",
) -> tuple[Path, str]:
    """Call Gemini 3.8 TTS with key rotation + hard daemon-thread timeout + free edge-tts fallback."""

    def _make_active_client() -> Any:
        try:
            rotated_key = rotate_gemini_api_key()
            if rotated_key:
                return get_genai_client(api_version="v1beta", timeout_ms=hard_timeout_sec * 1000, api_key=rotated_key)
        except TypeError:
            pass
        return client

    def _request_with_model(chosen_model: str) -> bytes:
        active_client = _make_active_client()

        def _invoke():
            return active_client.interactions.create(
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
                response_format={
                    "type": "audio",
                    "mime_type": "audio/wav",
                    "sample_rate": sample_rate,
                },
                generation_config={
                    "speech_config": [
                        {"voice": voice_name},
                    ]
                },
            )

        res_box: list[Any] = [None]
        err_box: list[Optional[BaseException]] = [None]

        def _runner() -> None:
            try:
                res_box[0] = _invoke()
            except Exception as exc:
                err_box[0] = exc

        th = threading.Thread(target=_runner, daemon=True)
        th.start()
        th.join(timeout=max(20, hard_timeout_sec))
        if th.is_alive():
            raise TimeoutError(f"Hard {hard_timeout_sec}s timeout on TTS model {chosen_model}")
        if err_box[0] is not None:
            raise err_box[0]
        interaction = res_box[0]

        audio_out = getattr(interaction, "output_audio", None)
        if not audio_out or not getattr(audio_out, "data", None):
            raise RuntimeError(f"Gemini TTS ({chosen_model}) returned no audio data.")
        return base64.b64decode(audio_out.data)

    n_keys = max(1, len(get_gemini_api_keys()))
    primary_tries = min(max(2, n_keys), 3)
    try:
        audio_bytes = retry_call(
            lambda: _request_with_model(model_name),
            max_retries=primary_tries,
            base_delay=base_delay,
            logger=logger,
            label=f"TTS[{model_name}]",
        )
        out_raw_wav.write_bytes(audio_bytes)
        return out_raw_wav, "gemini"
    except Exception as exc:
        if fallback_model and fallback_model != model_name:
            logger.warning(
                "Primary TTS model %s failed (%s) — trying fallback %s with rotated keys.",
                model_name,
                exc,
                fallback_model,
            )
            try:
                audio_bytes = retry_call(
                    lambda: _request_with_model(fallback_model),
                    max_retries=2,
                    base_delay=base_delay,
                    logger=logger,
                    label=f"TTS[{fallback_model}]",
                )
                out_raw_wav.write_bytes(audio_bytes)
                return out_raw_wav, "gemini"
            except Exception as fb_exc:
                logger.warning(
                    "Fallback Gemini TTS %s also failed (%s) — switching to free edge-tts (%s)!",
                    fallback_model,
                    fb_exc,
                    edge_voice,
                )
        else:
            logger.warning("Gemini TTS failed (%s) — switching to free edge-tts (%s)!", exc, edge_voice)

    _synthesize_edge_tts_fallback(text, out_raw_wav, voice=edge_voice, sample_rate=sample_rate)
    return out_raw_wav, "edge_tts"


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


def generate_voiceover(
    plan_path: Path = CURRENT_PLAN_PATH,
    output_wav: Path = VOICEOVER_PATH,
    timings_path: Path = SCENE_TIMINGS_PATH,
) -> dict[str, Any]:
    """Generate per-scene Hindi narration via Gemini 3.8 TTS and stitch voiceover.wav."""
    ensure_workspace()
    config = load_config()
    plan = load_json(plan_path)
    scenes = plan.get("scenes") or []
    if not scenes:
        raise RuntimeError("current_plan.json has no scenes to narrate.")

    gemini_cfg = config.get("gemini", {})
    audio_cfg = config.get("audio", {})
    model_name = str(gemini_cfg.get("tts_model", "gemini-3.8-flash-tts"))
    fallback_model = str(gemini_cfg.get("tts_fallback_model", "gemini-3.8-flash-lite-tts"))
    voice_name = str(gemini_cfg.get("tts_voice", "Charon"))
    sample_rate = int(gemini_cfg.get("tts_sample_rate", 24000))
    max_retries = int(gemini_cfg.get("max_retries", 4))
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
    hard_timeout_sec = int(gemini_cfg.get("tts_hard_timeout_sec", 45))
    client = get_genai_client(api_version="v1beta", timeout_ms=hard_timeout_sec * 1000)

    silence_wav = SCENE_AUDIO_DIR / "_gap.wav"
    _generate_silence_wav(silence_wav, gap_sec, sample_rate=sample_rate)

    concat_list: list[Path] = []
    timings: list[dict[str, Any]] = []
    cursor = 0.0
    edge_voice = str(gemini_cfg.get("edge_tts_voice", "hi-IN-MadhurNeural"))
    use_edge_direct = False
    consecutive_gemini_fails = 0

    for idx, scene in enumerate(scenes, start=1):
        sid = int(scene.get("scene_id", idx))
        raw_narration = str(scene.get("narration_hindi", "")).strip()
        if not raw_narration:
            continue
        narration = apply_pronunciation_fixes(raw_narration, config)
        if narration != raw_narration:
            logger.info("  -> Pronunciation pre-check applied on scene %02d", sid)

        scene_style = str(scene.get("scene_voice_style", "")).strip()
        combined_style = f"{base_direction}; {scene_style}" if scene_style else base_direction

        raw_wav = SCENE_AUDIO_DIR / f"scene_{sid:02d}_raw.wav"
        clean_wav = SCENE_AUDIO_DIR / f"scene_{sid:02d}.wav"

        if use_edge_direct:
            logger.info("Synthesizing scene %02d/%02d (edge-tts circuit-breaker | voice=%s)...", idx, len(scenes), edge_voice)
            _synthesize_edge_tts_fallback(narration, raw_wav, voice=edge_voice, sample_rate=sample_rate)
        else:
            logger.info("Synthesizing scene %02d/%02d (%s | voice=%s)...", idx, len(scenes), model_name, voice_name)
            try:
                _, provider_used = _synthesize_scene_wav(
                    client=client,
                    model_name=model_name,
                    fallback_model=fallback_model,
                    voice_name=voice_name,
                    text=narration,
                    style_prompt=combined_style,
                    out_raw_wav=raw_wav,
                    sample_rate=sample_rate,
                    max_retries=min(2, max_retries),
                    base_delay=base_delay,
                    hard_timeout_sec=hard_timeout_sec,
                    edge_voice=edge_voice,
                )
                if provider_used == "gemini":
                    consecutive_gemini_fails = 0
                else:
                    consecutive_gemini_fails += 1
                    if consecutive_gemini_fails >= 2:
                        logger.warning("Switching remaining scenes to edge-tts (%s) after 2 Gemini TTS timeouts.", edge_voice)
                        use_edge_direct = True
            except Exception as exc:
                logger.warning("Scene %02d TTS hard-fallback to edge-tts (%s)", sid, exc)
                _synthesize_edge_tts_fallback(narration, raw_wav, voice=edge_voice, sample_rate=sample_rate)
                consecutive_gemini_fails += 1
                if consecutive_gemini_fails >= 2:
                    logger.warning("Switching remaining scenes to edge-tts (%s) to avoid repeated timeouts.", edge_voice)
                    use_edge_direct = True
        _normalize_scene_wav(raw_wav, clean_wav, target_lufs=target_lufs)
        dur = get_media_duration(clean_wav)
        if dur <= 0.1:
            raise RuntimeError(f"Scene {sid} audio rendered invalid duration: {dur:.3f}s")

        # Keep clean scene audio in concat list
        start_t = round(cursor, 3)
        end_t = round(cursor + dur, 3)
        concat_list.append(clean_wav)

        # Add inter-scene breath except after final scene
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

    output_wav.parent.mkdir(parents=True, exist_ok=True)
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
        "scenes": timings,
    }
    save_json(timings_path, timing_doc)
    logger.info("Stitched voiceover saved: %s (%.2fs total)", output_wav, total_dur)
    return timing_doc


if __name__ == "__main__":
    info = generate_voiceover()
    logger.info("Voiceover ready: %.2fs across %d scenes", info["total_duration_sec"], len(info["scenes"]))
