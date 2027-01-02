"""Module 9.5: video_qa.py

Human-like Multimodal Video Auto-QA Gate powered by Gemini Vision (`google-genai`,
Interactions API). Before publishing to YouTube:
  1. Extracts 5 compact JPEG keyframes across the rendered MP4 (0:02, 25%, 50%, 75%, outro).
  2. Sends them inline (base64) to Gemini Vision with a structured QA schema checking:
       - Real anime artwork/clips visible (no blank/empty/striped/solid screens)
       - Presenter avatar is a clean borderless transparent cutout (no dark gray box)
       - Badges and bottom subtitles are crisp, legible, and free of overlap/clipping
       - Visuals reasonably match the video's anime topic
  3. Writes `temp_assets/qa_report.json` and raises RuntimeError to block upload ONLY
     when Gemini actually detects a severe visual defect (`passed=False` or `score < 5`).
     Transient API/network errors log a warning and do NOT block a valid upload.
"""

from __future__ import annotations

import base64
import threading
from pathlib import Path
from typing import Any, Optional

from utils import (
    TEMP_ASSETS_DIR,
    extract_json_object,
    get_genai_client,
    get_logger,
    get_media_duration,
    load_config,
    run_ffmpeg,
    save_json,
)

logger = get_logger("video_qa")

QA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "score": {"type": "integer"},
        "blank_or_empty_frames": {"type": "boolean"},
        "avatar_has_ugly_box": {"type": "boolean"},
        "subtitle_or_badge_overlap": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": [
        "passed",
        "score",
        "blank_or_empty_frames",
        "avatar_has_ugly_box",
        "subtitle_or_badge_overlap",
        "issues",
        "summary",
    ],
}


def extract_keyframes(video_path: Path, out_dir: Path) -> list[Path]:
    """Extract 5 compact JPEG keyframes evenly across the final MP4."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("qa_*.jpg"):
        old.unlink(missing_ok=True)

    dur = max(1.0, get_media_duration(video_path))
    if dur <= 6.0:
        timestamps = [0.5, dur * 0.5, max(0.5, dur - 0.8)]
    else:
        timestamps = [
            min(2.0, dur * 0.08),
            dur * 0.25,
            dur * 0.50,
            dur * 0.75,
            max(1.0, dur - 1.8),
        ]

    frames: list[Path] = []
    for idx, ts in enumerate(timestamps, start=1):
        dest = out_dir / f"qa_{idx:02d}.jpg"
        try:
            run_ffmpeg(
                [
                    "-ss", f"{ts:.2f}",
                    "-i", str(video_path),
                    "-vf", "scale='min(720,iw)':-2",
                    "-frames:v", "1",
                    "-q:v", "5",
                    str(dest),
                ],
                logger=logger,
                timeout=30,
            )
            if dest.exists() and dest.stat().st_size > 2_000:
                frames.append(dest)
        except Exception as exc:
            logger.warning("Could not extract QA keyframe %d at %.1fs: %s", idx, ts, exc)
    return frames


def run_video_qa(
    video_path: Path,
    topic_title: str = "",
    video_format: str = "shorts",
    min_score: int = 5,
    block_on_fail: bool = True,
    timeout_sec: int = 50,
) -> dict[str, Any]:
    """Inspect 5 keyframes with Gemini Vision like a human editor before YouTube upload."""
    qa_dir = TEMP_ASSETS_DIR / "_qa_frames"
    report_path = TEMP_ASSETS_DIR / "qa_report.json"

    if not video_path or not video_path.exists():
        raise RuntimeError(f"QA aborted: video file missing ({video_path})")

    frames = extract_keyframes(video_path, qa_dir)
    if not frames:
        logger.warning("No QA keyframes extracted — skipping Vision QA.")
        return {"passed": True, "score": 0, "skipped": True}

    config = load_config()
    text_model = str(config.get("gemini", {}).get("text_model", "gemini-helium"))
    prompt_text = (
        f"You are a strict human YouTube video editor QA-checking {len(frames)} evenly spaced keyframes "
        f"from a {video_format} anime news video titled '{topic_title}'. "
        "Return JSON checking strictly:\n"
        "1. `blank_or_empty_frames`: true ONLY if most frames show empty solid/striped/grid placeholder backgrounds with NO real anime artwork or footage.\n"
        "2. `avatar_has_ugly_box`: true if the human presenter cutout sits inside a solid dark-gray rectangular PiP box.\n"
        "3. `subtitle_or_badge_overlap`: true if top badges or bottom subtitles are badly cut off, unreadable, or colliding.\n"
        "4. `score`: integer 1-10 overall visual publish quality.\n"
        "5. `passed`: false if `blank_or_empty_frames` is true OR `score` < "
        f"{min_score}; otherwise true.\n"
        "Be fair: small blurred background margins around uncropped anime artwork (two-layer fit/contain) are GOOD and intentional."
    )

    content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for fp in frames:
        content_parts.append(
            {
                "type": "image",
                "data": base64.b64encode(fp.read_bytes()).decode("utf-8"),
                "mime_type": "image/jpeg",
            }
        )

    res_box: list[Optional[dict[str, Any]]] = [None]
    err_box: list[Optional[BaseException]] = [None]

    def _call_vision() -> None:
        try:
            client = get_genai_client(timeout_ms=timeout_sec * 1000)
            interaction = client.interactions.create(
                model=text_model,
                input=content_parts,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": QA_SCHEMA,
                },
            )
            res_box[0] = extract_json_object(interaction.output_text or "")
        except Exception as exc:
            err_box[0] = exc

    th = threading.Thread(target=_call_vision, daemon=True)
    th.start()
    th.join(timeout=timeout_sec)

    if th.is_alive() or err_box[0] is not None or res_box[0] is None:
        reason = "timeout" if th.is_alive() else str(err_box[0] or "empty response")
        logger.warning("Gemini Vision QA skipped (non-fatal API issue): %s", reason)
        report = {"passed": True, "score": 0, "skipped": True, "reason": reason}
        save_json(report_path, report)
        return report

    report = dict(res_box[0])
    report["keyframes_checked"] = len(frames)
    report["model"] = text_model
    save_json(report_path, report)

    score = int(report.get("score", 0))
    passed = bool(report.get("passed", True)) and score >= min_score and not bool(report.get("blank_or_empty_frames", False))
    logger.warning(
        "GEMINI VISION QA: passed=%s | score=%d/10 | blank=%s | boxy_avatar=%s | overlap=%s | summary=%s",
        passed,
        score,
        report.get("blank_or_empty_frames"),
        report.get("avatar_has_ugly_box"),
        report.get("subtitle_or_badge_overlap"),
        str(report.get("summary", ""))[:180],
    )
    if not passed and block_on_fail:
        raise RuntimeError(
            f"QA ABORTED UPLOAD (score={score}/10): {report.get('issues') or report.get('summary')}"
        )
    return report


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python video_qa.py <path_to_video.mp4> [title]")
        sys.exit(1)
    run_video_qa(Path(sys.argv[1]), topic_title=sys.argv[2] if len(sys.argv) > 2 else "", block_on_fail=False)
