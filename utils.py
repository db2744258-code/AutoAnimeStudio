"""Shared utilities for AutoAnimeStudio.

Provides cross-platform path management, logging, JSON I/O, FFmpeg detection,
retry helpers, font discovery (Devanagari + bold display), and Gemini client setup.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
ENV_PATH = BASE_DIR / ".env"
HISTORY_PATH = BASE_DIR / "history.json"
STYLE_GUIDE_PDF = BASE_DIR / "style_guide.pdf"
STYLE_CONFIG_PATH = BASE_DIR / "style_config.json"
CURRENT_NEWS_PATH = BASE_DIR / "current_news.json"
PERFORMANCE_REPORT_PATH = BASE_DIR / "performance_report.json"
CURRENT_PLAN_PATH = BASE_DIR / "current_plan.json"
LOG_PATH = BASE_DIR / "automation.log"

AVATAR_DIR = BASE_DIR / "avatar"
RAW_CLIPS_DIR = BASE_DIR / "raw_clips"
TEMP_ASSETS_DIR = BASE_DIR / "temp_assets"
GENERATED_VIDEOS_DIR = BASE_DIR / "generated_videos"
UPLOADED_VIDEOS_DIR = BASE_DIR / "uploaded_videos"

SCENE_AUDIO_DIR = TEMP_ASSETS_DIR / "scene_audio"
PREPARED_MEDIA_DIR = TEMP_ASSETS_DIR / "prepared_media"
SCENE_TIMINGS_PATH = TEMP_ASSETS_DIR / "scene_timings.json"
MEDIA_MANIFEST_PATH = TEMP_ASSETS_DIR / "media_manifest.json"
AVATAR_OVERLAY_PATH = TEMP_ASSETS_DIR / "avatar_overlay.mov"

VOICEOVER_PATH = GENERATED_VIDEOS_DIR / "voiceover.wav"
THUMBNAIL_PATH = GENERATED_VIDEOS_DIR / "thumbnail.jpg"

REQUIRED_DIRS = [
    AVATAR_DIR,
    RAW_CLIPS_DIR,
    TEMP_ASSETS_DIR,
    SCENE_AUDIO_DIR,
    PREPARED_MEDIA_DIR,
    GENERATED_VIDEOS_DIR,
    UPLOADED_VIDEOS_DIR,
]

T = TypeVar("T")


def ensure_workspace() -> None:
    """Create all required workspace directories and initial history.json if missing."""
    for folder in REQUIRED_DIRS:
        folder.mkdir(parents=True, exist_ok=True)
    if not HISTORY_PATH.exists():
        save_json(HISTORY_PATH, {"covered_items": [], "uploads": []})


def load_env() -> None:
    """Load environment variables from workspace .env without overriding shell vars."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    else:
        load_dotenv(override=False)


def get_logger(name: str = "AutoAnimeStudio") -> logging.Logger:
    """Configure and return a logger writing to both console and automation.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    try:
        fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def emit_ci_notice(message: str, level: str = "notice") -> None:
    """Emit a GitHub Actions annotation when running in CI (no-op locally)."""
    if os.getenv("GITHUB_ACTIONS", "").lower() != "true":
        return
    clean = str(message).replace("\r", " ").replace("\n", " | ")[:450]
    tag = "error" if level == "error" else ("warning" if level == "warning" else "notice")
    print(f"::{tag}::{clean}", flush=True)


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load config.json."""
    if not config_path.exists():
        raise FileNotFoundError(f"Missing configuration file: {config_path}")
    return load_json(config_path)


def load_json(path: Path, default: Any = None) -> Any:
    """Safely load JSON from disk with UTF-8 encoding."""
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> Path:
    """Atomically write JSON with UTF-8 encoding and pretty formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)
    return path


def slugify(text: str, max_len: int = 48) -> str:
    """Create a filesystem-safe slug from a title."""
    cleaned = re.sub(r"[^\w\s-]", "", text, flags=re.ASCII).strip().lower()
    cleaned = re.sub(r"[-\s]+", "_", cleaned)
    return (cleaned[:max_len].strip("_")) or "anime_update"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def find_ffmpeg() -> Optional[str]:
    """Return path to ffmpeg binary, checking PATH and imageio-ffmpeg fallback."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def find_ffprobe() -> Optional[str]:
    """Return path to ffprobe binary if available."""
    return shutil.which("ffprobe")


def check_ffmpeg_status() -> dict[str, Any]:
    """Inspect FFmpeg / FFprobe installation and return install guidance if absent."""
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    version = None
    if ffmpeg:
        try:
            proc = subprocess.run(
                [ffmpeg, "-version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                version = proc.stdout.splitlines()[0].strip()
        except Exception:
            version = None

    return {
        "ffmpeg_found": bool(ffmpeg),
        "ffmpeg_path": ffmpeg,
        "ffmpeg_version": version,
        "ffprobe_found": bool(ffprobe),
        "ffprobe_path": ffprobe,
        "install_windows": "winget install Gyan.FFmpeg   (or: choco install ffmpeg)",
        "install_linux": "sudo apt-get update && sudo apt-get install -y ffmpeg",
        "install_macos": "brew install ffmpeg",
    }


def require_ffmpeg() -> str:
    """Return ffmpeg executable path or raise RuntimeError with install commands."""
    exe = find_ffmpeg()
    if not exe:
        raise RuntimeError(
            "FFmpeg is not installed or not on PATH.\n"
            "  Windows: winget install Gyan.FFmpeg   (or: choco install ffmpeg)\n"
            "  Linux:   sudo apt-get install -y ffmpeg\n"
            "  macOS:   brew install ffmpeg\n"
            "Restart your terminal after installation."
        )
    return exe


def run_ffmpeg(
    args: list[str],
    logger: Optional[logging.Logger] = None,
    timeout: int = 300,
    stdin_pipe: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    """Execute an ffmpeg command with clear error reporting."""
    ffmpeg = require_ffmpeg()
    cmd = [ffmpeg, "-y", "-hide_banner", *args]
    if logger:
        logger.debug("Running FFmpeg: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.PIPE if stdin_pipe else subprocess.DEVNULL,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {err}")
    return proc


def get_media_duration(path: Path) -> float:
    """Probe duration in seconds of an audio/video file using ffprobe, wave, or ffmpeg."""
    if not path.exists():
        return 0.0

    ffprobe = find_ffprobe()
    if ffprobe:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return float(proc.stdout.strip())
        except Exception:
            pass

    if path.suffix.lower() == ".wav":
        import wave

        try:
            with wave.open(str(path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return frames / float(rate)
        except Exception:
            pass

    ffmpeg = find_ffmpeg()
    if ffmpeg:
        try:
            proc = subprocess.run(
                [ffmpeg, "-i", str(path)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
            if match:
                h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
                return h * 3600 + m * 60 + s
        except Exception:
            pass

    return 0.0


def retry_call(
    fn: Callable[[], T],
    max_retries: int = 4,
    base_delay: float = 2.0,
    max_delay: float = 45.0,
    logger: Optional[logging.Logger] = None,
    label: str = "operation",
    retryable_substrings: tuple[str, ...] = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "rate limit",
        "resource_exhausted",
        "quota",
        "timeout",
        "temporarily unavailable",
        "connection",
        "broken pipe",
    ),
) -> T:
    """Retry a callable with exponential backoff on transient/rate-limit errors."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc).lower()
            is_retryable = any(token in msg for token in retryable_substrings)
            if not is_retryable or attempt >= max_retries:
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            if logger:
                logger.warning(
                    "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                    label,
                    attempt,
                    max_retries,
                    exc,
                    delay,
                )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


_KEY_ROTATION_IDX = 0


def get_gemini_api_keys() -> list[str]:
    """Return deduplicated Gemini API keys from GEMINI_API_KEY and GEMINI_API_KEYS."""
    load_env()
    raw: list[str] = []
    primary = os.getenv("GEMINI_API_KEY", "").strip()
    if primary:
        raw.append(primary)
    extra = os.getenv("GEMINI_API_KEYS", "").strip()
    if extra:
        raw.extend(part.strip() for part in extra.replace("\n", ",").split(","))
    out: list[str] = []
    for k in raw:
        if k and not k.lower().startswith("your_") and k not in out:
            out.append(k)
    return out


def get_gemini_api_key() -> Optional[str]:
    """Read active GEMINI_API_KEY (supports rotation across GEMINI_API_KEYS)."""
    keys = get_gemini_api_keys()
    if not keys:
        return None
    return keys[_KEY_ROTATION_IDX % len(keys)]


def rotate_gemini_api_key() -> Optional[str]:
    """Advance to the next backup key if multiple keys are configured."""
    global _KEY_ROTATION_IDX
    keys = get_gemini_api_keys()
    if len(keys) <= 1:
        return keys[0] if keys else None
    _KEY_ROTATION_IDX = (_KEY_ROTATION_IDX + 1) % len(keys)
    return keys[_KEY_ROTATION_IDX]


def get_genai_client(api_version: Optional[str] = None, timeout_ms: int = 45_000, api_key: Optional[str] = None):
    """Create a configured google-genai Client with optional explicit backup api_key."""
    chosen_key = api_key or get_gemini_api_key()
    if not chosen_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing or empty. Set it in .env or GitHub Secrets."
        )
    from google import genai  # type: ignore

    http_options: dict[str, Any] = {"timeout": timeout_ms}
    if api_version:
        http_options["api_version"] = api_version
    return genai.Client(api_key=chosen_key, http_options=http_options)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON cleanly even if wrapped in markdown fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not parse JSON object from model output: {text[:240]}")


def find_display_font(preferred: str = "", require_devanagari: bool = False) -> Optional[str]:
    """Locate a bold display / Devanagari-capable TTF/OTF font on Windows, Linux, or macOS."""
    candidates: list[str] = []
    if preferred:
        candidates.append(preferred)

    # Local fonts folder override
    local_fonts = BASE_DIR / "fonts"
    if local_fonts.exists():
        for ext in ("*.ttf", "*.otf"):
            candidates.extend(str(p) for p in sorted(local_fonts.glob(ext)))

    if require_devanagari:
        candidates.extend([
            # Windows Devanagari fonts
            r"C:\Windows\Fonts\NirmalaB.ttf",
            r"C:\Windows\Fonts\Nirmala.ttf",
            r"C:\Windows\Fonts\MangalB.ttf",
            r"C:\Windows\Fonts\Mangal.ttf",
            # Linux Devanagari fonts
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.otf",
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
            "/usr/share/fonts/truetype/samyak-fonts/Samyak-Devanagari.ttf",
        ])

    # General bold Latin/display fonts
    candidates.extend([
        r"C:\Windows\Fonts\impact.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ])

    for path in candidates:
        if path and Path(path).exists():
            return path
    return None


def hex_to_rgb(hex_color: str, fallback: tuple[int, int, int] = (255, 46, 84)) -> tuple[int, int, int]:
    """Convert '#RRGGBB' to an (R, G, B) tuple."""
    h = (hex_color or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return fallback
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return fallback


def hex_to_ffmpeg_color(hex_color: str, alpha: float = 1.0) -> str:
    """Convert '#RRGGBB' to FFmpeg color syntax '0xRRGGBB@alpha'."""
    r, g, b = hex_to_rgb(hex_color)
    return f"0x{r:02X}{g:02X}{b:02X}@{max(0.0, min(1.0, alpha)):.2f}"
