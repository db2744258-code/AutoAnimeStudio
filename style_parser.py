"""Module 1: style_parser.py

Reads `style_guide.pdf` using PyMuPDF (pymupdf) or pypdf and converts its design,
pacing, documentary aesthetic, and voice tone rules into structured `style_config.json`
via the Gemini API (`google-genai`). Falls back gracefully to the built-in Anime News
Documentary style preset when `style_guide.pdf` or `GEMINI_API_KEY` is unavailable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from utils import (
    STYLE_CONFIG_PATH,
    STYLE_GUIDE_PDF,
    ensure_workspace,
    extract_json_object,
    get_gemini_api_key,
    get_genai_client,
    get_logger,
    load_config,
    retry_call,
    save_json,
    utc_now_iso,
)

logger = get_logger("style_parser")

STYLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "brand_name": {"type": "string"},
        "documentary_vibe": {"type": "string"},
        "color_palette": {
            "type": "object",
            "properties": {
                "bg_top": {"type": "string"},
                "bg_bottom": {"type": "string"},
                "accent_primary": {"type": "string"},
                "accent_secondary": {"type": "string"},
                "accent_cyan": {"type": "string"},
                "text_primary": {"type": "string"},
                "text_muted": {"type": "string"},
                "badge_bg": {"type": "string"},
            },
            "required": [
                "bg_top",
                "bg_bottom",
                "accent_primary",
                "accent_secondary",
                "text_primary",
            ],
        },
        "typography": {
            "type": "object",
            "properties": {
                "headline_style": {"type": "string"},
                "subtitle_style": {"type": "string"},
                "badge_labels": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["headline_style", "subtitle_style", "badge_labels"],
        },
        "pacing": {
            "type": "object",
            "properties": {
                "hook_max_sec": {"type": "number"},
                "max_static_shot_sec": {"type": "number"},
                "clip_cut_range_sec": {"type": "array", "items": {"type": "number"}},
                "energy_curve": {"type": "string"},
            },
            "required": ["hook_max_sec", "max_static_shot_sec", "energy_curve"],
        },
        "visual_effects": {
            "type": "array",
            "items": {"type": "string"},
        },
        "voice_tone": {
            "type": "object",
            "properties": {
                "persona": {"type": "string"},
                "emotion": {"type": "string"},
                "speed_note": {"type": "string"},
                "tts_style_prompt": {"type": "string"},
            },
            "required": ["persona", "emotion", "tts_style_prompt"],
        },
        "language_rules": {
            "type": "object",
            "properties": {
                "primary_script": {"type": "string"},
                "hinglish_ratio": {"type": "string"},
                "audience_addressing": {"type": "string"},
                "forbidden_phrases": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["primary_script", "hinglish_ratio", "audience_addressing"],
        },
    },
    "required": [
        "brand_name",
        "documentary_vibe",
        "color_palette",
        "typography",
        "pacing",
        "visual_effects",
        "voice_tone",
        "language_rules",
    ],
}


def default_style_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return the default Pure Anime News Documentary style configuration."""
    aesthetic = config.get("aesthetic", {})
    gemini_cfg = config.get("gemini", {})
    channel_cfg = config.get("channel", {})
    return {
        "source": "default_preset",
        "updated_at": utc_now_iso(),
        "brand_name": channel_cfg.get("name", "AutoAnimeStudio"),
        "documentary_vibe": (
            "Dark moody anime news documentary with cinematic contrast, subtle halftone "
            "and manga speed-line textures, glowing neon-crimson/gold borders, crisp "
            "chapter badges, and dynamic host avatar reaction cuts."
        ),
        "color_palette": {
            "bg_top": aesthetic.get("bg_top", "#090B16"),
            "bg_bottom": aesthetic.get("bg_bottom", "#150D26"),
            "accent_primary": aesthetic.get("accent_primary", "#FF2E54"),
            "accent_secondary": aesthetic.get("accent_secondary", "#FFC83D"),
            "accent_cyan": aesthetic.get("accent_cyan", "#00E5FF"),
            "text_primary": aesthetic.get("text_primary", "#FFFFFF"),
            "text_muted": aesthetic.get("text_muted", "#C8CFE3"),
            "badge_bg": "#D91B42",
        },
        "typography": {
            "headline_style": "Ultra-bold uppercase condensed with dark stroke and glow shadow",
            "subtitle_style": "High-contrast bold Hinglish/Hindi chunks, bottom-safe margin, active accent highlight",
            "badge_labels": aesthetic.get(
                "badge_defaults",
                ["BREAKING UPDATE", "NEW RELEASE", "FAN REACTION", "DEEP DIVE", "WHAT'S NEXT"],
            ),
        },
        "pacing": {
            "hook_max_sec": 4.0,
            "max_static_shot_sec": 4.5,
            "clip_cut_range_sec": [2.0, 4.0],
            "energy_curve": "Explosive 0-4s hook -> brisk update breakdown -> community reaction pulse -> punchy CTA",
        },
        "visual_effects": [
            "dark_vignette",
            "subtle_halftone_dots",
            "manga_speedlines",
            "glowing_accent_border",
            "ken_burns_zoom_pan",
            "source_credit_watermark",
        ],
        "voice_tone": {
            "persona": "Passionate Indian anime news anchor & documentary storyteller",
            "emotion": "Urgent, curious, dramatic yet trustworthy — never robotic",
            "speed_note": "Fast-crisp on hook (1.08x feel), measured documentary weight on key reveals",
            "tts_style_prompt": gemini_cfg.get(
                "tts_style_default",
                "gripping, energetic Hindi anime news documentary narrator, clear articulation, crisp dramatic pauses, natural Hinglish pronunciation",
            ),
        },
        "language_rules": {
            "primary_script": "Natural Hinglish (Devanagari Hindi mixed with clear English anime terms like Season 3, Trailer, Studio, Release Date)",
            "hinglish_ratio": "70% natural conversational Hindi, 30% familiar English anime terms",
            "audience_addressing": "Speak directly to Indian anime fans using energetic, relatable tone (dosto, bhai, dekho, fans)",
            "forbidden_phrases": [
                "as an AI",
                "in conclusion",
                "welcome back to my channel guys without hook",
            ],
        },
    }


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text from style_guide.pdf using pymupdf first, falling back to pypdf."""
    text_parts: list[str] = []

    try:
        import fitz  # type: ignore  # PyMuPDF

        with fitz.open(str(pdf_path)) as doc:
            for page_idx, page in enumerate(doc, start=1):
                page_txt = page.get_text("text").strip()
                if page_txt:
                    text_parts.append(f"--- Page {page_idx} ---\n{page_txt}")
        if text_parts:
            logger.info("Extracted %d pages from %s via PyMuPDF.", len(text_parts), pdf_path.name)
            return "\n\n".join(text_parts)
    except ImportError:
        logger.debug("PyMuPDF not installed; trying pypdf.")
    except Exception as exc:
        logger.warning("PyMuPDF read failed (%s); falling back to pypdf.", exc)

    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            page_txt = (page.extract_text() or "").strip()
            if page_txt:
                text_parts.append(f"--- Page {page_idx} ---\n{page_txt}")
        if text_parts:
            logger.info("Extracted %d pages from %s via pypdf.", len(text_parts), pdf_path.name)
            return "\n\n".join(text_parts)
    except Exception as exc:
        logger.warning("pypdf extraction failed: %s", exc)

    return ""


def parse_style_guide(
    pdf_path: Path = STYLE_GUIDE_PDF,
    output_path: Path = STYLE_CONFIG_PATH,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Parse style_guide.pdf into style_config.json using Gemini API."""
    ensure_workspace()
    config = load_config()
    baseline = default_style_config(config)

    if output_path.exists() and not force_refresh:
        if not pdf_path.exists():
            logger.info("Reusing existing %s (no %s found).", output_path.name, pdf_path.name)
            return _safe_load_style(output_path, baseline)
        if output_path.stat().st_mtime >= pdf_path.stat().st_mtime:
            logger.info("Reusing up-to-date %s.", output_path.name)
            return _safe_load_style(output_path, baseline)

    if not pdf_path.exists():
        logger.warning(
            "%s not found — writing default Pure Anime News Documentary style to %s.",
            pdf_path.name,
            output_path.name,
        )
        save_json(output_path, baseline)
        return baseline

    pdf_text = extract_pdf_text(pdf_path)
    if not pdf_text.strip():
        logger.warning("No readable text found in %s — using default style config.", pdf_path.name)
        save_json(output_path, baseline)
        return baseline

    if not get_gemini_api_key():
        logger.warning(
            "GEMINI_API_KEY not set — saving default style config with raw PDF excerpt."
        )
        baseline["raw_style_excerpt"] = pdf_text[:2500]
        save_json(output_path, baseline)
        return baseline

    model_name = config.get("gemini", {}).get("text_model", "gemini-helium")
    prompt = (
        "You are an expert art director and Hindi anime YouTube documentary producer.\n"
        "Convert the following style guide text into a clean, structured JSON config "
        "for an autonomous Hindi/Hinglish anime news & documentary channel.\n"
        "Preserve exact hex colors, pacing rules, typography directions, documentary vibe, "
        "voice tone, and language rules wherever stated. Fill unspecified fields with "
        "tasteful dark moody anime news documentary defaults.\n\n"
        f"STYLE GUIDE CONTENT:\n{pdf_text[:20000]}"
    )

    client = get_genai_client()
    max_retries = int(config.get("gemini", {}).get("max_retries", 4))
    base_delay = float(config.get("gemini", {}).get("retry_base_delay_sec", 2.5))

    def _call() -> dict[str, Any]:
        interaction = client.interactions.create(
            model=model_name,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": STYLE_SCHEMA,
            },
        )
        return extract_json_object(interaction.output_text or "")

    try:
        parsed = retry_call(_call, max_retries=max_retries, base_delay=base_delay, logger=logger, label="style_parser")
        parsed["source"] = pdf_path.name
        parsed["updated_at"] = utc_now_iso()
        save_json(output_path, parsed)
        logger.info("Saved structured style config to %s", output_path)
        return parsed
    except Exception as exc:
        logger.error("Gemini style parsing failed (%s) — falling back to default preset.", exc)
        baseline["parse_error"] = str(exc)
        save_json(output_path, baseline)
        return baseline


def _safe_load_style(path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    import json

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("color_palette"):
            return data
    except Exception:
        pass
    return fallback


if __name__ == "__main__":
    result = parse_style_guide(force_refresh=True)
    logger.info("Active style brand=%s | vibe=%s", result.get("brand_name"), result.get("documentary_vibe", "")[:80])
