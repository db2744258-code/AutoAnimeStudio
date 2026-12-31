"""Module 5: script_generator.py

Uses the Gemini API (`google-genai`, Interactions API) combining:
  - `current_news.json`
  - `performance_report.json`
  - `style_config.json`
  - `history.json`

Outputs `current_plan.json` containing:
  - Engaging Hindi/Hinglish documentary script (0-4s Hook, Update Breakdown,
    Audience/Fan Feedback segment, Outro/CTA)
  - Scene-by-scene objects specifying: `narration_hindi`, `subtitle_text`,
    `chapter_badge`, `visual_cue` (`CLIP_CUT`/`STILL_ZOOM`/`FEEDBACK_CARD`),
    `avatar_position` (`center`/`bottom_left`/`bottom_right`/`left_half`/`right_half`/`hidden`),
    `avatar_transition` (`slide`/`fade`/`pop_zoom`/`glitch`/`speedline_dash`/`none`),
    `avatar_expression` (`idle`/`talking`/`shocked`/`excited`), `duration_hint`
  - Voice direction prompt for gripping Hindi news/documentary narration
  - SEO metadata: `title`, `description`, `tags`, `categoryId`, `privacyStatus`
    (default `"private"`), optional `publishAt`, `thumbnail_concept` (2-4 bold words)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from utils import (
    CURRENT_NEWS_PATH,
    CURRENT_PLAN_PATH,
    HISTORY_PATH,
    PERFORMANCE_REPORT_PATH,
    STYLE_CONFIG_PATH,
    ensure_workspace,
    extract_json_object,
    get_genai_client,
    get_logger,
    load_config,
    load_json,
    retry_call,
    save_json,
    utc_now_iso,
)

logger = get_logger("script_generator")

VALID_VISUAL_CUES = {"CLIP_CUT", "STILL_ZOOM", "FEEDBACK_CARD"}
VALID_AVATAR_POSITIONS = {"center", "bottom_left", "bottom_right", "left_half", "right_half", "hidden"}
VALID_AVATAR_TRANSITIONS = {"slide", "fade", "pop_zoom", "glitch", "speedline_dash", "none"}
VALID_AVATAR_EXPRESSIONS = {"idle", "talking", "shocked", "excited"}

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "video_format": {"type": "string", "enum": ["shorts", "documentary"]},
        "topic_summary": {"type": "string"},
        "voice_direction": {"type": "string"},
        "thumbnail_concept": {"type": "string"},
        "title": {"type": "string"},
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "scenes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "scene_id": {"type": "integer"},
                    "segment": {"type": "string"},
                    "chapter_badge": {"type": "string"},
                    "narration_hindi": {"type": "string"},
                    "subtitle_text": {"type": "string"},
                    "visual_cue": {
                        "type": "string",
                        "enum": ["CLIP_CUT", "STILL_ZOOM", "FEEDBACK_CARD"],
                    },
                    "feedback_card_headline": {"type": "string"},
                    "feedback_card_body": {"type": "string"},
                    "avatar_position": {
                        "type": "string",
                        "enum": ["center", "bottom_left", "bottom_right", "left_half", "right_half", "hidden"],
                    },
                    "avatar_transition": {
                        "type": "string",
                        "enum": ["slide", "fade", "pop_zoom", "glitch", "speedline_dash", "none"],
                    },
                    "avatar_expression": {
                        "type": "string",
                        "enum": ["idle", "talking", "shocked", "excited"],
                    },
                    "visual_search_query": {"type": "string"},
                    "scene_voice_style": {"type": "string"},
                    "duration_hint": {"type": "number"},
                },
                "required": [
                    "scene_id",
                    "segment",
                    "chapter_badge",
                    "narration_hindi",
                    "subtitle_text",
                    "visual_cue",
                    "avatar_position",
                    "avatar_transition",
                    "avatar_expression",
                    "duration_hint",
                ],
            },
        },
    },
    "required": [
        "video_format",
        "topic_summary",
        "voice_direction",
        "thumbnail_concept",
        "title",
        "description",
        "tags",
        "scenes",
    ],
}


def _normalize_plan(
    plan: dict[str, Any],
    fmt_name: str,
    config: dict[str, Any],
    news: dict[str, Any],
) -> dict[str, Any]:
    """Validate and enforce safe defaults on generated script plan."""
    yt_cfg = config.get("youtube", {})
    max_static = float(config.get("video", {}).get("max_static_visual_sec", 4.5))
    default_tags = list(yt_cfg.get("default_tags") or [])

    scenes = plan.get("scenes") or []
    cleaned_scenes: list[dict[str, Any]] = []
    for idx, sc in enumerate(scenes, start=1):
        cue = str(sc.get("visual_cue", "STILL_ZOOM")).upper()
        if cue not in VALID_VISUAL_CUES:
            cue = "STILL_ZOOM"

        pos = str(sc.get("avatar_position", "bottom_right")).lower()
        if pos not in VALID_AVATAR_POSITIONS:
            pos = "bottom_right"

        trans = str(sc.get("avatar_transition", "slide")).lower()
        if trans not in VALID_AVATAR_TRANSITIONS:
            trans = "slide"

        expr = str(sc.get("avatar_expression", "talking")).lower()
        if expr not in VALID_AVATAR_EXPRESSIONS:
            expr = "talking"

        dur = float(sc.get("duration_hint", 3.5))
        dur = max(2.2, min(max_static if fmt_name == "shorts" else 8.0, dur))

        narration = str(sc.get("narration_hindi", "")).strip()
        subtitle = str(sc.get("subtitle_text", narration)).strip()
        if not narration:
            continue

        cleaned_scenes.append(
            {
                "scene_id": idx,
                "segment": str(sc.get("segment", "UPDATE")).strip().upper(),
                "chapter_badge": str(sc.get("chapter_badge", "BREAKING UPDATE")).strip().upper()[:26],
                "narration_hindi": narration,
                "subtitle_text": subtitle,
                "visual_cue": cue,
                "feedback_card_headline": str(sc.get("feedback_card_headline", "")).strip(),
                "feedback_card_body": str(sc.get("feedback_card_body", "")).strip(),
                "avatar_position": pos,
                "avatar_transition": trans,
                "avatar_expression": expr,
                "visual_search_query": str(sc.get("visual_search_query", "")).strip(),
                "scene_voice_style": str(sc.get("scene_voice_style", "")).strip(),
                "duration_hint": round(dur, 2),
            }
        )

    # Ensure dynamic variety: never leave avatar static or missing on every scene
    if cleaned_scenes:
        cleaned_scenes[0]["segment"] = "HOOK"
        if cleaned_scenes[0]["avatar_transition"] == "none":
            cleaned_scenes[0]["avatar_transition"] = "pop_zoom"

    # Merge unique tags and keep within YouTube's 500-char safety limit
    raw_tags = list(plan.get("tags") or []) + default_tags
    unique_tags: list[str] = []
    seen_low: set[str] = set()
    total_chars = 0
    for t in raw_tags:
        t_clean = str(t).strip()
        if not t_clean or t_clean.lower() in seen_low:
            continue
        if total_chars + len(t_clean) + 1 > 460:
            break
        seen_low.add(t_clean.lower())
        unique_tags.append(t_clean)
        total_chars += len(t_clean) + 1

    # Shorten title to YouTube's 100-char limit
    title = str(plan.get("title", news.get("title", "Anime News Update"))).strip()[:100]
    description = str(plan.get("description", "")).strip()
    source_line = f"\n\nSource: {news.get('source', 'Official Announcement')} ({news.get('url', '')})"
    credit_note = (
        "\nDisclaimer: Visuals are transformed short promotional excerpts used for "
        "news reporting, commentary, and fan discussion (Fair Use)."
    )
    if news.get("url") and news["url"] not in description:
        description = (description + source_line + credit_note)[:4900]

    # Always keep thumbnail concept punchy (2-4 words)
    thumb_words = str(plan.get("thumbnail_concept", "BIG ANIME NEWS")).strip().split()
    thumb_concept = " ".join(thumb_words[:4]).upper() or "BREAKING ANIME NEWS"

    plan.update(
        {
            "generated_at": utc_now_iso(),
            "video_format": fmt_name,
            "source_news_title": news.get("title", ""),
            "source_news_url": news.get("url", ""),
            "source_name": news.get("source", ""),
            "title": title,
            "description": description,
            "tags": unique_tags,
            "categoryId": str(yt_cfg.get("category_id", "24")),
            "privacyStatus": str(yt_cfg.get("privacy_status", "private")),
            "publishAt": str(yt_cfg.get("publish_at", "")).strip() or None,
            "thumbnail_concept": thumb_concept,
            "scenes": cleaned_scenes,
        }
    )
    return plan


def generate_script_plan(
    video_format: Optional[str] = None,
    news_path: Path = CURRENT_NEWS_PATH,
    analytics_path: Path = PERFORMANCE_REPORT_PATH,
    style_path: Path = STYLE_CONFIG_PATH,
    history_path: Path = HISTORY_PATH,
    output_path: Path = CURRENT_PLAN_PATH,
) -> dict[str, Any]:
    """Generate `current_plan.json` using Gemini (`gemini-helium`) structured output."""
    ensure_workspace()
    config = load_config()
    fmt_name = video_format or config.get("video", {}).get("default_format", "shorts")
    fmt_cfg = config["video"]["formats"][fmt_name]
    target_scenes = int(fmt_cfg.get("target_scenes", 9 if fmt_name == "shorts" else 18))
    min_dur = int(fmt_cfg.get("min_duration_sec", 30))
    max_dur = int(fmt_cfg.get("max_duration_sec", 58))

    news = load_json(news_path)
    analytics = load_json(analytics_path, default={})
    style = load_json(style_path, default={})
    history = load_json(history_path, default={"covered_items": []})

    recent_titles = [it.get("title", "") for it in (history.get("covered_items") or [])[-10:]]
    fan_fb = news.get("fan_feedback") or {}

    gemini_cfg = config.get("gemini", {})
    model_name = str(gemini_cfg.get("text_model", "gemini-3.5-flash-lite"))
    fallback_model = str(gemini_cfg.get("text_fallback_model", "gemini-helium"))
    max_retries = min(2, int(gemini_cfg.get("max_retries", 2)))
    base_delay = float(gemini_cfg.get("retry_base_delay_sec", 2.0))

    format_instructions = (
        f"Format: YouTube Shorts (1080x1920 vertical), total spoken duration {min_dur}-{max_dur} seconds, "
        f"exactly {target_scenes} fast-paced punchy scenes (each narration line ~8-15 spoken words, 3-4.5s max)."
        if fmt_name == "shorts"
        else f"Format: Deep-dive Documentary Video (1920x1080 horizontal), total duration {min_dur}-{max_dur} seconds, "
        f"around {target_scenes} structured scenes explaining context, studio/production stakes, fan theories, and what's next."
    )

    prompt = f"""You are a top Indian Anime News & Documentary YouTube scriptwriter and director.
Write a complete production plan in JSON for a viral, documentary-style Hindi/Hinglish anime news video.

=== FORMAT ===
{format_instructions}

=== BREAKING NEWS ITEM ===
Title: {news.get("title")}
Source: {news.get("source")}
Published: {news.get("published_at")}
Summary: {news.get("summary")}
Details: {news.get("body_excerpt", "")[:1600]}

=== PUBLIC FAN / COMMUNITY FEEDBACK ===
Sentiment Snapshot: {fan_fb.get("sentiment_summary", "High hype among anime fans")}
MAL Stats: {fan_fb.get("mal_context")}
Community Threads: {fan_fb.get("community_threads")}

=== CHANNEL ANALYTICS INSIGHTS ===
Best Keywords: {analytics.get("top_keywords", [])}
Format Stats: {analytics.get("format_performance", {})}
Recommendations: {analytics.get("recommendations", [])}

=== STYLE GUIDE ===
Documentary Vibe: {style.get("documentary_vibe", "Dark moody anime news documentary")}
Voice Tone: {style.get("voice_tone", {})}
Language Rules: {style.get("language_rules", {})}
Badges: {style.get("typography", {}).get("badge_labels", ["BREAKING UPDATE", "FAN REACTION", "NEW RELEASE", "WHAT'S NEXT"])}

=== ALREADY COVERED (AVOID REPEATING) ===
{recent_titles}

=== STRICT SCRIPT & DIRECTING RULES ===
1. PURE ANIME NEWS DOCUMENTARY TONE:
   - Write like a sharp, authoritative, high-retention Hindi anime news documentary (investigative news-desk energy, NOT silly meme commentary).
   - Structure MUST include:
     - HOOK (0-4s): explosive newsroom curiosity question or shocking official reveal!
     - BREAKDOWN: verified facts (what officially happened, studio/director/dates, what's confirmed vs rumor, and what comes next).
     - FAN REACTION: include at least 1-2 scenes with `visual_cue="FEEDBACK_CARD"` highlighting real fan hype/ratings/theories using `feedback_card_headline` and `feedback_card_body`.
     - OUTRO / CTA: sharp question for comments + subscribe callout.
2. `narration_hindi`: Natural spoken Hindi in Devanagari mixed with crisp English anime names/terms (e.g., "Season 3", "Trailer", "Release Date", "Studio MAPPA") optimized for Google AI Studio (Gemini 3.8 TTS) expressive narration!
3. `subtitle_text`: Punchy short Hinglish (Roman script, easy to read cleanly across ALL fonts without missing Devanagari glyphs, max 50-65 chars per scene for Shorts).
4. SINGLE CONSISTENT HOST AVATAR: Keep the exact same channel host avatar throughout. Vary `avatar_position` naturally across scenes (`center`, `bottom_left`, `bottom_right`, `left_half`, `right_half`, and use `hidden` on intense `CLIP_CUT` scenes so that anime's official visual shines!).
5. Vary `avatar_transition` (`slide`, `fade`, `pop_zoom`, `glitch`, `speedline_dash`, `none`) matching the emotion — e.g. `glitch` or `speedline_dash` on big reveals, `pop_zoom` on hook, `slide` on transitions.
6. Set `avatar_expression` (`shocked`, `excited`, `talking`, `idle`) appropriately.
7. `thumbnail_concept`: EXACTLY 2-4 ultra-punchy uppercase English/Hinglish words (e.g., "IT'S FINALLY BACK!", "SEASON 3 CONFIRMED", "HUGE ANIME SHOCK").
8. `title`: High-CTR Hindi/Hinglish curiosity title (<75 chars recommended; add #Shorts if Shorts format).
9. `voice_direction`: Rich Google AI Studio TTS acting cue for an authoritative, gripping Hindi anime news documentary anchor (pace, intensity, dramatic pause cues).
10. `visual_search_query`: For EVERY scene, provide the EXACT English anime or character name spoken in that scene (e.g., "Yuji Itadori Jujutsu Kaisen", "Yuta Okkotsu", "Ryomen Sukuna", "Gojo Satoru", "Blue Box Taiki") so the media fetcher shows that exact character/anime photo in the background!
11. Never fabricate release dates or facts not present in the news item; if unconfirmed, clearly say "official confirmation ka wait hai".
"""

    client = get_genai_client()

    def _call(chosen_model: str) -> dict[str, Any]:
        interaction = client.interactions.create(
            model=chosen_model,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": PLAN_SCHEMA,
            },
        )
        return extract_json_object(interaction.output_text or "")

    logger.info("Generating %s Hindi documentary script via %s...", fmt_name, model_name)
    try:
        raw_plan = retry_call(lambda: _call(model_name), max_retries=max_retries, base_delay=base_delay, logger=logger, label="script_generator")
    except Exception as exc:
        if fallback_model and fallback_model != model_name:
            logger.warning("Primary script model %s failed (%s) — trying fallback %s.", model_name, exc, fallback_model)
            raw_plan = retry_call(lambda: _call(fallback_model), max_retries=1, base_delay=base_delay, logger=logger, label="script_generator_fallback")
        else:
            raise
    plan = _normalize_plan(raw_plan, fmt_name, config, news)
    save_json(output_path, plan)
    logger.info(
        "Saved %s | Title: %s | Scenes: %d | Privacy: %s",
        output_path.name,
        plan["title"],
        len(plan["scenes"]),
        plan["privacyStatus"],
    )
    return plan


if __name__ == "__main__":
    p = generate_script_plan()
    logger.info("Plan ready: %s (%d scenes)", p.get("title"), len(p.get("scenes", [])))
