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

from seo_generator import generate_seo_metadata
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
                    "topic_label": {"type": "string"},
                    "visual_search_query": {"type": "string"},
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


def resolve_scene_badge(
    segment: str,
    raw_badge: str,
    narration: str,
    subtitle: str,
    is_last: bool,
    fmt_name: str,
    config: dict[str, Any],
) -> str:
    """Sync top-left badge accurately with script section (no DEEP DIVE on blurbs, SUBSCRIBE/OUTRO on ending)."""
    badges_cfg = config.get("badges", {})
    seg_map: dict[str, str] = {str(k).upper(): str(v).upper() for k, v in (badges_cfg.get("segment_map") or {}).items()}
    allow_deep_in_shorts = bool(badges_cfg.get("allow_deep_dive_in_shorts", False))
    outro_kw = [str(k).lower() for k in (badges_cfg.get("outro_keywords") or ["subscribe", "follow", "like", "comment"])]

    seg_u = (segment or "UPDATE").strip().upper()
    badge_u = (raw_badge or "").strip().upper()
    combined_low = f"{narration} {subtitle}".lower()

    if is_last or seg_u in ("OUTRO", "CTA", "SUBSCRIBE", "ENDING") or any(k in combined_low for k in outro_kw):
        return "SUBSCRIBE" if "subscribe" in combined_low or "सब्सक्राइब" in combined_low else "OUTRO"
    if seg_u == "HOOK":
        return seg_map.get("HOOK", "BREAKING UPDATE")
    if "FEEDBACK" in seg_u or "REACTION" in seg_u:
        return "FAN REACTION"
    if seg_u in seg_map:
        resolved = seg_map[seg_u]
    elif badge_u:
        resolved = badge_u
    else:
        resolved = "ANIME UPDATE"

    if resolved == "DEEP DIVE" and fmt_name == "shorts" and not allow_deep_in_shorts:
        resolved = "ANIME UPDATE"
    if not is_last and seg_u not in ("HOOK", "INTRO") and resolved == "BREAKING UPDATE":
        resolved = "ANIME UPDATE"
    return resolved[:24]


def _normalize_plan(
    plan: dict[str, Any],
    fmt_name: str,
    config: dict[str, Any],
    news: dict[str, Any],
) -> dict[str, Any]:
    """Validate and enforce safe defaults, accurate badges, and SEO metadata on generated script plan."""
    max_static = float(config.get("video", {}).get("max_static_visual_sec", 4.5))
    yt_cfg = config.get("youtube", {})

    scenes = [sc for sc in (plan.get("scenes") or []) if str(sc.get("narration_hindi", "")).strip()]
    cleaned_scenes: list[dict[str, Any]] = []
    for idx, sc in enumerate(scenes, start=1):
        is_last = idx == len(scenes)
        cue = str(sc.get("visual_cue", "STILL_ZOOM")).upper()
        if cue not in VALID_VISUAL_CUES:
            cue = "STILL_ZOOM"

        pos = str(sc.get("avatar_position", "bottom_right")).lower()
        if pos not in VALID_AVATAR_POSITIONS:
            pos = "bottom_right"

        # Restore original dynamic anime avatar transitions (O5gtxSQMiVU style)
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
        seg = str(sc.get("segment", "UPDATE")).strip().upper()
        if idx == 1:
            seg = "HOOK"
        elif is_last and seg not in ("OUTRO", "CTA", "SUBSCRIBE"):
            seg = "OUTRO"

        badge = resolve_scene_badge(
            segment=seg,
            raw_badge=str(sc.get("chapter_badge", "")),
            narration=narration,
            subtitle=subtitle,
            is_last=is_last,
            fmt_name=fmt_name,
            config=config,
        )

        cleaned_scenes.append(
            {
                "scene_id": idx,
                "segment": seg,
                "chapter_badge": badge,
                "topic_label": str(sc.get("topic_label", "")).strip(),
                "visual_search_query": str(sc.get("visual_search_query", "")).strip(),
                "narration_hindi": narration,
                "subtitle_text": subtitle,
                "visual_cue": cue,
                "feedback_card_headline": str(sc.get("feedback_card_headline", "")).strip(),
                "feedback_card_body": str(sc.get("feedback_card_body", "")).strip(),
                "avatar_position": pos,
                "avatar_transition": trans,
                "avatar_expression": expr,
                "scene_voice_style": str(sc.get("scene_voice_style", "")).strip(),
                "duration_hint": round(dur, 2),
            }
        )

    # Optional link to matching full-length documentary video goes in description only (keep voiceover clean & professional)
    related_long_url = str(news.get("related_long_url") or plan.get("related_long_url") or "").strip()
    if fmt_name == "shorts" and cleaned_scenes:
        last = cleaned_scenes[-1]
        for bad_phrase in (
            "नीचे दिए गए link पर click करो",
            "neeche diye gaye link par click karo",
            "neeche link click karo",
            "link click karo",
        ):
            if bad_phrase.lower() in last["narration_hindi"].lower() or bad_phrase.lower() in last["subtitle_text"].lower():
                last["narration_hindi"] = "ऐसे ही सटीक एनीमे न्यूज़ और डिटेल्ड वीडियोज़ के लिए सुगोइवॉक्स हिंदी को सब्सक्राइब करें।"
                last["subtitle_text"] = "Subscribe Sugoivox Hindi for daily anime news!"
                break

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
            "categoryId": str(yt_cfg.get("category_id", "24")),
            "privacyStatus": str(yt_cfg.get("privacy_status", "private")),
            "publishAt": str(yt_cfg.get("publish_at", "")).strip() or None,
            "thumbnail_concept": thumb_concept,
            "scenes": cleaned_scenes,
        }
    )

    seo = generate_seo_metadata(
        plan=plan,
        news=news,
        config=config,
        related_long_url=related_long_url or None,
    )
    plan["title"] = seo["title"]
    plan["description"] = seo["description"]
    plan["tags"] = seo["tags"]
    plan["hashtags"] = seo["hashtags"]
    plan["chapters"] = seo["chapters"]
    return plan


def generate_script_plan(
    video_format: Optional[str] = None,
    news_path: Path = CURRENT_NEWS_PATH,
    analytics_path: Path = PERFORMANCE_REPORT_PATH,
    style_path: Path = STYLE_CONFIG_PATH,
    history_path: Path = HISTORY_PATH,
    output_path: Path = CURRENT_PLAN_PATH,
    related_long_url: Optional[str] = None,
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
    if related_long_url:
        news = dict(news)
        news["related_long_url"] = related_long_url
    analytics = load_json(analytics_path, default={})
    style = load_json(style_path, default={})
    history = load_json(history_path, default={"covered_items": []})

    recent_titles = [it.get("title", "") for it in (history.get("covered_items") or [])[-10:]]
    fan_fb = news.get("fan_feedback") or {}

    gemini_cfg = config.get("gemini", {})
    model_name = gemini_cfg.get("text_model", "gemini-helium")
    max_retries = int(gemini_cfg.get("max_retries", 4))
    base_delay = float(gemini_cfg.get("retry_base_delay_sec", 2.5))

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
Recent Viewer Comments on Our Channel: {analytics.get("top_comments", [])}
High-Demand Viewer Requested Topics: {analytics.get("top_requested_topics", [])}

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
     - FAN REACTION: include at least 1-2 scenes with `visual_cue="FEEDBACK_CARD"` highlighting real fan hype/ratings/theories — and if Recent Viewer Comments exist, directly mention a viewer's comment/topic using `feedback_card_headline` and `feedback_card_body`.
     - OUTRO / CTA: {"clean, professional closing inviting viewers to subscribe to Sugoivox Hindi for daily authentic anime updates and full-length videos (NEVER say 'neeche link par click karo' or pushy clickbait)." if fmt_name == "shorts" else "clean, professional closing with a thoughtful question for comments + inviting viewers to subscribe to Sugoivox Hindi for in-depth anime updates and breakdowns (NEVER say 'neeche link par click karo')."}
2. `narration_hindi`: Natural spoken Hindi in Devanagari mixed with crisp English anime names/terms (e.g., "Season 3", "Trailer", "Release Date", "Studio MAPPA") optimized for Google AI Studio (Gemini 3.8 TTS) expressive narration!
3. `subtitle_text`: Punchy short Hinglish (Roman script, easy to read cleanly across ALL fonts without missing Devanagari glyphs, max 50-65 chars per scene for Shorts).
4. SINGLE CONSISTENT HOST AVATAR: Keep the exact same channel host avatar throughout. Vary `avatar_position` naturally across scenes (`center`, `bottom_left`, `bottom_right`, `left_half`, `right_half`, and use `hidden` on intense `CLIP_CUT` scenes so that anime's official visual shines!).
5. Vary `avatar_transition` dynamically across scenes (`slide`, `fade`, `pop_zoom`, `glitch`, `speedline_dash`, `none`) matching the original O5gtxSQMiVU host effect — hide the avatar on intense full-artwork scenes and bring it back cleanly when narrating (never flip horizontally).
6. Set `avatar_expression` (`shocked`, `excited`, `talking`, `idle`) appropriately.
7. Set `visual_search_query` and `topic_label` for EVERY scene with the EXACT anime/character/topic name spoken in that scene (e.g., "Joya no Kane Japan temple bell", "Blue Archive New Year PV", "Hirayasumi Gen Hoshino", "Lucky Star 20th Anniversary", "DanMachi Year of the Sheep") so no image is repeated across unrelated news segments!
8. `chapter_badge` must accurately match the segment: HOOK -> "BREAKING UPDATE", short news blurbs -> "ANIME UPDATE" (NEVER "DEEP DIVE" in Shorts), fan reaction -> "FAN REACTION", outro/CTA -> "SUBSCRIBE" or "OUTRO".
9. `thumbnail_concept`: EXACTLY 2-4 ultra-punchy uppercase English/Hinglish words (e.g., "IT'S FINALLY BACK!", "SEASON 3 CONFIRMED", "HUGE ANIME SHOCK").
10. `title`: 60-70 char hook-driven SEO title front-loaded with main anime keyword (+ #Shorts for Shorts format).
11. `voice_direction`: Rich Google AI Studio TTS acting cue for an authentic young Indian male Hindi anime creator (natural conversational Hinglish, human warmth and excitement, subtle pauses and breaths, zero robotic AI tone, zero foreign accent).
12. Never fabricate release dates or facts not present in the news item; if unconfirmed, clearly say "official confirmation ka wait hai".
"""

    client = get_genai_client(timeout_ms=300_000)

    def _call() -> dict[str, Any]:
        interaction = client.interactions.create(
            model=model_name,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": PLAN_SCHEMA,
            },
        )
        return extract_json_object(interaction.output_text or "")

    logger.info("Generating %s Hindi documentary script via %s...", fmt_name, model_name)
    raw_plan = retry_call(_call, max_retries=max_retries, base_delay=base_delay, logger=logger, label="script_generator")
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
