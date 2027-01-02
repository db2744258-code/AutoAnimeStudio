"""SEO Metadata Generator (`seo_generator.py`).

Generates complete, YouTube-search-optimized Hindi/Hinglish + English metadata
for both Vertical Shorts (9:16) and Horizontal Long-Form (16:9):
  - Title (60-70 chars ideal, max 100): hook-driven, keyword front-loaded
  - Description (150-300+ words): 2-line SEO hook, bullet summary of every news
    segment, auto-generated timestamps/chapters (mandatory for Long-Form, included
    for Shorts), CTA + pinned comment question, Source/Fair Use disclaimer, and
    3-5 focused hashtags
  - Tags (400-500 chars max, within YouTube's 500-char limit): exact anime names,
    Hindi/Hinglish search queries, niche terms, and channel name ("Sugoivox Hindi")
"""

from __future__ import annotations

import re
from typing import Any, Optional


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _clean_hashtag(raw: str) -> str:
    alnum = re.sub(r"[^A-Za-z0-9]", "", raw or "")
    return f"#{alnum}" if alnum else ""


def _extract_topic_names(plan: dict[str, Any], news: dict[str, Any]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = re.sub(r"\s+", " ", (val or "").strip(" -:|,.'\""))
        if len(v) < 3 or len(v) > 48:
            return
        key = v.lower()
        if key not in seen:
            seen.add(key)
            names.append(v)

    if news.get("anime_name"):
        _add(str(news["anime_name"]))
    for sc in plan.get("scenes") or []:
        q = str(sc.get("visual_search_query", "")).strip()
        if q:
            _add(q.split(",")[0])
        topic = str(sc.get("topic_label", "")).strip()
        if topic:
            _add(topic)
    return names[:8]


def build_seo_title(
    raw_title: str,
    fmt_name: str,
    primary_topic: str,
    seo_cfg: dict[str, Any],
) -> str:
    """Create a hook-driven 60-70 char (max 100) front-loaded SEO title."""
    hard_max = int(seo_cfg.get("title_hard_max", 100))
    title = re.sub(r"\s+", " ", (raw_title or "").strip())
    if not title:
        title = f"{primary_topic} — Biggest Anime News Update 2027!"

    # Front-load main anime keyword only if most of its words aren't already in the title start
    pt = (primary_topic or "").strip()
    if pt and len(pt) <= 32:
        pt_words = [w for w in re.findall(r"[a-z0-9]+", pt.lower()) if len(w) >= 3]
        head_words = set(re.findall(r"[a-z0-9]+", title[:55].lower()))
        overlap = (sum(1 for w in pt_words if w in head_words) / float(len(pt_words))) if pt_words else 1.0
        if pt.lower() not in title[:42].lower() and overlap < 0.65:
            candidate = f"{pt}: {title}"
            if len(candidate) <= hard_max:
                title = candidate

    if fmt_name == "shorts" and "#shorts" not in title.lower():
        suffix = " #Shorts"
        if len(title) + len(suffix) <= hard_max:
            title = title.rstrip() + suffix
        else:
            title = title[: hard_max - len(suffix)].rstrip(" -:|") + suffix

    return title[:hard_max].strip()


def build_chapters_block(
    scenes: list[dict[str, Any]],
    timed_scenes: Optional[list[dict[str, Any]]] = None,
) -> list[str]:
    """Generate YouTube chapter timestamps from scene_timings.json (or duration hints)."""
    timing_map: dict[int, float] = {}
    if timed_scenes:
        for ts in timed_scenes:
            timing_map[int(ts.get("scene_id", 0))] = float(ts.get("start", 0.0))

    lines: list[str] = []
    cursor = 0.0
    last_label = ""
    last_sec = -10.0

    for idx, sc in enumerate(scenes, start=1):
        sid = int(sc.get("scene_id", idx))
        sec = timing_map.get(sid, cursor)
        dur = max(2.0, float(sc.get("duration_hint", 3.5)))
        cursor = sec + dur

        label = (
            str(sc.get("topic_label") or "").strip()
            or str(sc.get("chapter_badge") or "").strip().title()
            or str(sc.get("segment") or "Update").strip().title()
        )
        # Ensure first chapter always starts at 00:00 per YouTube spec
        if idx == 1:
            sec = 0.0
        # Avoid spamming duplicate back-to-back chapter labels (<6s apart unless first/last)
        if idx > 1 and (label.lower() == last_label.lower() or sec - last_sec < 6.0):
            continue
        lines.append(f"{_format_timestamp(sec)} {label[:46]}")
        last_label = label
        last_sec = sec

    if lines and not lines[0].startswith("00:00"):
        lines[0] = "00:00 Intro & Breaking Update"
    return lines


def build_seo_tags(
    raw_tags: list[str],
    topic_names: list[str],
    news: dict[str, Any],
    fmt_name: str,
    seo_cfg: dict[str, Any],
) -> list[str]:
    """Pack YouTube tags efficiently up to ~490 chars with zero spam or duplicates."""
    max_chars = int(seo_cfg.get("tags_max_chars", 490))
    channel_name = str(seo_cfg.get("channel_name", "Sugoivox Hindi"))
    base_tags = list(seo_cfg.get("base_tags") or [])

    candidates: list[str] = []
    candidates.extend(topic_names)
    candidates.extend(str(t).strip() for t in (raw_tags or []))
    if news.get("anime_name"):
        an = str(news["anime_name"]).strip()
        candidates.extend([f"{an} hindi", f"{an} update 2027", f"{an} news"])
    if fmt_name == "shorts":
        candidates.extend(["anime shorts hindi", "youtube shorts anime"])
    else:
        candidates.extend(["anime explained hindi", "anime news documentary"])
    candidates.extend(base_tags)
    candidates.append(channel_name)

    final_tags: list[str] = []
    seen: set[str] = set()
    used = 0
    for tag in candidates:
        # Strip characters YouTube Data API rejects in snippet.tags (<, >, &, quotes, emojis, etc.)
        clean = re.sub(r"[^A-Za-z0-9\s\-]", "", tag or "")
        clean = re.sub(r"\s+", " ", clean).strip(" -")
        if not clean or len(clean) < 2 or len(clean) > 35:
            continue
        low = clean.lower()
        if low in seen:
            continue
        # YouTube counts +2 quote chars for multi-word tags + 1 comma separator
        yt_cost = len(clean) + (2 if " " in clean else 0) + (1 if final_tags else 0)
        if used + yt_cost > min(420, max_chars) or len(final_tags) >= 18:
            continue
        seen.add(low)
        final_tags.append(clean)
        used += yt_cost
    return final_tags


def build_seo_hashtags(
    topic_names: list[str],
    fmt_name: str,
    seo_cfg: dict[str, Any],
) -> list[str]:
    """Return 3-5 focused, non-spammy hashtags."""
    h_max = int(seo_cfg.get("hashtags_max", 5))
    tags: list[str] = []
    seen: set[str] = set()

    def _push(h: str) -> None:
        hh = _clean_hashtag(h)
        if not hh or len(hh) < 3 or hh.lower() in seen:
            return
        seen.add(hh.lower())
        tags.append(hh)

    _push("AnimeNewsHindi")
    for tn in topic_names[:2]:
        # Skip overly long phrases that truncate awkwardly; prefer clean anime titles
        words = [w for w in tn.split() if len(w) > 1]
        if len(words) <= 3:
            _push("".join(words))
        else:
            _push("".join(words[:3]))
    _push(seo_cfg.get("channel_name", "SugoivoxHindi"))
    if fmt_name == "shorts":
        _push("Shorts")
    else:
        _push("AnimeUpdates2027")
    for df in seo_cfg.get("default_hashtags") or []:
        if len(tags) >= h_max:
            break
        _push(df)
    return tags[:h_max]


def generate_seo_metadata(
    plan: dict[str, Any],
    news: dict[str, Any],
    config: dict[str, Any],
    timed_scenes: Optional[list[dict[str, Any]]] = None,
    related_long_url: Optional[str] = None,
) -> dict[str, Any]:
    """Build complete SEO metadata (title, 150-300+ word description, chapters, tags, hashtags)."""
    seo_cfg = config.get("seo", {})
    fmt_name = str(plan.get("video_format") or config.get("video", {}).get("default_format", "shorts"))
    channel_name = str(seo_cfg.get("channel_name") or config.get("channel", {}).get("name", "Sugoivox Hindi"))
    scenes = plan.get("scenes") or []
    topic_names = _extract_topic_names(plan, news)
    primary_topic = topic_names[0] if topic_names else str(news.get("anime_name") or "Anime News 2027")

    title = build_seo_title(str(plan.get("title", "")), fmt_name, primary_topic, seo_cfg)
    tags = build_seo_tags(list(plan.get("tags") or []), topic_names, news, fmt_name, seo_cfg)
    hashtags = build_seo_hashtags(topic_names, fmt_name, seo_cfg)

    # First 2 lines: strong keyword-rich SEO hook for YouTube search snippets
    base_summary = re.sub(r"\s+", " ", str(plan.get("topic_summary") or news.get("summary") or "").strip())
    hook_line_1 = (
        f"{primary_topic} — latest anime news Hindi update on {channel_name}! "
        f"Is video mein jaaniye sabse bade 2027 anime announcements, official visuals, aur fan reactions."
    )
    hook_line_2 = (
        base_summary[:220]
        if base_summary
        else f"Complete Hindi/Hinglish breakdown of {primary_topic} and trending anime updates 2027."
    )

    # Bullet summary of every news segment covered
    bullets: list[str] = []
    seen_bullets: set[str] = set()
    for sc in scenes:
        seg = str(sc.get("segment", "")).upper()
        if seg in ("HOOK", "OUTRO", "CTA", "SUBSCRIBE", "ENDING"):
            continue
        topic_lbl = str(sc.get("topic_label") or sc.get("chapter_badge") or "").strip()
        sub = str(sc.get("subtitle_text") or sc.get("narration_hindi") or "").strip()
        line = f"• {topic_lbl}: {sub}" if topic_lbl and topic_lbl.lower() not in sub.lower() else f"• {sub}"
        line = re.sub(r"\s+", " ", line)[:150]
        key = line.lower()
        if sub and key not in seen_bullets:
            seen_bullets.add(key)
            bullets.append(line)
    if not bullets and base_summary:
        bullets.append(f"• {base_summary[:180]}")

    chapters = build_chapters_block(scenes, timed_scenes=timed_scenes)

    sections: list[str] = [hook_line_1, hook_line_2]
    if related_long_url and fmt_name == "shorts":
        sections.append(f"Full Detailed Video: {related_long_url}")

    if bullets:
        sections.append("Is Video Mein Kya Cover Hua Hai:\n" + "\n".join(bullets[:10]))

    if chapters and (fmt_name == "documentary" or seo_cfg.get("include_chapters_shorts", True)):
        sections.append("Chapters / Timestamps:\n" + "\n".join(chapters))

    # Pinned-comment style engagement question + Subscribe CTA
    pinned_q = (
        f"Aapko {primary_topic} ki sabse exciting update kaun si lagi? "
        f"Comment karke apna favourite anime zaroor batayein — agla video aapke request par banega!"
    )
    cta = (
        f"Like, Share & Subscribe to {channel_name} for daily Hindi anime news, "
        f"release date updates, official trailer breakdowns & documentaries!"
    )
    sections.append(f"{cta}\n{pinned_q}")

    src_name = news.get("source", "Official Announcement")
    src_url = news.get("url", "")
    source_line = f"Source: {src_name} ({src_url})" if src_url else f"Source: {src_name}"
    disclaimer = (
        "Fair Use Disclaimer: Short transformed promotional excerpts and official illustrations "
        "are used strictly for news reporting, commentary, criticism, and fan discussion "
        "under Section 107 of the Copyright Act. All rights belong to their respective owners."
    )
    sections.append(f"{source_line}\n{disclaimer}")
    sections.append(" ".join(hashtags))

    description = "\n\n".join(sections).strip()
    # Ensure 150+ word floor for strong YouTube search indexing
    if len(description.split()) < int(seo_cfg.get("description_min_words", 150)):
        extra_context = (
            f"About {channel_name}: Hum Indian anime fans ke liye roz latest anime news Hindi mein, "
            f"upcoming anime 2027 release dates, studio updates, trailer reactions, aur deep-dive "
            f"anime documentaries laate hain. Chahe aap Shounen, Isekai, Slice-of-Life ya Rom-Com "
            f"pasand karte ho, bell icon press karein taaki koi bhi breaking anime update miss na ho."
        )
        sections.insert(-2, extra_context)
        description = "\n\n".join(sections).strip()

    description = description[:4900]
    return {
        "title": title,
        "description": description,
        "tags": tags,
        "tags_char_count": sum(len(t) for t in tags) + max(0, len(tags) - 1),
        "hashtags": hashtags,
        "chapters": chapters,
        "description_word_count": len(description.split()),
    }
