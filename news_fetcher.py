"""Module 2: news_fetcher.py

Fetches the latest anime news and upcoming release updates from RSS feeds
(Anime News Network, Crunchyroll News, MyAnimeList), enriches the top candidate
with public community/fan feedback context (Reddit r/anime RSS + Jikan/MAL ratings
and hype signals), filters out duplicates recorded in `history.json`, and saves
the winning breaking story to `current_news.json`.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin

import feedparser  # type: ignore
import requests
from bs4 import BeautifulSoup  # type: ignore

from utils import (
    CURRENT_NEWS_PATH,
    HISTORY_PATH,
    ensure_workspace,
    get_logger,
    load_config,
    load_json,
    save_json,
    utc_now_iso,
)

logger = get_logger("news_fetcher")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) AutoAnimeStudio/1.0 Safari/537.36"
)

HYPE_KEYWORDS = {
    "season 2": 18,
    "season 3": 20,
    "season 4": 22,
    "final season": 22,
    "new season": 18,
    "trailer": 16,
    "teaser": 14,
    "pv": 10,
    "release date": 16,
    "premiere": 14,
    "movie": 15,
    "film": 13,
    "announced": 14,
    "confirmed": 15,
    "crunchyroll": 8,
    "netflix": 8,
    "hindi": 20,
    "india": 22,
    "jujutsu kaisen": 18,
    "solo leveling": 20,
    "demon slayer": 20,
    "one piece": 18,
    "attack on titan": 16,
    "chainsaw man": 18,
    "dragon ball": 16,
    "naruto": 16,
    "bleach": 16,
    "dandadan": 16,
    "frieren": 14,
    "my hero academia": 14,
    "spy x family": 14,
    "sakamoto": 14,
    "blue lock": 14,
    "kaiju": 14,
    "mappa": 12,
    "ufotable": 12,
    "wit studio": 10,
    "key visual": 10,
}

STOPWORDS = {
    "the", "and", "for", "with", "new", "anime", "news", "from", "into",
    "that", "this", "will", "more", "about", "revealed", "reveals", "announces",
    "announced", "season", "episode", "series", "manga", "gets", "set", "first",
    "official", "video", "promo", "trailer", "teaser",
}


def _clean_text(raw: str) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    soup = BeautifulSoup(unescaped, "html.parser")
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _is_duplicate(url: str, title: str, history: dict[str, Any]) -> bool:
    covered = history.get("covered_items", [])
    norm_title = _normalize_title(title)
    clean_url = (url or "").split("#")[0].rstrip("/").lower()

    for item in covered:
        prev_url = str(item.get("url", "")).split("#")[0].rstrip("/").lower()
        prev_title = _normalize_title(str(item.get("title", "")))
        if clean_url and prev_url and clean_url == prev_url:
            return True
        if norm_title and prev_title:
            if norm_title == prev_title:
                return True
            if SequenceMatcher(None, norm_title, prev_title).ratio() >= 0.84:
                return True
    return False


def _extract_images_from_entry(entry: Any) -> list[str]:
    urls: list[str] = []
    for key in ("media_content", "media_thumbnail"):
        media_list = entry.get(key) or []
        for m in media_list:
            if isinstance(m, dict) and m.get("url"):
                urls.append(str(m["url"]))

    for link in entry.get("links") or []:
        if isinstance(link, dict) and str(link.get("type", "")).startswith("image/"):
            if link.get("href"):
                urls.append(str(link["href"]))

    raw_html = (entry.get("summary") or "") + " " + " ".join(
        c.get("value", "") for c in (entry.get("content") or []) if isinstance(c, dict)
    )
    if raw_html:
        soup = BeautifulSoup(raw_html, "html.parser")
        for img in soup.find_all("img"):
            src = img.get("src")
            if src and src.startswith("http"):
                urls.append(src)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            unique.append(u)
    return unique


def _parse_entry_timestamp(entry: Any) -> float:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        try:
            dt = datetime(*parsed[:6], tzinfo=timezone.utc)
            return dt.timestamp()
        except Exception:
            pass
    return 0.0


def _score_article(item: dict[str, Any], now_ts: float) -> float:
    blob = f"{item['title']} {item['summary']}".lower()
    score = 0.0
    for kw, pts in HYPE_KEYWORDS.items():
        if kw in blob:
            score += pts

    # Freshness boost (newer than 72 hours)
    ts = item.get("published_ts", 0.0)
    if ts > 0:
        age_hours = max(0.0, (now_ts - ts) / 3600.0)
        if age_hours <= 6:
            score += 24
        elif age_hours <= 24:
            score += 18
        elif age_hours <= 48:
            score += 10
        elif age_hours <= 96:
            score += 4

    if item.get("image_urls"):
        score += 6
    return round(score, 2)


def _extract_article_details(url: str, timeout: int = 12) -> tuple[str, list[str]]:
    """Fetch article page to pull clean excerpt and og:image / promo stills."""
    if not url or not url.startswith("http"):
        return "", []
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if resp.status_code != 200:
            return "", []
        soup = BeautifulSoup(resp.text, "html.parser")
        images: list[str] = []
        for meta_prop in ("og:image", "twitter:image"):
            tag = soup.find("meta", attrs={"property": meta_prop}) or soup.find(
                "meta", attrs={"name": meta_prop}
            )
            if tag and tag.get("content"):
                img_url = urljoin(url, str(tag["content"]).strip())
                if img_url.startswith("http") and img_url not in images:
                    images.append(img_url)

        for img in soup.select("article img, main img, .figure img, .news-body img")[:6]:
            src = img.get("data-src") or img.get("src")
            if not src:
                continue
            full_url = urljoin(url, str(src).strip())
            if (
                full_url.startswith("http")
                and not any(skip in full_url.lower() for skip in ("avatar", "icon", "logo", "sprite", "1x1"))
                and full_url not in images
            ):
                images.append(full_url)

        paragraphs = [
            p.get_text(" ", strip=True)
            for p in soup.select("article p, main p, .meat p, .news-body p")
        ]
        body = " ".join(p for p in paragraphs if len(p) > 45)[:1800]
        return body, images[:8]
    except Exception as exc:
        logger.debug("Could not enrich article %s: %s", url, exc)
        return "", []


def _extract_topic_tokens(title: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]{3,}", title or "")
    tokens = [w.lower() for w in words if w.lower() not in STOPWORDS]
    # Keep top distinctive tokens
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:6]


def _fetch_community_feedback(
    title: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Gather public fan hype, Reddit reactions, and MAL/Jikan rating context."""
    news_cfg = config.get("news", {})
    timeout = int(news_cfg.get("request_timeout_sec", 15))
    tokens = _extract_topic_tokens(title)
    feedback: dict[str, Any] = {
        "community_threads": [],
        "mal_context": None,
        "sentiment_summary": "High anticipation among anime fans following official announcement.",
    }

    # 1. Reddit r/anime hot RSS overlap
    for cfeed in news_cfg.get("community_feeds", []):
        feed_url = cfeed.get("url", "")
        if not feed_url:
            continue
        try:
            resp = requests.get(feed_url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            parsed = feedparser.parse(resp.content if resp.status_code == 200 else feed_url)
            for entry in parsed.entries[:30]:
                e_title = _clean_text(entry.get("title", ""))
                e_low = e_title.lower()
                overlap = sum(1 for tok in tokens if tok in e_low)
                if overlap >= 2 or (len(tokens) == 1 and overlap == 1):
                    feedback["community_threads"].append(
                        {
                            "source": cfeed.get("name", "Community"),
                            "title": e_title,
                            "url": entry.get("link", ""),
                            "excerpt": _clean_text(entry.get("summary", ""))[:260],
                        }
                    )
                if len(feedback["community_threads"]) >= 4:
                    break
        except Exception as exc:
            logger.debug("Community feed %s skipped: %s", feed_url, exc)

    # 2. Jikan (MyAnimeList public API) rating/popularity context
    jikan_base = news_cfg.get("jikan_api_base", "https://api.jikan.moe/v4").rstrip("/")
    search_query = " ".join(tokens[:3])
    if search_query:
        try:
            resp = requests.get(
                f"{jikan_base}/anime",
                params={"q": search_query, "limit": 1, "order_by": "popularity"},
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            if resp.status_code == 200:
                rows = resp.json().get("data") or []
                if rows:
                    anime = rows[0]
                    mal_id = anime.get("mal_id")
                    gallery_urls: list[str] = []
                    if mal_id and config.get("media", {}).get("fetch_mal_gallery_pictures", True):
                        try:
                            pic_resp = requests.get(
                                f"{jikan_base}/anime/{mal_id}/pictures",
                                headers={"User-Agent": USER_AGENT},
                                timeout=timeout,
                            )
                            if pic_resp.status_code == 200:
                                for pic in (pic_resp.json().get("data") or [])[:6]:
                                    jpg = pic.get("jpg") or {}
                                    purl = jpg.get("large_image_url") or jpg.get("image_url")
                                    if purl and purl not in gallery_urls:
                                        gallery_urls.append(purl)
                        except Exception as pic_exc:
                            logger.debug("Jikan pictures lookup skipped for mal_id=%s: %s", mal_id, pic_exc)

                    feedback["mal_context"] = {
                        "mal_id": mal_id,
                        "title": anime.get("title"),
                        "title_english": anime.get("title_english"),
                        "score": anime.get("score"),
                        "scored_by": anime.get("scored_by"),
                        "rank": anime.get("rank"),
                        "popularity": anime.get("popularity"),
                        "members": anime.get("members"),
                        "status": anime.get("status"),
                        "episodes": anime.get("episodes"),
                        "studios": [s.get("name") for s in (anime.get("studios") or [])],
                        "image_url": (
                            anime.get("images", {}).get("jpg", {}).get("large_image_url")
                            or anime.get("images", {}).get("jpg", {}).get("image_url")
                        ),
                        "gallery_urls": gallery_urls,
                    }
        except Exception as exc:
            logger.debug("Jikan lookup skipped for '%s': %s", search_query, exc)

    # Build quick sentiment summary for script_generator
    notes: list[str] = []
    if feedback["mal_context"]:
        mc = feedback["mal_context"]
        if mc.get("score"):
            notes.append(f"MAL Score {mc['score']}/10 (Rank #{mc.get('rank')}, {mc.get('members')} members)")
    if feedback["community_threads"]:
        notes.append(f"{len(feedback['community_threads'])} active community discussion threads on r/anime")
    if notes:
        feedback["sentiment_summary"] = " | ".join(notes)

    return feedback


def fetch_latest_news(
    output_path: Path = CURRENT_NEWS_PATH,
    override_url: Optional[str] = None,
) -> dict[str, Any]:
    """Fetch, deduplicate, rank, enrich, and save top breaking anime news."""
    ensure_workspace()
    config = load_config()
    history = load_json(HISTORY_PATH, default={"covered_items": [], "uploads": []})
    news_cfg = config.get("news", {})
    timeout = int(news_cfg.get("request_timeout_sec", 15))
    max_per_feed = int(news_cfg.get("max_items_per_feed", 15))
    now_ts = datetime.now(timezone.utc).timestamp()

    if override_url:
        logger.info("Using user-specified news URL: %s", override_url)
        body, images = _extract_article_details(override_url, timeout=timeout)
        title = override_url.rstrip("/").split("/")[-1].replace("-", " ").title()
        try:
            resp = requests.get(override_url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                og_t = soup.find("meta", attrs={"property": "og:title"})
                if og_t and og_t.get("content"):
                    title = _clean_text(str(og_t["content"]))
                elif soup.title and soup.title.string:
                    title = _clean_text(soup.title.string)
        except Exception:
            pass
        winner: dict[str, Any] = {
            "title": title,
            "url": override_url,
            "source": "Custom URL",
            "published_at": utc_now_iso(),
            "published_ts": now_ts,
            "summary": body[:600],
            "body_excerpt": body,
            "image_urls": images,
            "score": 100.0,
        }
        winner["fan_feedback"] = _fetch_community_feedback(winner["title"], config)
        mal_ctx = winner["fan_feedback"].get("mal_context") or {}
        mal_img = mal_ctx.get("image_url")
        if mal_img and mal_img not in winner["image_urls"]:
            winner["image_urls"].append(mal_img)
        for g_url in (mal_ctx.get("gallery_urls") or []):
            if g_url and g_url not in winner["image_urls"]:
                winner["image_urls"].append(g_url)
        max_imgs = int(config.get("media", {}).get("max_topic_images", 10))
        winner["image_urls"] = winner["image_urls"][:max_imgs]
        winner["anime_name"] = mal_ctx.get("title_english") or mal_ctx.get("title") or winner["title"]
        winner["anime_match_tokens"] = _extract_topic_tokens(
            " ".join(filter(None, [mal_ctx.get("title"), mal_ctx.get("title_english"), winner["title"]]))
        )
        winner["fetched_at"] = utc_now_iso()
        save_json(output_path, winner)
        return winner

    candidates: list[dict[str, Any]] = []
    for feed_info in news_cfg.get("rss_feeds", []):
        feed_name = feed_info.get("name", "Anime RSS")
        feed_url = feed_info.get("url", "")
        if not feed_url:
            continue
        try:
            logger.info("Fetching RSS feed: %s", feed_name)
            resp = requests.get(feed_url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            parsed = feedparser.parse(resp.content if resp.status_code == 200 else feed_url)
            count = 0
            for entry in parsed.entries[:max_per_feed]:
                title = _clean_text(entry.get("title", ""))
                url = str(entry.get("link", "")).strip()
                if not title or not url:
                    continue
                if _is_duplicate(url, title, history):
                    continue
                summary = _clean_text(entry.get("summary", ""))[:700]
                item = {
                    "title": title,
                    "url": url,
                    "source": feed_name,
                    "published_at": entry.get("published") or entry.get("updated") or utc_now_iso(),
                    "published_ts": _parse_entry_timestamp(entry),
                    "summary": summary,
                    "image_urls": _extract_images_from_entry(entry),
                }
                item["score"] = _score_article(item, now_ts)
                candidates.append(item)
                count += 1
            logger.info("  -> %d fresh candidate items from %s", count, feed_name)
        except Exception as exc:
            logger.warning("Failed to fetch feed %s (%s): %s", feed_name, feed_url, exc)

    if not candidates:
        raise RuntimeError(
            "No fresh unseen anime news items found from configured RSS feeds. "
            "Check internet connectivity or try --news-url <url>."
        )

    candidates.sort(key=lambda x: (x["score"], x["published_ts"]), reverse=True)
    winner = candidates[0]

    # Enrich winning article with body excerpt & high-res promo images
    body, page_images = _extract_article_details(winner["url"], timeout=timeout)
    winner["body_excerpt"] = body or winner["summary"]
    merged_imgs = list(dict.fromkeys(page_images + winner.get("image_urls", [])))
    winner["image_urls"] = merged_imgs[:10]

    # Enrich with public fan feedback & MAL stats
    winner["fan_feedback"] = _fetch_community_feedback(winner["title"], config)
    mal_ctx = winner["fan_feedback"].get("mal_context") or {}
    mal_img = mal_ctx.get("image_url")
    if mal_img and mal_img not in winner["image_urls"]:
        winner["image_urls"].append(mal_img)
    for g_url in (mal_ctx.get("gallery_urls") or []):
        if g_url and g_url not in winner["image_urls"]:
            winner["image_urls"].append(g_url)
    max_imgs = int(config.get("media", {}).get("max_topic_images", 10))
    winner["image_urls"] = winner["image_urls"][:max_imgs]

    # Exact anime identifiers for strict topic-only raw_clips/ & image matching
    primary_name = mal_ctx.get("title_english") or mal_ctx.get("title") or winner["title"]
    match_tokens = _extract_topic_tokens(
        " ".join(filter(None, [mal_ctx.get("title"), mal_ctx.get("title_english"), winner["title"]]))
    )
    winner["anime_name"] = primary_name
    winner["anime_match_tokens"] = match_tokens

    winner["runner_up_titles"] = [c["title"] for c in candidates[1:5]]
    winner["fetched_at"] = utc_now_iso()

    save_json(output_path, winner)
    logger.info(
        "Selected top news [score=%.1f | anime='%s'] from %s: %s",
        winner["score"],
        winner["anime_name"],
        winner["source"],
        winner["title"],
    )
    return winner


if __name__ == "__main__":
    news = fetch_latest_news()
    logger.info("Saved current_news.json | Images found: %d", len(news.get("image_urls", [])))
