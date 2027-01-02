"""Module 3: analytics_fetcher.py

Authenticates via YouTube OAuth2 Desktop flow (`client_secrets.json` -> `token.json`)
with scopes for `youtube.upload`, `youtube.readonly`, and `yt-analytics.readonly`.
Fetches the channel's recent 15-20 videos (`viewCount`, `likeCount`, `commentCount`,
titles, durations) plus optional YouTube Analytics metrics, identifies top-performing
anime topics and formats, and saves insights to `performance_report.json`.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from utils import (
    BASE_DIR,
    PERFORMANCE_REPORT_PATH,
    ensure_workspace,
    get_logger,
    load_config,
    save_json,
    utc_now_iso,
)

logger = get_logger("analytics_fetcher")

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

TOPIC_STOPWORDS = {
    "the", "and", "for", "with", "hindi", "anime", "news", "update", "updates",
    "new", "official", "full", "explained", "shorts", "short", "video", "you",
    "this", "that", "from", "what", "will", "how", "why", "mein", "hai", "kya",
    "aur", "par", "nahi", "ab", "ki", "ka", "ke", "ko", "se", "to",
}


def get_youtube_credentials(config: Optional[dict[str, Any]] = None):
    """Load, refresh, or create OAuth2 credentials from client_secrets.json -> token.json."""
    from google.auth.transport.requests import Request  # type: ignore
    from google.oauth2.credentials import Credentials  # type: ignore
    from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore

    cfg = config or load_config()
    yt_cfg = cfg.get("youtube", {})
    client_secrets = BASE_DIR / yt_cfg.get("client_secrets_file", "client_secrets.json")
    token_path = BASE_DIR / yt_cfg.get("token_file", "token.json")

    creds = None
    if token_path.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
        except Exception as exc:
            logger.warning("Could not load existing token.json (%s); re-authenticating.", exc)
            creds = None

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except Exception as exc:
            logger.warning("Token refresh failed (%s); launching OAuth flow.", exc)
            creds = None

    if not creds or not creds.valid:
        if not client_secrets.exists():
            raise FileNotFoundError(
                f"Missing {client_secrets.name}. Download your YouTube OAuth2 Desktop App "
                f"credentials from Google Cloud Console and save them to: {client_secrets}"
            )
        flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets), SCOPES)
        creds = flow.run_local_server(port=0, prompt="consent")
        token_path.write_text(creds.to_json(), encoding="utf-8")
        logger.info("Saved OAuth2 credentials to %s", token_path)

    return creds


def _parse_iso_duration_sec(iso_dur: str) -> int:
    match = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso_dur or "")
    if not match:
        return 0
    h = int(match.group(1) or 0)
    m = int(match.group(2) or 0)
    s = int(match.group(3) or 0)
    return h * 3600 + m * 60 + s


def _baseline_report(reason: str) -> dict[str, Any]:
    return {
        "generated_at": utc_now_iso(),
        "status": "baseline_fallback",
        "note": reason,
        "channel_title": None,
        "videos_analyzed": 0,
        "top_videos": [],
        "top_keywords": ["trailer", "season", "release date", "reaction", "hindi"],
        "format_performance": {
            "shorts": {"count": 0, "avg_views": 0},
            "documentary": {"count": 0, "avg_views": 0},
        },
        "recommendations": [
            "Open with a bold 0-4s curiosity hook targeting Indian anime fans.",
            "Include clear release-date / next-season stakes and fan reaction pulse.",
            "Keep visual cuts brisk (2-4s) with glowing documentary badges.",
        ],
    }


def fetch_analytics(output_path: Path = PERFORMANCE_REPORT_PATH) -> dict[str, Any]:
    """Fetch recent YouTube video metrics and write performance_report.json."""
    ensure_workspace()
    config = load_config()
    yt_cfg = config.get("youtube", {})
    limit = int(yt_cfg.get("recent_videos_limit", 20))
    client_secrets = BASE_DIR / yt_cfg.get("client_secrets_file", "client_secrets.json")

    if not client_secrets.exists() and not (BASE_DIR / yt_cfg.get("token_file", "token.json")).exists():
        logger.warning(
            "%s not found — writing baseline performance_report.json (add OAuth2 JSON to enable live analytics).",
            client_secrets.name,
        )
        report = _baseline_report(
            "client_secrets.json not provided yet; using neutral anime news best-practice baseline."
        )
        save_json(output_path, report)
        return report

    try:
        from googleapiclient.discovery import build  # type: ignore

        creds = get_youtube_credentials(config)
        youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

        ch_resp = youtube.channels().list(
            part="snippet,contentDetails,statistics",
            mine=True,
        ).execute()
        items = ch_resp.get("items") or []
        if not items:
            report = _baseline_report("Authenticated Google account has no YouTube channel yet.")
            save_json(output_path, report)
            return report

        channel = items[0]
        channel_title = channel.get("snippet", {}).get("title", "Unknown Channel")
        uploads_playlist = (
            channel.get("contentDetails", {})
            .get("relatedPlaylists", {})
            .get("uploads")
        )
        if not uploads_playlist:
            report = _baseline_report("Uploads playlist not found on channel.")
            save_json(output_path, report)
            return report

        pl_resp = youtube.playlistItems().list(
            part="contentDetails",
            playlistId=uploads_playlist,
            maxResults=min(50, max(1, limit)),
        ).execute()
        video_ids = [
            it.get("contentDetails", {}).get("videoId")
            for it in (pl_resp.get("items") or [])
            if it.get("contentDetails", {}).get("videoId")
        ]
        if not video_ids:
            report = _baseline_report("Channel has no uploaded videos yet.")
            report["channel_title"] = channel_title
            save_json(output_path, report)
            return report

        v_resp = youtube.videos().list(
            part="snippet,statistics,contentDetails",
            id=",".join(video_ids),
        ).execute()

        videos: list[dict[str, Any]] = []
        shorts_views: list[int] = []
        doc_views: list[int] = []
        weighted_keywords: Counter[str] = Counter()

        for vid in v_resp.get("items") or []:
            snippet = vid.get("snippet", {})
            stats = vid.get("statistics", {})
            dur_sec = _parse_iso_duration_sec(vid.get("contentDetails", {}).get("duration", ""))
            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            comments = int(stats.get("commentCount", 0))
            engagement_rate = round(((likes + comments) / views) * 100.0, 2) if views > 0 else 0.0
            fmt = "shorts" if dur_sec <= 65 else "documentary"
            if fmt == "shorts":
                shorts_views.append(views)
            else:
                doc_views.append(views)

            title = snippet.get("title", "")
            for tok in re.findall(r"[A-Za-z0-9]{3,}", title.lower()):
                if tok not in TOPIC_STOPWORDS:
                    weighted_keywords[tok] += max(1, views // 100)

            videos.append(
                {
                    "video_id": vid.get("id"),
                    "title": title,
                    "published_at": snippet.get("publishedAt"),
                    "format": fmt,
                    "duration_sec": dur_sec,
                    "view_count": views,
                    "like_count": likes,
                    "comment_count": comments,
                    "engagement_rate_pct": engagement_rate,
                }
            )

        videos.sort(key=lambda x: x["view_count"], reverse=True)

        # Fetch top viewer comments across the channel + detect high-demand topic requests
        top_comments: list[dict[str, Any]] = []
        requested_topics: list[dict[str, Any]] = []
        try:
            channel_id = channel.get("id", "")
            if channel_id:
                c_resp = youtube.commentThreads().list(
                    part="snippet",
                    allThreadsRelatedToChannelId=channel_id,
                    maxResults=50,
                    order="relevance",
                ).execute()
                req_markers = (
                    "kab", "when", "season", "next video", "banao", "bana do",
                    "explain", "part 2", "trailer", "release", "update", "please", "?",
                )
                req_kw_counts: Counter[str] = Counter()
                req_examples: dict[str, dict[str, Any]] = {}
                for item in c_resp.get("items") or []:
                    snip = item.get("snippet", {})
                    top_c = snip.get("topLevelComment", {}).get("snippet", {})
                    text = str(top_c.get("textDisplay", "")).strip()
                    author = str(top_c.get("authorDisplayName", "Viewer"))
                    likes = int(top_c.get("likeCount", 0))
                    replies = int(snip.get("totalReplyCount", 0))
                    if not text:
                        continue
                    entry = {
                        "author": author,
                        "text": text[:200],
                        "likes": likes,
                        "replies": replies,
                    }
                    top_comments.append(entry)
                    low_t = text.lower()
                    if any(m in low_t for m in req_markers):
                        for tok in re.findall(r"[A-Za-z0-9]{4,}", low_t):
                            if tok not in TOPIC_STOPWORDS and tok not in {"when", "please", "video", "next", "season", "release", "date", "part", "make", "about", "bhai", "banao"}:
                                req_kw_counts[tok] += 1 + min(5, likes)
                                if tok not in req_examples or likes > req_examples[tok]["likes"]:
                                    req_examples[tok] = entry
                top_comments.sort(key=lambda c: (c["likes"] * 3 + c["replies"]), reverse=True)
                top_comments = top_comments[:10]
                for kw, score in req_kw_counts.most_common(5):
                    requested_topics.append(
                        {
                            "topic_keyword": kw,
                            "demand_score": int(score),
                            "top_comment": req_examples.get(kw),
                        }
                    )
        except Exception as exc:
            logger.debug("Optional comment fetch skipped: %s", exc)

        # Optional YouTube Analytics API enrichment (past 30 days)
        analytics_summary: dict[str, Any] = {}
        try:
            yt_analytics = build("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)
            end_d = date.today().isoformat()
            start_d = (date.today() - timedelta(days=30)).isoformat()
            rep = yt_analytics.reports().query(
                ids="channel==MINE",
                startDate=start_d,
                endDate=end_d,
                metrics="views,estimatedMinutesWatched,averageViewDuration,subscribersGained",
            ).execute()
            rows = rep.get("rows") or []
            if rows:
                r = rows[0]
                analytics_summary = {
                    "period_days": 30,
                    "views": r[0],
                    "estimated_minutes_watched": r[1],
                    "average_view_duration_sec": r[2],
                    "subscribers_gained": r[3],
                }
        except Exception as exc:
            logger.debug("Optional YouTube Analytics query skipped: %s", exc)

        shorts_avg = round(sum(shorts_views) / len(shorts_views), 1) if shorts_views else 0.0
        doc_avg = round(sum(doc_views) / len(doc_views), 1) if doc_views else 0.0
        best_format = "shorts" if shorts_avg >= doc_avg else "documentary"
        top_kw = [kw for kw, _ in weighted_keywords.most_common(12)]

        recommendations = [
            f"Best-performing format recently: {best_format} (avg {max(shorts_avg, doc_avg):.0f} views).",
            f"Top audience-pulling keywords: {', '.join(top_kw[:6]) or 'breaking anime news'}.",
            "Frame titles around curiosity + specific stakes (release date, major twist, or fan debate).",
        ]

        report = {
            "generated_at": utc_now_iso(),
            "status": "ok",
            "channel_title": channel_title,
            "channel_subscribers": int(channel.get("statistics", {}).get("subscriberCount", 0)),
            "videos_analyzed": len(videos),
            "top_videos": videos[:8],
            "top_comments": top_comments,
            "top_requested_topics": requested_topics,
            "all_recent_videos": videos,
            "top_keywords": top_kw,
            "format_performance": {
                "shorts": {"count": len(shorts_views), "avg_views": shorts_avg},
                "documentary": {"count": len(doc_views), "avg_views": doc_avg},
            },
            "last_30_days_analytics": analytics_summary,
            "recommendations": recommendations,
        }
        save_json(output_path, report)
        logger.info(
            "Saved performance_report.json for '%s' (%d videos analyzed).",
            channel_title,
            len(videos),
        )
        return report
    except Exception as exc:
        logger.warning("YouTube Analytics fetch failed (%s) — saving fallback report.", exc)
        report = _baseline_report(f"Analytics fetch error: {exc}")
        save_json(output_path, report)
        return report


if __name__ == "__main__":
    rep = fetch_analytics()
    logger.info("Analytics status=%s | videos=%d", rep.get("status"), rep.get("videos_analyzed", 0))
