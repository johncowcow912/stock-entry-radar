from __future__ import annotations

from datetime import datetime, timezone, timedelta
import html
import re
import time
from urllib.parse import quote

import requests
import streamlit as st

from config import TICKER_ALIASES


POSITIVE_WORDS = {
    "成長": 1,
    "創高": 2,
    "上修": 2,
    "調升": 2,
    "獲利": 1,
    "轉盈": 2,
    "擴產": 1,
    "訂單": 1,
    "合作": 1,
    "核准": 1,
    "需求": 1,
    "回購": 2,
    "增持": 1,
    "買超": 1,
    "突破": 1,
    "優於預期": 2,
    "強勁": 1,
}

NEGATIVE_WORDS = {
    "下修": -2,
    "調降": -2,
    "衰退": -2,
    "虧損": -1,
    "轉虧": -2,
    "砍單": -2,
    "裁員": -1,
    "訴訟": -1,
    "制裁": -2,
    "禁令": -2,
    "召回": -1,
    "違約": -2,
    "賣超": -1,
    "下滑": -1,
    "跌停": -2,
    "風險": -1,
    "不如預期": -2,
    "警告": -1,
}

OPINION_SIGNATURES = (
    "投顧",
    "優分析",
    "點股成金",
    "摩爾",
    "專家",
)


def _clean(value: str | None) -> str:
    text = html.unescape(value or "")
    text = re.sub(r"</?mark>", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()


def ticker_query(ticker: str, display_name: str | None = None) -> str:
    if display_name and display_name != ticker:
        base = ticker.replace(".TW", "").replace(".TWO", "")
        return f"{display_name} {base}"
    if ticker in TICKER_ALIASES:
        return TICKER_ALIASES[ticker]
    return ticker.replace(".TW", "").replace(".TWO", "")


def classify_title_sentiment(title: str) -> tuple[str, int, list[str]]:
    raw_score = 0
    hits: list[str] = []

    for word, weight in POSITIVE_WORDS.items():
        if word in title:
            raw_score += weight
            hits.append(word)

    for word, weight in NEGATIVE_WORDS.items():
        if word in title:
            raw_score += weight
            hits.append(word)

    if raw_score >= 2:
        return "偏利多", min(raw_score, 4), hits
    if raw_score <= -2:
        return "偏利空", max(raw_score, -4), hits
    return "中性／待確認", raw_score, hits


def evidence_class(signature: str, category_slug: str, title: str) -> str:
    if title.startswith(("〈台股公告〉", "公告：", "盤中速報")):
        return "公告"
    if any(word in signature for word in OPINION_SIGNATURES):
        return "評論"
    if category_slug in {"mag", "celebrity_area"}:
        return "評論"
    return "新聞"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_cnyes_news(
    ticker: str,
    days: int = 7,
    limit: int = 8,
    display_name: str | None = None,
) -> list[dict]:
    """
    僅讀取鉅亨網搜尋 API 提供的標題、時間、來源、分類與文章 ID。
    不抓取或重製完整文章內容。
    """
    query = ticker_query(ticker, display_name)
    url = "https://api.cnyes.com/media/api/v1/search/news"
    params = {"q": query, "page": 1}
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; PersonalStockRadar/4.1)",
        "Accept": "application/json",
    }

    response = requests.get(url, params=params, headers=headers, timeout=12)
    response.raise_for_status()
    payload = response.json()
    rows = payload.get("items", {}).get("data", [])

    cutoff = int(time.time()) - days * 86400
    output: list[dict] = []

    for item in rows:
        published = item.get("publishAt")
        if not isinstance(published, (int, float)) or published < cutoff:
            continue

        title = _clean(item.get("title"))
        signature = _clean(item.get("signature")) or "鉅亨網"
        categories = item.get("category") or []
        category_name = categories[0].get("name", "未分類") if categories else "未分類"
        category_slug = categories[0].get("slug", "") if categories else ""
        news_id = item.get("newsId")

        if not news_id or not title:
            continue

        sentiment, sentiment_value, hits = classify_title_sentiment(title)
        published_dt = datetime.fromtimestamp(
            published, tz=timezone.utc
        ).astimezone(timezone(timedelta(hours=8)))

        output.append(
            {
                "title": title,
                "url": f"https://news.cnyes.com/news/id/{news_id}",
                "published": published_dt.strftime("%Y-%m-%d %H:%M"),
                "signature": signature,
                "category": category_name,
                "evidence_class": evidence_class(signature, category_slug, title),
                "sentiment": sentiment,
                "sentiment_value": sentiment_value,
                "matched_words": hits,
            }
        )

    output.sort(key=lambda row: row["published"], reverse=True)
    return output[:limit]


def news_overview(news: list[dict]) -> dict:
    if not news:
        return {
            "score": None,
            "label": "沒有近期資料",
            "positive": 0,
            "negative": 0,
            "neutral": 0,
        }

    positive = sum(1 for row in news if row["sentiment"] == "偏利多")
    negative = sum(1 for row in news if row["sentiment"] == "偏利空")
    neutral = len(news) - positive - negative
    average = sum(row["sentiment_value"] for row in news) / len(news)
    score = round(max(0, min(100, 50 + average * 12)))

    if score >= 65:
        label = "標題情緒偏正面"
    elif score <= 35:
        label = "標題情緒偏負面"
    else:
        label = "標題情緒中性"

    return {
        "score": score,
        "label": label,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
    }


def cnyes_search_url(
    ticker: str,
    display_name: str | None = None,
) -> str:
    return f"https://news.cnyes.com/search?q={quote(ticker_query(ticker, display_name))}"
