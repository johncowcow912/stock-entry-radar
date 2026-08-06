from __future__ import annotations

from dataclasses import dataclass
import re

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from config import TAIWAN_NAME_FALLBACKS, US_NAME_ALIASES


TWSE_STOCK_LIST_URL = (
    "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
)
TPEX_STOCK_LIST_URL = (
    "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes"
)


@dataclass(frozen=True)
class StockIdentity:
    raw: str
    ticker: str
    name: str
    market: str


@st.cache_data(ttl=1800, show_spinner=False)
def download_price(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if df.empty:
        raise ValueError("查無行情，請確認股票名稱或代號。")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"行情欄位不足：{', '.join(sorted(missing))}")

    return df.dropna(subset=["Close"]).copy()


def classify_market(ticker: str) -> str:
    if ticker.endswith(".TW"):
        return "台股上市"
    if ticker.endswith(".TWO"):
        return "台股上櫃"
    return "美股／其他"


def normalize_stock_name(value: str) -> str:
    text = str(value or "").strip().upper()
    text = text.replace("臺", "台")
    text = text.replace("台灣五十", "台灣50")
    text = re.sub(
        r"(股份有限公司|有限公司|股份|公司)$",
        "",
        text,
    )
    return re.sub(
        r"[\s_\-－—（）()【】\[\]．。,.，/:：'\"]+",
        "",
        text,
    )


def _pick_value(row: dict, candidates: list[str]) -> str:
    for key in candidates:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()

    normalized_candidates = {
        re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", key.lower())
        for key in candidates
    }
    for key, value in row.items():
        normalized_key = re.sub(
            r"[^a-z0-9\u4e00-\u9fff]",
            "",
            str(key).lower(),
        )
        if normalized_key in normalized_candidates:
            if value is not None and str(value).strip():
                return str(value).strip()

    return ""


def _parse_stock_rows(
    rows,
    suffix: str,
    market_name: str,
) -> dict[str, dict]:
    result: dict[str, dict] = {}

    if not isinstance(rows, list):
        return result

    code_candidates = [
        "Code",
        "證券代號",
        "股票代號",
        "公司代號",
        "SecuritiesCompanyCode",
        "SecuritiesCode",
        "SecurityCode",
    ]
    name_candidates = [
        "Name",
        "證券名稱",
        "股票名稱",
        "公司名稱",
        "CompanyName",
        "SecuritiesCompanyName",
        "SecurityName",
    ]

    for row in rows:
        if not isinstance(row, dict):
            continue

        code = _pick_value(row, code_candidates).upper()
        name = _pick_value(row, name_candidates)

        code = re.sub(r"\s+", "", code)
        if not re.fullmatch(r"[0-9]{4,6}[A-Z]?", code):
            continue

        result[code] = {
            "ticker": f"{code}{suffix}",
            "name": name or code,
            "market": market_name,
        }

    return result


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_taiwan_stock_master() -> dict[str, dict]:
    """
    取得上市及上櫃證券代號與名稱。
    若官方端點其中一個暫時失敗，仍保留另一來源及內建備援。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; PersonalStockRadar/4.1.3)",
        "Accept": "application/json",
    }
    master: dict[str, dict] = {}

    sources = [
        (
            TWSE_STOCK_LIST_URL,
            ".TW",
            "台股上市",
        ),
        (
            TPEX_STOCK_LIST_URL,
            ".TWO",
            "台股上櫃",
        ),
    ]

    for url, suffix, market_name in sources:
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=15,
            )
            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict):
                rows = (
                    payload.get("data")
                    or payload.get("items")
                    or payload.get("result")
                    or []
                )
            else:
                rows = payload

            master.update(
                _parse_stock_rows(
                    rows,
                    suffix=suffix,
                    market_name=market_name,
                )
            )
        except Exception:
            continue

    # 官方名冊優先；備援只補缺少的代號。
    for fallback in TAIWAN_NAME_FALLBACKS.values():
        code = fallback["ticker"].split(".")[0]
        master.setdefault(code, dict(fallback))

    return master


def build_name_index(master: dict[str, dict]) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = {}

    for code, item in master.items():
        normalized = normalize_stock_name(item.get("name", ""))
        if not normalized:
            continue

        record = {
            "code": code,
            "ticker": item["ticker"],
            "name": item["name"],
            "market": item["market"],
        }
        index.setdefault(normalized, []).append(record)

    for fallback_name, fallback in TAIWAN_NAME_FALLBACKS.items():
        normalized = normalize_stock_name(fallback_name)
        record = {
            "code": fallback["ticker"].split(".")[0],
            "ticker": fallback["ticker"],
            "name": fallback["name"],
            "market": fallback["market"],
        }
        existing = index.setdefault(normalized, [])
        if not any(item["ticker"] == record["ticker"] for item in existing):
            existing.append(record)

    return index


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_yahoo_name(ticker: str) -> str:
    try:
        info = yf.Ticker(ticker).info or {}
        return (
            info.get("shortName")
            or info.get("longName")
            or info.get("displayName")
            or ticker
        )
    except Exception:
        return ticker


def _clean_raw_text(raw: str) -> str:
    text = str(raw).strip().upper()
    text = text.replace('="', "").replace('"', "").replace("'", "")
    return re.sub(r"\s+", "", text)


def _identity_from_item(raw: str, item: dict) -> StockIdentity:
    return StockIdentity(
        raw=raw,
        ticker=item["ticker"],
        name=item["name"],
        market=item["market"],
    )


def _resolve_taiwan_name(
    raw: str,
    cleaned: str,
    master: dict[str, dict],
) -> StockIdentity | None:
    index = build_name_index(master)
    normalized_input = normalize_stock_name(cleaned)

    if not normalized_input:
        return None

    # 完整名稱優先。
    exact = index.get(normalized_input, [])
    if len(exact) == 1:
        return _identity_from_item(raw, exact[0])
    if len(exact) > 1:
        options = "、".join(
            f'{item["name"]}（{item["code"]}）'
            for item in exact[:8]
        )
        raise ValueError(f"名稱有多個結果：{options}")

    # 輸入「台積電2330」或「2330台積電」時，代號優先。
    code_match = re.search(r"(?<!\d)(\d{4,6}[A-Z]?)(?![A-Z0-9])", cleaned)
    if code_match:
        code = code_match.group(1)
        item = master.get(code)
        if item:
            return _identity_from_item(raw, item)

    # 唯一的部分名稱可以自動轉換；多個結果則要求輸入更完整。
    partial_matches: list[dict] = []
    seen: set[str] = set()

    if len(normalized_input) >= 2:
        for normalized_name, records in index.items():
            if (
                normalized_input in normalized_name
                or normalized_name in normalized_input
            ):
                for record in records:
                    if record["ticker"] not in seen:
                        seen.add(record["ticker"])
                        partial_matches.append(record)

    if len(partial_matches) == 1:
        return _identity_from_item(raw, partial_matches[0])

    if len(partial_matches) > 1:
        options = "、".join(
            f'{item["name"]}（{item["code"]}）'
            for item in partial_matches[:8]
        )
        raise ValueError(
            f"名稱不夠明確，可能是：{options}。請輸入完整名稱或代號。"
        )

    return None


def _resolve_us_alias(raw: str, cleaned: str) -> StockIdentity | None:
    normalized = normalize_stock_name(cleaned)
    ticker = US_NAME_ALIASES.get(normalized)

    if not ticker:
        return None

    download_price(ticker, period="6mo")
    return StockIdentity(
        raw=raw,
        ticker=ticker,
        name=fetch_yahoo_name(ticker),
        market="美股／其他",
    )


def resolve_stock(raw: str) -> StockIdentity:
    """
    支援以下輸入：
    - 台股代號：2330、00985A
    - 台股名稱：台積電、群創、主動野村台灣50
    - 名稱加代號：台積電2330、2330台積電
    - 美股代號：AAPL、NVDA
    - 常見美股中文或英文名稱：蘋果、輝達、NVIDIA
    """
    cleaned = _clean_raw_text(raw)
    if not cleaned:
        raise ValueError("股票名稱或代號不可為空白。")

    master = fetch_taiwan_stock_master()

    explicit_match = re.fullmatch(
        r"([0-9]{4,6}[A-Z]?)[.](TW|TWO)",
        cleaned,
    )
    if explicit_match:
        code = explicit_match.group(1)
        suffix = f".{explicit_match.group(2)}"
        item = master.get(code)

        if item and item["ticker"].endswith(suffix):
            return _identity_from_item(raw, item)

        ticker = f"{code}{suffix}"
        download_price(ticker, period="6mo")
        return StockIdentity(
            raw=raw,
            ticker=ticker,
            name=fetch_yahoo_name(ticker),
            market=classify_market(ticker),
        )

    if re.fullmatch(r"[0-9]{4,6}[A-Z]?", cleaned):
        item = master.get(cleaned)
        if item:
            return _identity_from_item(raw, item)

        for ticker, market_name in [
            (f"{cleaned}.TW", "台股上市"),
            (f"{cleaned}.TWO", "台股上櫃"),
        ]:
            try:
                download_price(ticker, period="6mo")
                return StockIdentity(
                    raw=raw,
                    ticker=ticker,
                    name=fetch_yahoo_name(ticker),
                    market=market_name,
                )
            except Exception:
                continue

        raise ValueError("查無上市或上櫃行情，請確認股票代號。")

    taiwan_name_match = _resolve_taiwan_name(raw, cleaned, master)
    if taiwan_name_match:
        return taiwan_name_match

    us_alias_match = _resolve_us_alias(raw, cleaned)
    if us_alias_match:
        return us_alias_match

    # 純英文字母仍視為 Yahoo Finance 代號。
    if re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,14}", cleaned):
        download_price(cleaned, period="6mo")
        return StockIdentity(
            raw=raw,
            ticker=cleaned,
            name=fetch_yahoo_name(cleaned),
            market="美股／其他",
        )

    raise ValueError(
        "找不到符合的股票。請輸入完整股票名稱或股票代號。"
    )


def market_index_for(ticker: str) -> str:
    if ticker.endswith((".TW", ".TWO")):
        return "^TWII"
    return "^GSPC"
