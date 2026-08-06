from __future__ import annotations

from dataclasses import dataclass
import re

import pandas as pd
import requests
import streamlit as st
import yfinance as yf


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
        raise ValueError("查無行情，請確認股票代號。")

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
    取得臺灣上市及上櫃證券代號與名稱。
    任一資料源暫時失敗時，仍保留另一資料源的結果。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; PersonalStockRadar/4.1.2)",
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

    return master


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


def _clean_raw_code(raw: str) -> str:
    text = str(raw).strip().upper()
    text = text.replace('="', "").replace('"', "").replace("'", "")
    return re.sub(r"\s+", "", text)


def resolve_stock(raw: str) -> StockIdentity:
    """
    使用者只需輸入代號：
    - 台股先由證交所／櫃買中心名冊自動判斷 TW 或 TWO。
    - 名冊暫時無法取得時，再依序嘗試 .TW 與 .TWO。
    - 英文字母代號視為美股或其他 Yahoo Finance 支援標的。
    """
    cleaned = _clean_raw_code(raw)
    if not cleaned:
        raise ValueError("股票代號不可為空白。")

    explicit_match = re.fullmatch(
        r"([0-9]{4,6}[A-Z]?)[.](TW|TWO)",
        cleaned,
    )
    master = fetch_taiwan_stock_master()

    if explicit_match:
        code = explicit_match.group(1)
        suffix = f".{explicit_match.group(2)}"
        item = master.get(code)

        if item and item["ticker"].endswith(suffix):
            return StockIdentity(
                raw=raw,
                ticker=item["ticker"],
                name=item["name"],
                market=item["market"],
            )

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
            return StockIdentity(
                raw=raw,
                ticker=item["ticker"],
                name=item["name"],
                market=item["market"],
            )

        attempts = [
            (f"{cleaned}.TW", "台股上市"),
            (f"{cleaned}.TWO", "台股上櫃"),
        ]
        for ticker, market_name in attempts:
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

        raise ValueError(
            "查無上市或上櫃行情，請確認股票代號。"
        )

    ticker = cleaned
    download_price(ticker, period="6mo")
    return StockIdentity(
        raw=raw,
        ticker=ticker,
        name=fetch_yahoo_name(ticker),
        market="美股／其他",
    )


def market_index_for(ticker: str) -> str:
    if ticker.endswith((".TW", ".TWO")):
        return "^TWII"
    return "^GSPC"
