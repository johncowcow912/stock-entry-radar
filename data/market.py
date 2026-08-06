from __future__ import annotations

import pandas as pd
import streamlit as st
import yfinance as yf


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
        raise ValueError("查無行情，請確認股票代碼。")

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


def normalize_ticker(raw: str, selected_market: str) -> str:
    ticker = raw.strip().upper()
    if not ticker:
        return ticker

    if selected_market == "台股上市" and "." not in ticker:
        return f"{ticker}.TW"
    if selected_market == "台股上櫃" and "." not in ticker:
        return f"{ticker}.TWO"
    return ticker


def market_index_for(ticker: str) -> str:
    if ticker.endswith((".TW", ".TWO")):
        return "^TWII"
    return "^GSPC"
