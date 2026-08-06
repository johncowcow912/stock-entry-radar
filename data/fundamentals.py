from __future__ import annotations

import streamlit as st
import yfinance as yf


FIELDS = [
    "marketCap",
    "trailingPE",
    "forwardPE",
    "revenueGrowth",
    "earningsGrowth",
    "profitMargins",
    "returnOnEquity",
    "debtToEquity",
    "freeCashflow",
    "operatingCashflow",
]


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_fundamentals(ticker: str) -> dict:
    result = {key: None for key in FIELDS}
    try:
        info = yf.Ticker(ticker).info or {}
        for key in FIELDS:
            result[key] = info.get(key)
    except Exception:
        pass
    return result
