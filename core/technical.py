from __future__ import annotations

import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for days in [5, 20, 60, 120]:
        out[f"MA{days}"] = out["Close"].rolling(days).mean()

    out["VOL20"] = out["Volume"].rolling(20).mean()

    delta = out["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI14"] = (100 - 100 / (1 + rs)).fillna(100)

    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    previous_close = out["Close"].shift(1)
    true_range = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - previous_close).abs(),
            (out["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["ATR14"] = true_range.rolling(14).mean()
    out["HIGH20_PREV"] = out["High"].rolling(20).max().shift(1)
    out["LOW20"] = out["Low"].rolling(20).min()
    out["RET20"] = out["Close"].pct_change(20) * 100
    out["VOLATILITY20"] = (
        out["Close"].pct_change().rolling(20).std() * np.sqrt(252) * 100
    )

    return out.dropna().copy()
