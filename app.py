from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


@dataclass
class SignalResult:
    ticker: str
    name: str
    market: str
    price: float
    score: int
    action: str
    stop_loss: float
    risk_pct: float
    reasons: list[str]
    data: pd.DataFrame


def normalize_ticker(raw: str, market: str) -> str:
    ticker = raw.strip().upper()
    if not ticker:
        return ticker

    if market == "台股上市" and "." not in ticker:
        return f"{ticker}.TW"
    if market == "台股上櫃" and "." not in ticker:
        return f"{ticker}.TWO"
    return ticker


def download_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if df.empty:
        raise ValueError("查無資料，請確認股票代碼或稍後再試。")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"資料欄位不足：{', '.join(sorted(missing))}")

    return df.dropna(subset=["Close"]).copy()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["MA20"] = out["Close"].rolling(20).mean()
    out["MA60"] = out["Close"].rolling(60).mean()
    out["VOL20"] = out["Volume"].rolling(20).mean()

    delta = out["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI14"] = 100 - (100 / (1 + rs))
    out["RSI14"] = out["RSI14"].fillna(100)

    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.rolling(14).mean()

    out["HIGH20_PREV"] = out["High"].rolling(20).max().shift(1)
    out["LOW20"] = out["Low"].rolling(20).min()

    return out.dropna().copy()


def classify_market(ticker: str) -> str:
    if ticker.endswith(".TW"):
        return "台股上市"
    if ticker.endswith(".TWO"):
        return "台股上櫃"
    return "美股／其他"


def score_stock(ticker: str, market_index: Optional[str] = None) -> SignalResult:
    raw = download_data(ticker)
    df = add_indicators(raw)

    if len(df) < 5:
        raise ValueError("有效歷史資料不足，無法計算訊號。")

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    score = 0
    reasons: list[str] = []

    # 趨勢：最高 30 分
    if latest["Close"] > latest["MA20"]:
        score += 10
        reasons.append("股價站上20日均線")
    if latest["Close"] > latest["MA60"]:
        score += 10
        reasons.append("股價站上60日均線")
    if latest["MA20"] > prev["MA20"]:
        score += 10
        reasons.append("20日均線向上")

    # 動能：最高 25 分
    rsi = float(latest["RSI14"])
    if 45 <= rsi <= 65:
        score += 15
        reasons.append(f"RSI位於健康區間（{rsi:.1f}）")
    elif 35 <= rsi < 45:
        score += 10
        reasons.append(f"RSI自相對低檔區觀察（{rsi:.1f}）")
    elif 65 < rsi <= 72:
        score += 5
        reasons.append(f"RSI偏強但接近過熱（{rsi:.1f}）")
    else:
        reasons.append(f"RSI不在理想區間（{rsi:.1f}）")

    if latest["MACD"] > latest["MACD_SIGNAL"]:
        score += 10
        reasons.append("MACD位於多方訊號")

    # 成交量與突破：最高 25 分
    if latest["Volume"] > latest["VOL20"] * 1.2:
        score += 10
        reasons.append("成交量高於20日均量20%以上")
    elif latest["Volume"] > latest["VOL20"]:
        score += 5
        reasons.append("成交量高於20日均量")

    if latest["Close"] > latest["HIGH20_PREV"]:
        score += 15
        reasons.append("收盤突破前20日高點")
    elif latest["Close"] >= latest["MA20"] * 0.98:
        score += 8
        reasons.append("股價接近20日均線支撐")

    # 大盤濾網：最高 20 分
    if market_index:
        try:
            idx = add_indicators(download_data(market_index))
            idx_latest = idx.iloc[-1]
            if idx_latest["Close"] > idx_latest["MA60"]:
                score += 12
                reasons.append("所屬大盤站上60日均線")
            if idx_latest["MA20"] > idx.iloc[-2]["MA20"]:
                score += 8
                reasons.append("所屬大盤20日均線向上")
        except Exception:
            reasons.append("大盤資料暫時無法取得，未計入大盤分數")

    score = int(max(0, min(100, score)))

    atr_stop = latest["Close"] - 2 * latest["ATR14"]
    swing_stop = latest["LOW20"] * 0.99
    stop_loss = max(atr_stop, swing_stop)
    stop_loss = min(stop_loss, latest["Close"] * 0.99)
    risk_pct = max(0.0, (latest["Close"] - stop_loss) / latest["Close"] * 100)

    if score >= 80:
        action = "符合分批進場條件"
    elif score >= 65:
        action = "列入觀察，等待突破或回測"
    elif score >= 50:
        action = "訊號普通，暫不進場"
    else:
        action = "趨勢偏弱，避免承接"

    name = ticker
    try:
        info = yf.Ticker(ticker).fast_info
        name = getattr(info, "symbol", None) or ticker
    except Exception:
        pass

    return SignalResult(
        ticker=ticker,
        name=name,
        market=classify_market(ticker),
        price=float(latest["Close"]),
        score=score,
        action=action,
        stop_loss=float(stop_loss),
        risk_pct=float(risk_pct),
        reasons=reasons,
        data=df,
    )


def backtest(df: pd.DataFrame, entry_score: int = 80, hold_days: int = 20) -> dict:
    work = df.copy()
    signals = []

    for i in range(1, len(work) - hold_days):
        row = work.iloc[i]
        prev = work.iloc[i - 1]
        s = 0

        s += 10 if row["Close"] > row["MA20"] else 0
        s += 10 if row["Close"] > row["MA60"] else 0
        s += 10 if row["MA20"] > prev["MA20"] else 0

        if 45 <= row["RSI14"] <= 65:
            s += 15
        elif 35 <= row["RSI14"] < 45:
            s += 10
        elif 65 < row["RSI14"] <= 72:
            s += 5

        s += 10 if row["MACD"] > row["MACD_SIGNAL"] else 0
        s += 10 if row["Volume"] > row["VOL20"] * 1.2 else (5 if row["Volume"] > row["VOL20"] else 0)
        s += 15 if row["Close"] > row["HIGH20_PREV"] else (8 if row["Close"] >= row["MA20"] * 0.98 else 0)

        if s >= entry_score:
            entry = float(row["Close"])
            exit_price = float(work.iloc[i + hold_days]["Close"])
            ret = (exit_price / entry - 1) * 100
            signals.append(ret)

    if not signals:
        return {"trades": 0, "win_rate": 0.0, "avg_return": 0.0, "total_compound": 0.0}

    arr = np.array(signals)
    compound = (np.prod(1 + arr / 100) - 1) * 100
    return {
        "trades": int(len(arr)),
        "win_rate": float((arr > 0).mean() * 100),
        "avg_return": float(arr.mean()),
        "total_compound": float(compound),
    }


st.set_page_config(page_title="台美股進場雷達", page_icon="📈", layout="wide")
st.title("📈 台美股進場雷達")
st.caption("技術面評分、風險參考與簡易歷史回測；不構成投資建議。")

with st.sidebar:
    st.header("掃描設定")
    market = st.selectbox("市場", ["美股", "台股上市", "台股上櫃"])
    raw_tickers = st.text_area(
        "股票代碼（每行或逗號分隔）",
        value="AAPL\nMSFT\n2330.TW",
        help="美股例如 AAPL；台股上市例如 2330 或 2330.TW；上櫃例如 6488 或 6488.TWO。",
    )
    use_market_filter = st.checkbox("加入大盤趨勢濾網", value=True)
    run = st.button("開始掃描", type="primary", use_container_width=True)

if run:
    tokens = [x.strip() for x in raw_tickers.replace(",", "\n").splitlines() if x.strip()]
    tickers = [normalize_ticker(t, market) for t in tokens]

    if market == "美股":
        market_index = "^GSPC" if use_market_filter else None
    else:
        market_index = "^TWII" if use_market_filter else None

    results = []
    errors = []

    progress = st.progress(0)
    for idx, ticker in enumerate(tickers):
        try:
            results.append(score_stock(ticker, market_index))
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")
        progress.progress((idx + 1) / max(1, len(tickers)))

    if results:
        summary = pd.DataFrame(
            [
                {
                    "股票": r.ticker,
                    "市場": r.market,
                    "最新價": round(r.price, 2),
                    "進場分數": r.score,
                    "判定": r.action,
                    "停損參考": round(r.stop_loss, 2),
                    "風險幅度": f"{r.risk_pct:.1f}%",
                }
                for r in results
            ]
        ).sort_values("進場分數", ascending=False)

        st.subheader("掃描結果")
        st.dataframe(summary, use_container_width=True, hide_index=True)

        csv = summary.to_csv(index=False).encode("utf-8-sig")
        st.download_button("下載掃描結果 CSV", csv, "stock_signals.csv", "text/csv")

        for r in sorted(results, key=lambda x: x.score, reverse=True):
            with st.expander(f"{r.ticker}｜{r.score}分｜{r.action}"):
                c1, c2, c3 = st.columns(3)
                c1.metric("最新價", f"{r.price:,.2f}")
                c2.metric("進場分數", f"{r.score}/100")
                c3.metric("停損參考", f"{r.stop_loss:,.2f}", f"-{r.risk_pct:.1f}%")

                st.write("判斷依據：" + "、".join(r.reasons))

                chart = r.data[["Close", "MA20", "MA60"]].tail(180)
                st.line_chart(chart)

                bt = backtest(r.data, entry_score=80, hold_days=20)
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("歷史訊號次數", bt["trades"])
                b2.metric("20日後勝率", f'{bt["win_rate"]:.1f}%')
                b3.metric("平均報酬", f'{bt["avg_return"]:.2f}%')
                b4.metric("訊號複利結果", f'{bt["total_compound"]:.2f}%')

                st.caption("回測未計入交易成本、滑價、股息與稅費，且過去績效不代表未來。")

    if errors:
        st.warning("部分代碼無法分析：\n\n" + "\n".join(errors))
else:
    st.info("在左側輸入股票代碼後，按「開始掃描」。")
