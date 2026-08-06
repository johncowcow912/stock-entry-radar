
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


@dataclass
class SignalResult:
    ticker: str
    market: str
    price: float
    score: int
    action: str
    buy_ratio: int
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    risk_pct: float
    reasons: list[str]
    warnings: list[str]
    data: pd.DataFrame


def normalize_ticker(raw: str, market: str) -> str:
    ticker = raw.strip().upper()
    if market == "台股上市" and "." not in ticker:
        return f"{ticker}.TW"
    if market == "台股上櫃" and "." not in ticker:
        return f"{ticker}.TWO"
    return ticker


def classify_market(ticker: str) -> str:
    if ticker.endswith(".TW"):
        return "台股上市"
    if ticker.endswith(".TWO"):
        return "台股上櫃"
    return "美股／其他"


@st.cache_data(ttl=1800, show_spinner=False)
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
        raise ValueError("查無行情，請確認股票代碼。")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"]).copy()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["MA5"] = out["Close"].rolling(5).mean()
    out["MA20"] = out["Close"].rolling(20).mean()
    out["MA60"] = out["Close"].rolling(60).mean()
    out["MA120"] = out["Close"].rolling(120).mean()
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


def market_index_for(ticker: str) -> str:
    return "^TWII" if ticker.endswith((".TW", ".TWO")) else "^GSPC"


def score_market(index_ticker: str) -> tuple[int, list[str], list[str]]:
    score = 0
    reasons, warnings = [], []
    try:
        idx = add_indicators(download_data(index_ticker))
        latest, prev = idx.iloc[-1], idx.iloc[-2]
        if latest["Close"] > latest["MA60"]:
            score += 10
            reasons.append("大盤站上60日均線")
        else:
            warnings.append("大盤在60日均線下方")
        if latest["MA20"] > prev["MA20"]:
            score += 6
            reasons.append("大盤20日均線向上")
        if latest["Close"] > latest["MA20"]:
            score += 4
            reasons.append("大盤站上20日均線")
    except Exception:
        warnings.append("大盤資料暫時無法取得")
    return score, reasons, warnings


def score_stock(ticker: str, use_market_filter: bool = True) -> SignalResult:
    df = add_indicators(download_data(ticker))
    latest, prev = df.iloc[-1], df.iloc[-2]

    score = 0
    reasons, warnings = [], []

    if latest["Close"] > latest["MA20"]:
        score += 10
        reasons.append("股價站上20日均線")
    else:
        warnings.append("股價在20日均線下方")

    if latest["Close"] > latest["MA60"]:
        score += 10
        reasons.append("股價站上60日均線")
    else:
        warnings.append("股價在60日均線下方")

    if latest["MA20"] > prev["MA20"]:
        score += 10
        reasons.append("20日均線向上")
    else:
        warnings.append("20日均線尚未轉強")

    rsi = float(latest["RSI14"])
    if 45 <= rsi <= 65:
        score += 15
        reasons.append(f"RSI健康（{rsi:.1f}）")
    elif 35 <= rsi < 45:
        score += 10
        reasons.append(f"RSI接近低檔（{rsi:.1f}）")
    elif 65 < rsi <= 72:
        score += 5
        warnings.append(f"RSI偏高（{rsi:.1f}）")
    else:
        warnings.append(f"RSI不理想（{rsi:.1f}）")

    if latest["MACD"] > latest["MACD_SIGNAL"]:
        score += 10
        reasons.append("MACD維持多方")
    else:
        warnings.append("MACD尚未轉多")

    if latest["Volume"] > latest["VOL20"] * 1.2:
        score += 10
        reasons.append("成交量明顯放大")
    elif latest["Volume"] > latest["VOL20"]:
        score += 5
        reasons.append("成交量高於20日均量")
    else:
        warnings.append("成交量未放大")

    if latest["Close"] > latest["HIGH20_PREV"]:
        score += 15
        reasons.append("突破前20日高點")
    elif latest["Close"] >= latest["MA20"] * 0.98:
        score += 8
        reasons.append("接近20日均線支撐")
    else:
        warnings.append("尚未突破或有效回測")

    if use_market_filter:
        m_score, m_reasons, m_warnings = score_market(market_index_for(ticker))
        score += m_score
        reasons.extend(m_reasons)
        warnings.extend(m_warnings)

    score = int(max(0, min(100, score)))

    atr_stop = latest["Close"] - 2 * latest["ATR14"]
    swing_stop = latest["LOW20"] * 0.99
    stop_loss = min(max(atr_stop, swing_stop), latest["Close"] * 0.99)
    risk_pct = max(0.0, (latest["Close"] - stop_loss) / latest["Close"] * 100)

    one_r = latest["Close"] - stop_loss
    take_profit_1 = latest["Close"] + 1.5 * one_r
    take_profit_2 = latest["Close"] + 2.5 * one_r

    if score >= 85 and risk_pct <= 8 and rsi <= 72:
        action, buy_ratio = "可考慮小量分批布局", 30
    elif score >= 75:
        action, buy_ratio = "條件偏多，等待回測或突破確認", 20
    elif score >= 65:
        action, buy_ratio = "列入觀察，暫不追價", 10
    elif score >= 50:
        action, buy_ratio = "訊號普通，先等待", 0
    else:
        action, buy_ratio = "趨勢偏弱，避免承接", 0

    if risk_pct > 10:
        warnings.append("停損距離超過10%，波動較高")
        buy_ratio = min(buy_ratio, 10)

    return SignalResult(
        ticker=ticker,
        market=classify_market(ticker),
        price=float(latest["Close"]),
        score=score,
        action=action,
        buy_ratio=buy_ratio,
        stop_loss=float(stop_loss),
        take_profit_1=float(take_profit_1),
        take_profit_2=float(take_profit_2),
        risk_pct=float(risk_pct),
        reasons=reasons,
        warnings=warnings,
        data=df,
    )


def position_size(capital: float, risk_pct: float, price: float, stop_loss: float) -> tuple[int, float]:
    if capital <= 0 or price <= stop_loss:
        return 0, 0.0
    max_loss = capital * risk_pct / 100
    per_share_loss = price - stop_loss
    shares = math.floor(max_loss / per_share_loss)
    shares = min(shares, math.floor(capital * 0.30 / price))
    return max(0, shares), max(0, shares) * price


st.set_page_config(page_title="台美股進場雷達 2.0", page_icon="📈", layout="wide")
st.title("📈 台美股進場雷達 2.0")
st.caption("自選股排行榜、分批進場、停損停利與資金控管｜僅供研究，不構成投資建議")

with st.sidebar:
    st.header("⚙️ 掃描設定")
    market = st.selectbox("輸入市場", ["自動判斷", "美股", "台股上市", "台股上櫃"])
    watchlist = st.text_area(
        "我的自選股",
        value="2330.TW\n2317.TW\n6770.TW\nAAPL\nMSFT\nNVDA\nCRCL",
        height=210,
    )
    use_market = st.checkbox("加入大盤趨勢濾網", value=True)
    capital = st.number_input("可運用資金", min_value=0.0, value=300000.0, step=10000.0)
    per_trade_risk = st.slider("每筆最大可承受損失", 0.5, 3.0, 1.0, 0.5)
    run = st.button("🔍 掃描全部自選股", type="primary", use_container_width=True)

if run:
    tokens = [x.strip() for x in watchlist.replace(",", "\n").splitlines() if x.strip()]
    tickers = []
    for t in tokens:
        if market == "台股上市":
            tickers.append(normalize_ticker(t, "台股上市"))
        elif market == "台股上櫃":
            tickers.append(normalize_ticker(t, "台股上櫃"))
        else:
            tickers.append(t.upper())

    results, errors = [], []
    progress = st.progress(0)
    for i, ticker in enumerate(tickers):
        try:
            results.append(score_stock(ticker, use_market))
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")
        progress.progress((i + 1) / max(1, len(tickers)))

    st.session_state["results"] = results
    st.session_state["errors"] = errors

results = st.session_state.get("results", [])
errors = st.session_state.get("errors", [])

tab1, tab2, tab3 = st.tabs(["🔥 今日排行榜", "🔎 單檔分析", "📘 使用說明"])

with tab1:
    if not results:
        st.info("請從左側輸入自選股並按下掃描。")
    else:
        ranked = sorted(results, key=lambda x: x.score, reverse=True)
        df_summary = pd.DataFrame([
            {
                "排名": i + 1,
                "股票": r.ticker,
                "最新價": round(r.price, 2),
                "分數": r.score,
                "建議": r.action,
                "首批比例": f"{r.buy_ratio}%",
                "停損": round(r.stop_loss, 2),
                "風險": f"{r.risk_pct:.1f}%",
                "第一停利": round(r.take_profit_1, 2),
            }
            for i, r in enumerate(ranked)
        ])
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        for r in ranked[:5]:
            with st.expander(f"{r.ticker}｜{r.score}分｜{r.action}"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("最新價", f"{r.price:,.2f}")
                c2.metric("建議首批", f"{r.buy_ratio}%")
                c3.metric("停損參考", f"{r.stop_loss:,.2f}")
                c4.metric("第一停利", f"{r.take_profit_1:,.2f}")

                shares, value = position_size(capital, per_trade_risk, r.price, r.stop_loss)
                st.write(f"參考股數：**{shares:,} 股**｜參考部位：**{value:,.0f}**")
                st.success("有利條件：" + "、".join(r.reasons))
                if r.warnings:
                    st.warning("風險提醒：" + "、".join(r.warnings))
                st.line_chart(r.data[["Close", "MA20", "MA60"]].tail(180))

with tab2:
    if results:
        selected = st.selectbox("選擇股票", [r.ticker for r in results])
        r = next(x for x in results if x.ticker == selected)
        st.subheader(f"{r.ticker} 詳細分析")
        st.write(f"### {r.score}分｜{r.action}")
        st.write(f"建議首批：**{r.buy_ratio}%**")
        st.write(f"停損：**{r.stop_loss:.2f}**｜第一停利：**{r.take_profit_1:.2f}**｜第二停利：**{r.take_profit_2:.2f}**")
        st.success("支持條件：" + "、".join(r.reasons))
        if r.warnings:
            st.warning("留意條件：" + "、".join(r.warnings))
        st.line_chart(r.data[["Close", "MA5", "MA20", "MA60", "MA120"]].tail(240))
    else:
        st.info("先完成一次掃描。")

with tab3:
    st.markdown("""
### 2.0 新增功能
- 自選股排行榜
- 分批進場比例
- 停損與兩段停利
- 依資金估算參考股數
- 每檔有利條件與風險提醒
- 更適合手機查看的分頁介面

### 分數判讀
- 85分以上：可小量分批
- 75–84分：等待確認
- 65–74分：列入觀察
- 50–64分：先等待
- 49分以下：避免承接

這不是保證獲利工具，重大新聞、財報與政策仍需另外查證。
""")

if errors:
    st.error("以下代碼分析失敗：\n\n" + "\n".join(errors))
