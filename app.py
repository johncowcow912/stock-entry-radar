
from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
import math
import time

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


@dataclass
class StockAnalysis:
    ticker: str
    market: str
    price: float
    technical_score: int
    fundamental_score: int
    market_score: int
    total_score: int
    action: str
    buy_ratio: int
    stop_loss: float
    target_1: float
    target_2: float
    risk_pct: float
    summary: str
    positives: list[str]
    risks: list[str]
    fundamentals: dict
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


def classify_market(ticker: str) -> str:
    if ticker.endswith(".TW"):
        return "台股上市"
    if ticker.endswith(".TWO"):
        return "台股上櫃"
    return "美股／其他"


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
        raise ValueError("查無行情，請確認代碼。")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError("行情欄位不完整。")
    return df.dropna(subset=["Close"]).copy()


@st.cache_data(ttl=21600, show_spinner=False)
def get_fundamentals(ticker: str) -> dict:
    result = {
        "market_cap": None,
        "trailing_pe": None,
        "forward_pe": None,
        "revenue_growth": None,
        "earnings_growth": None,
        "profit_margin": None,
        "return_on_equity": None,
        "debt_to_equity": None,
        "free_cashflow": None,
        "operating_cashflow": None,
    }
    try:
        info = yf.Ticker(ticker).info or {}
        for key in result:
            result[key] = info.get(key)
    except Exception:
        pass
    return result


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for n in [5, 20, 60, 120]:
        out[f"MA{n}"] = out["Close"].rolling(n).mean()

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
    out["RET20"] = out["Close"].pct_change(20) * 100
    out["VOLATILITY20"] = out["Close"].pct_change().rolling(20).std() * np.sqrt(252) * 100

    return out.dropna().copy()


def market_index(ticker: str) -> str:
    return "^TWII" if ticker.endswith((".TW", ".TWO")) else "^GSPC"


def evaluate_market(ticker: str) -> tuple[int, list[str], list[str]]:
    score = 0
    positives, risks = [], []
    try:
        idx = add_indicators(download_price(market_index(ticker)))
        latest, prev = idx.iloc[-1], idx.iloc[-2]

        if latest["Close"] > latest["MA60"]:
            score += 12
            positives.append("大盤站上60日均線")
        else:
            risks.append("大盤仍在60日均線下方")

        if latest["Close"] > latest["MA20"]:
            score += 8
            positives.append("大盤站上20日均線")
        else:
            risks.append("大盤短線尚未站穩20日均線")

        if latest["MA20"] > prev["MA20"]:
            score += 5
            positives.append("大盤20日均線向上")
    except Exception:
        risks.append("大盤資料暫時無法取得")
    return min(score, 25), positives, risks


def evaluate_fundamentals(f: dict) -> tuple[int, list[str], list[str]]:
    score = 0
    positives, risks = [], []

    rg = f.get("revenue_growth")
    if isinstance(rg, (int, float)):
        if rg > 0.15:
            score += 15
            positives.append(f"營收成長強勁（{rg*100:.1f}%）")
        elif rg > 0:
            score += 8
            positives.append(f"營收維持成長（{rg*100:.1f}%）")
        else:
            risks.append(f"營收成長為負（{rg*100:.1f}%）")
    else:
        risks.append("營收成長資料不足")

    eg = f.get("earnings_growth")
    if isinstance(eg, (int, float)):
        if eg > 0.15:
            score += 15
            positives.append(f"獲利成長強勁（{eg*100:.1f}%）")
        elif eg > 0:
            score += 8
            positives.append(f"獲利維持成長（{eg*100:.1f}%）")
        else:
            risks.append(f"獲利成長為負（{eg*100:.1f}%）")
    else:
        risks.append("獲利成長資料不足")

    pm = f.get("profit_margin")
    if isinstance(pm, (int, float)):
        if pm > 0.20:
            score += 10
            positives.append(f"淨利率佳（{pm*100:.1f}%）")
        elif pm > 0.08:
            score += 6
            positives.append(f"淨利率尚可（{pm*100:.1f}%）")
        elif pm < 0:
            risks.append("公司目前仍在虧損")

    roe = f.get("return_on_equity")
    if isinstance(roe, (int, float)):
        if roe > 0.20:
            score += 10
            positives.append(f"ROE良好（{roe*100:.1f}%）")
        elif roe > 0.10:
            score += 6
            positives.append(f"ROE尚可（{roe*100:.1f}%）")

    de = f.get("debt_to_equity")
    if isinstance(de, (int, float)):
        if de < 80:
            score += 5
            positives.append("負債比相對可控")
        elif de > 200:
            risks.append("負債比偏高")

    fcf = f.get("free_cashflow")
    if isinstance(fcf, (int, float)):
        if fcf > 0:
            score += 5
            positives.append("自由現金流為正")
        else:
            risks.append("自由現金流為負")

    return min(score, 60), positives, risks


def evaluate_technical(df: pd.DataFrame) -> tuple[int, list[str], list[str]]:
    latest, prev = df.iloc[-1], df.iloc[-2]
    score = 0
    positives, risks = [], []

    if latest["Close"] > latest["MA20"]:
        score += 12
        positives.append("站上20日均線")
    else:
        risks.append("股價在20日均線下方")

    if latest["Close"] > latest["MA60"]:
        score += 12
        positives.append("站上60日均線")
    else:
        risks.append("股價在60日均線下方")

    if latest["MA20"] > prev["MA20"]:
        score += 8
        positives.append("20日均線向上")
    else:
        risks.append("20日均線尚未轉強")

    rsi = float(latest["RSI14"])
    if 45 <= rsi <= 65:
        score += 12
        positives.append(f"RSI健康（{rsi:.1f}）")
    elif 35 <= rsi < 45:
        score += 7
        positives.append(f"RSI接近低檔（{rsi:.1f}）")
    elif rsi > 72:
        risks.append(f"RSI過熱（{rsi:.1f}）")
    elif rsi > 65:
        score += 4
        risks.append(f"RSI偏高（{rsi:.1f}）")
    else:
        risks.append(f"RSI偏弱（{rsi:.1f}）")

    if latest["MACD"] > latest["MACD_SIGNAL"]:
        score += 10
        positives.append("MACD維持多方")
    else:
        risks.append("MACD尚未轉多")

    if latest["Volume"] > latest["VOL20"] * 1.2:
        score += 8
        positives.append("成交量明顯放大")
    elif latest["Volume"] > latest["VOL20"]:
        score += 4
        positives.append("成交量高於20日均量")
    else:
        risks.append("成交量未明顯放大")

    if latest["Close"] > latest["HIGH20_PREV"]:
        score += 8
        positives.append("突破前20日高點")
    elif latest["Close"] >= latest["MA20"] * 0.98:
        score += 5
        positives.append("接近20日均線支撐")
    else:
        risks.append("尚未形成突破或有效回測")

    return min(score, 70), positives, risks


def build_summary(ticker: str, total: int, positives: list[str], risks: list[str], action: str) -> str:
    strong = "、".join(positives[:3]) if positives else "目前沒有明顯優勢"
    weak = "、".join(risks[:3]) if risks else "暫無重大技術警訊"

    if total >= 85:
        tone = "整體條件偏強，但不代表可以追價。"
    elif total >= 70:
        tone = "整體偏多，較適合等待確認後分批。"
    elif total >= 55:
        tone = "多空條件混合，現階段以觀察為主。"
    else:
        tone = "整體條件偏弱，保留現金通常比勉強進場更有利。"

    return (
        f"{ticker}目前綜合分數為{total}分。{tone}"
        f"主要優勢是：{strong}。"
        f"主要風險是：{weak}。"
        f"目前策略：{action}。"
    )


def analyze_stock(ticker: str) -> StockAnalysis:
    df = add_indicators(download_price(ticker))
    fundamentals = get_fundamentals(ticker)

    tech_raw, tech_pos, tech_risk = evaluate_technical(df)
    fund_raw, fund_pos, fund_risk = evaluate_fundamentals(fundamentals)
    market_raw, market_pos, market_risk = evaluate_market(ticker)

    technical_score = round(tech_raw / 70 * 100)
    fundamental_score = round(fund_raw / 60 * 100)
    market_score = round(market_raw / 25 * 100)

    # 權重：技術45%、基本面35%、市場20%
    total_score = round(
        technical_score * 0.45
        + fundamental_score * 0.35
        + market_score * 0.20
    )

    latest = df.iloc[-1]
    atr_stop = latest["Close"] - 2 * latest["ATR14"]
    swing_stop = latest["LOW20"] * 0.99
    stop_loss = min(max(atr_stop, swing_stop), latest["Close"] * 0.99)
    risk_pct = max(0.0, (latest["Close"] - stop_loss) / latest["Close"] * 100)

    one_r = latest["Close"] - stop_loss
    target_1 = latest["Close"] + one_r * 1.5
    target_2 = latest["Close"] + one_r * 2.5

    if total_score >= 85 and risk_pct <= 8:
        action, buy_ratio = "可考慮小量分批布局", 30
    elif total_score >= 70:
        action, buy_ratio = "等待回測或突破確認", 20
    elif total_score >= 55:
        action, buy_ratio = "列入觀察，暫不追價", 10
    else:
        action, buy_ratio = "先等待，不急著進場", 0

    positives = tech_pos + fund_pos + market_pos
    risks = tech_risk + fund_risk + market_risk
    if risk_pct > 10:
        risks.append("停損距離超過10%，波動較高")
        buy_ratio = min(buy_ratio, 10)

    summary = build_summary(ticker, total_score, positives, risks, action)

    return StockAnalysis(
        ticker=ticker,
        market=classify_market(ticker),
        price=float(latest["Close"]),
        technical_score=technical_score,
        fundamental_score=fundamental_score,
        market_score=market_score,
        total_score=total_score,
        action=action,
        buy_ratio=buy_ratio,
        stop_loss=float(stop_loss),
        target_1=float(target_1),
        target_2=float(target_2),
        risk_pct=float(risk_pct),
        summary=summary,
        positives=positives,
        risks=risks,
        fundamentals=fundamentals,
        data=df,
    )


def position_size(capital: float, per_trade_risk: float, price: float, stop_loss: float) -> tuple[int, float]:
    if capital <= 0 or price <= stop_loss:
        return 0, 0.0
    max_loss = capital * per_trade_risk / 100
    per_share_loss = price - stop_loss
    shares = math.floor(max_loss / per_share_loss)
    cap_limited = math.floor(capital * 0.30 / price)
    shares = max(0, min(shares, cap_limited))
    return shares, shares * price


def score_badge(score: int) -> str:
    if score >= 85:
        return "🟢 強勢"
    if score >= 70:
        return "🟡 偏多"
    if score >= 55:
        return "🟠 觀察"
    return "🔴 偏弱"


def format_pct(value):
    if isinstance(value, (int, float)):
        return f"{value * 100:.1f}%"
    return "資料不足"


st.set_page_config(
    page_title="台美股 AI 投資助理 3.0",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem;}
.stock-card {
    border: 1px solid rgba(128,128,128,.25);
    border-radius: 18px;
    padding: 18px;
    margin-bottom: 12px;
    background: rgba(255,255,255,.02);
}
.score-big {font-size: 2.2rem; font-weight: 800;}
.small-muted {opacity: .72; font-size: .92rem;}
@media (max-width: 700px) {
    .block-container {padding-left: 1rem; padding-right: 1rem;}
}
</style>
""", unsafe_allow_html=True)

st.title("📊 台美股 AI 投資助理 3.0")
st.caption("技術面＋基本面＋大盤趨勢＋持股追蹤｜規則式決策輔助，不保證獲利")

with st.sidebar:
    st.header("⚙️ 設定")
    market = st.selectbox("輸入市場", ["自動判斷", "美股", "台股上市", "台股上櫃"])
    watchlist = st.text_area(
        "我的自選股",
        value=st.session_state.get(
            "watchlist_v3",
            "2330.TW\n2317.TW\n6770.TW\nAAPL\nMSFT\nNVDA\nCRCL",
        ),
        height=220,
    )
    st.session_state["watchlist_v3"] = watchlist

    capital = st.number_input("可運用資金", min_value=0.0, value=300000.0, step=10000.0)
    per_trade_risk = st.slider("每筆最大可承受損失", 0.5, 3.0, 1.0, 0.5)
    run = st.button("🚀 更新今日分析", type="primary", use_container_width=True)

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

    analyses, errors = [], []
    progress = st.progress(0)
    status = st.empty()

    for i, ticker in enumerate(tickers):
        status.write(f"分析中：{ticker}")
        try:
            analyses.append(analyze_stock(ticker))
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")
        progress.progress((i + 1) / max(1, len(tickers)))

    status.empty()
    st.session_state["analyses_v3"] = analyses
    st.session_state["errors_v3"] = errors

analyses = st.session_state.get("analyses_v3", [])
errors = st.session_state.get("errors_v3", [])

tab_home, tab_detail, tab_portfolio, tab_help = st.tabs(
    ["🏠 首頁", "🔎 個股分析", "💼 持股追蹤", "📘 說明"]
)

with tab_home:
    if not analyses:
        st.info("請從左側輸入自選股，按下「更新今日分析」。")
    else:
        ranked = sorted(analyses, key=lambda x: x.total_score, reverse=True)
        top = ranked[0]

        st.subheader("今日最佳機會")
        st.markdown(
            f"""
<div class="stock-card">
<div class="small-muted">{score_badge(top.total_score)}</div>
<div style="font-size:1.55rem;font-weight:800;">{top.ticker}</div>
<div class="score-big">{top.total_score} 分</div>
<div>{top.action}</div>
<div class="small-muted">最新價 {top.price:,.2f}｜首批 {top.buy_ratio}%｜停損 {top.stop_loss:,.2f}</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.write(top.summary)

        st.subheader("今日排行榜")
        for r in ranked:
            c1, c2, c3, c4 = st.columns([1.2, 1, 1.6, 1.2])
            c1.markdown(f"**{r.ticker}**")
            c2.markdown(f"**{r.total_score}分**")
            c3.write(r.action)
            c4.write(score_badge(r.total_score))

        export = pd.DataFrame([
            {
                "股票": r.ticker,
                "綜合分數": r.total_score,
                "技術面": r.technical_score,
                "基本面": r.fundamental_score,
                "市場": r.market_score,
                "最新價": round(r.price, 2),
                "建議": r.action,
                "首批比例": f"{r.buy_ratio}%",
                "停損": round(r.stop_loss, 2),
                "第一目標": round(r.target_1, 2),
                "第二目標": round(r.target_2, 2),
            }
            for r in ranked
        ])
        st.download_button(
            "下載今日排行榜",
            export.to_csv(index=False).encode("utf-8-sig"),
            "stock_ai_ranking_v3.csv",
            "text/csv",
        )

with tab_detail:
    if not analyses:
        st.info("請先完成一次分析。")
    else:
        ticker = st.selectbox("選擇股票", [r.ticker for r in analyses])
        r = next(x for x in analyses if x.ticker == ticker)

        st.subheader(f"{r.ticker}｜{score_badge(r.total_score)}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("綜合分數", f"{r.total_score}/100")
        c2.metric("技術面", f"{r.technical_score}/100")
        c3.metric("基本面", f"{r.fundamental_score}/100")
        c4.metric("市場環境", f"{r.market_score}/100")

        st.markdown("### AI 分析摘要")
        st.info(r.summary)

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("最新價", f"{r.price:,.2f}")
        p2.metric("建議首批", f"{r.buy_ratio}%")
        p3.metric("停損參考", f"{r.stop_loss:,.2f}", f"-{r.risk_pct:.1f}%")
        p4.metric("第二目標", f"{r.target_2:,.2f}")

        shares, position_value = position_size(
            capital, per_trade_risk, r.price, r.stop_loss
        )
        st.write(
            f"依資金 **{capital:,.0f}**、每筆風險 **{per_trade_risk:.1f}%**，"
            f"參考部位約 **{shares:,} 股／{position_value:,.0f}**。"
        )

        if r.positives:
            st.success("有利條件：" + "、".join(r.positives[:8]))
        if r.risks:
            st.warning("風險提醒：" + "、".join(r.risks[:8]))

        st.subheader("價格與均線")
        st.line_chart(r.data[["Close", "MA5", "MA20", "MA60", "MA120"]].tail(240))

        st.subheader("基本面摘要")
        f = r.fundamentals
        fundamentals_table = pd.DataFrame(
            {
                "項目": [
                    "營收成長",
                    "獲利成長",
                    "淨利率",
                    "ROE",
                    "負債權益比",
                    "自由現金流",
                    "本益比",
                    "預估本益比",
                ],
                "數值": [
                    format_pct(f.get("revenue_growth")),
                    format_pct(f.get("earnings_growth")),
                    format_pct(f.get("profit_margin")),
                    format_pct(f.get("return_on_equity")),
                    f'{f.get("debt_to_equity"):.1f}' if isinstance(f.get("debt_to_equity"), (int, float)) else "資料不足",
                    f'{f.get("free_cashflow"):,.0f}' if isinstance(f.get("free_cashflow"), (int, float)) else "資料不足",
                    f'{f.get("trailing_pe"):.1f}' if isinstance(f.get("trailing_pe"), (int, float)) else "資料不足",
                    f'{f.get("forward_pe"):.1f}' if isinstance(f.get("forward_pe"), (int, float)) else "資料不足",
                ],
            }
        )
        st.dataframe(fundamentals_table, hide_index=True, use_container_width=True)

with tab_portfolio:
    st.subheader("💼 持股追蹤")
    st.caption("資料只保存在目前瀏覽器工作階段；可下載CSV備份，下次再上傳。")

    uploaded = st.file_uploader("上傳持股CSV（選用）", type=["csv"])
    if uploaded is not None:
        try:
            st.session_state["portfolio_v3"] = pd.read_csv(uploaded)
        except Exception:
            st.error("CSV格式無法讀取。")

    portfolio = st.session_state.get(
        "portfolio_v3",
        pd.DataFrame(columns=["股票", "買進成本", "股數"]),
    )

    with st.form("add_holding", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        ticker_input = c1.text_input("股票代碼")
        cost_input = c2.number_input("買進成本", min_value=0.0, step=1.0)
        shares_input = c3.number_input("股數", min_value=0.0, step=1.0)
        submitted = st.form_submit_button("加入持股")

        if submitted and ticker_input and cost_input > 0 and shares_input > 0:
            new_row = pd.DataFrame(
                [{
                    "股票": ticker_input.upper().strip(),
                    "買進成本": cost_input,
                    "股數": shares_input,
                }]
            )
            portfolio = pd.concat([portfolio, new_row], ignore_index=True)
            st.session_state["portfolio_v3"] = portfolio
            st.rerun()

    if portfolio.empty:
        st.info("尚未加入持股。")
    else:
        display_rows = []
        for _, row in portfolio.iterrows():
            ticker = str(row["股票"]).upper().strip()
            cost = float(row["買進成本"])
            shares = float(row["股數"])
            current = None
            total_score = None
            advice = "尚未分析"

            matched = next((x for x in analyses if x.ticker == ticker), None)
            if matched:
                current = matched.price
                total_score = matched.total_score
                if current > cost and total_score >= 70:
                    advice = "續抱並觀察移動停利"
                elif current < cost and total_score < 55:
                    advice = "風險升高，檢查停損"
                else:
                    advice = "續觀察，不急著加碼"
            else:
                try:
                    temp = analyze_stock(ticker)
                    current = temp.price
                    total_score = temp.total_score
                    advice = temp.action
                except Exception:
                    pass

            market_value = current * shares if current is not None else None
            pnl = (current - cost) * shares if current is not None else None
            return_pct = (current / cost - 1) * 100 if current is not None else None

            display_rows.append(
                {
                    "股票": ticker,
                    "買進成本": round(cost, 2),
                    "股數": shares,
                    "最新價": round(current, 2) if current is not None else "無資料",
                    "報酬率": f"{return_pct:.1f}%" if return_pct is not None else "無資料",
                    "損益": round(pnl, 0) if pnl is not None else "無資料",
                    "AI分數": total_score if total_score is not None else "無資料",
                    "建議": advice,
                }
            )

        portfolio_view = pd.DataFrame(display_rows)
        st.dataframe(portfolio_view, hide_index=True, use_container_width=True)

        st.download_button(
            "下載持股備份CSV",
            portfolio.to_csv(index=False).encode("utf-8-sig"),
            "my_portfolio.csv",
            "text/csv",
        )

        if st.button("清除全部持股"):
            st.session_state["portfolio_v3"] = pd.DataFrame(
                columns=["股票", "買進成本", "股數"]
            )
            st.rerun()

with tab_help:
    st.markdown("""
### 3.0 的評分架構

- 技術面：45%
- 基本面：35%
- 大盤環境：20%

### 這一版新增

- 手機卡片式首頁
- 技術、基本面、市場三項分數
- 自然語言分析摘要
- 基本面資料表
- 持股成本與報酬追蹤
- 持股CSV匯入與下載
- 依風險估算參考股數

### 重要限制

這一版的「AI摘要」是依透明規則自動產生，不是大型語言模型，也不會讀取即時新聞。  
免費行情與基本面資料可能延遲、缺漏或暫時無法取得。  
持股資料不會永久儲存在Streamlit主機，因此請下載CSV備份。  
重大財報、法說、政策、訴訟與新聞事件仍需另外查證。
""")

if errors:
    st.error("以下股票分析失敗：\n\n" + "\n".join(errors))
