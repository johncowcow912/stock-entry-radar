from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from config import APP_TITLE, DEFAULT_WATCHLIST
from core.scoring import analyze_stock
from core.strategy import build_trade_plan
from core.summary import build_summary, score_label
from data.market import normalize_ticker
from data.news import (
    cnyes_search_url,
    fetch_cnyes_news,
    news_overview,
)
from ui.charts import technical_chart


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container {padding-top: 1.25rem; padding-bottom: 3rem;}
.hero-card {
    border: 1px solid rgba(128,128,128,.28);
    border-radius: 20px;
    padding: 20px;
    margin: 8px 0 16px 0;
}
.big-score {font-size: 2.5rem; font-weight: 850; line-height: 1;}
.muted {opacity: .72;}
@media (max-width: 700px) {
    .block-container {padding-left: .9rem; padding-right: .9rem;}
    .big-score {font-size: 2rem;}
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("📊 台美股 AI 投資助理 4.1")
st.caption(
    "動態權重評分、分批進場計畫、鉅亨新聞標題追蹤與專業技術圖表｜僅供研究"
)

with st.sidebar:
    st.header("⚙️ 分析設定")
    selected_market = st.selectbox(
        "輸入市場",
        ["自動判斷", "美股", "台股上市", "台股上櫃"],
    )
    watchlist = st.text_area(
        "我的自選股",
        value=st.session_state.get("watchlist_41", DEFAULT_WATCHLIST),
        height=220,
        help="每行輸入一檔。台股可輸入2330.TW，美股輸入AAPL。",
    )
    st.session_state["watchlist_41"] = watchlist

    capital = st.number_input(
        "可運用資金",
        min_value=0.0,
        value=300000.0,
        step=10000.0,
    )
    per_trade_risk = st.slider(
        "每筆最大可承受損失",
        0.5,
        3.0,
        1.0,
        0.5,
    )
    news_days = st.slider("新聞追蹤天數", 1, 14, 7)
    run = st.button(
        "🚀 更新全部分析",
        type="primary",
        use_container_width=True,
    )


def calculate_position(capital_value, risk_percent, price, stop):
    if capital_value <= 0 or price <= stop:
        return 0, 0.0
    maximum_loss = capital_value * risk_percent / 100
    shares_by_risk = math.floor(maximum_loss / (price - stop))
    shares_by_capital = math.floor(capital_value * 0.30 / price)
    shares = max(0, min(shares_by_risk, shares_by_capital))
    return shares, shares * price


if run:
    raw_tokens = [
        value.strip()
        for value in watchlist.replace(",", "\n").splitlines()
        if value.strip()
    ]

    tickers = [
        normalize_ticker(token, selected_market)
        if selected_market != "自動判斷"
        else token.upper()
        for token in raw_tokens
    ]

    analyses = []
    errors = []
    progress = st.progress(0)
    status = st.empty()

    for index, ticker in enumerate(tickers):
        status.write(f"分析中：{ticker}")
        try:
            analysis = analyze_stock(ticker)
            plan = build_trade_plan(analysis)
            analyses.append(
                {
                    "analysis": analysis,
                    "plan": plan,
                    "summary": build_summary(analysis, plan),
                }
            )
        except Exception as exc:
            errors.append(f"{ticker}: {exc}")

        progress.progress((index + 1) / max(1, len(tickers)))

    status.empty()
    st.session_state["analyses_41"] = analyses
    st.session_state["errors_41"] = errors

analyses = st.session_state.get("analyses_41", [])
errors = st.session_state.get("errors_41", [])

tab_home, tab_stock, tab_news, tab_portfolio, tab_help = st.tabs(
    ["🏠 首頁", "🔎 個股分析", "📰 鉅亨新聞", "💼 持股", "📘 說明"]
)

with tab_home:
    if not analyses:
        st.info("請在左側輸入自選股，再按「更新全部分析」。")
    else:
        ranked = sorted(
            analyses,
            key=lambda item: item["analysis"].total_score,
            reverse=True,
        )
        top = ranked[0]
        analysis = top["analysis"]
        plan = top["plan"]

        st.subheader("今日最佳觀察標的")
        st.markdown(
            f"""
<div class="hero-card">
<div class="muted">{score_label(analysis.total_score)}</div>
<div style="font-size:1.55rem;font-weight:800;">{analysis.ticker}</div>
<div class="big-score">{analysis.total_score} 分</div>
<div style="margin-top:8px;">{plan.action}</div>
<div class="muted" style="margin-top:8px;">
最新價 {analysis.price:,.2f}｜
資料完整度 {analysis.data_confidence}%｜
首批區間 {plan.first_entry_low:,.2f}～{plan.first_entry_high:,.2f}
</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.info(top["summary"])

        st.subheader("自選股排行榜")
        table = pd.DataFrame(
            [
                {
                    "排名": index + 1,
                    "股票": item["analysis"].ticker,
                    "綜合分數": item["analysis"].total_score,
                    "資料完整度": f'{item["analysis"].data_confidence}%',
                    "技術面": item["analysis"].technical.score,
                    "基本面": (
                        item["analysis"].fundamental.score
                        if item["analysis"].fundamental.coverage > 0
                        else "資料不足"
                    ),
                    "大盤": item["analysis"].market.score,
                    "風險品質": item["analysis"].risk.score,
                    "策略": item["plan"].action,
                }
                for index, item in enumerate(ranked)
            ]
        )
        st.dataframe(table, hide_index=True, use_container_width=True)

        st.caption(
            "基本面資料缺漏時，4.1會降低該項權重並重新正規化，不再直接把缺資料視為零分。"
        )

with tab_stock:
    if not analyses:
        st.info("請先完成一次分析。")
    else:
        selected = st.selectbox(
            "選擇股票",
            [item["analysis"].ticker for item in analyses],
        )
        item = next(
            value
            for value in analyses
            if value["analysis"].ticker == selected
        )
        analysis = item["analysis"]
        plan = item["plan"]

        st.subheader(f"{analysis.ticker}｜{score_label(analysis.total_score)}")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("綜合分數", f"{analysis.total_score}/100")
        c2.metric("技術面", analysis.technical.score)
        c3.metric(
            "基本面",
            analysis.fundamental.score
            if analysis.fundamental.coverage > 0
            else "資料不足",
        )
        c4.metric("市場", analysis.market.score)
        c5.metric("資料完整度", f"{analysis.data_confidence}%")

        st.markdown("### 自動判讀摘要")
        st.info(item["summary"])

        st.markdown("### 分批交易計畫")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "第一批區間",
            f"{plan.first_entry_low:,.2f}～{plan.first_entry_high:,.2f}",
            f"{plan.first_ratio}%",
        )
        p2.metric(
            "第二批參考",
            f"{plan.second_entry:,.2f}",
            f"{plan.second_ratio}%",
        )
        p3.metric(
            "突破加碼",
            f"{plan.breakout_entry:,.2f}",
            f"{plan.breakout_ratio}%",
        )
        p4.metric(
            "停損參考",
            f"{plan.stop_loss:,.2f}",
        )

        st.write(
            f"第一目標：**{plan.target_1:,.2f}**　"
            f"第二目標：**{plan.target_2:,.2f}**　"
            f"保留現金：**{plan.reserve_ratio}%**"
        )
        st.caption(plan.note)

        shares, position_value = calculate_position(
            capital,
            per_trade_risk,
            analysis.price,
            plan.stop_loss,
        )
        st.write(
            f"依資金 **{capital:,.0f}**、每筆風險 **{per_trade_risk:.1f}%**，"
            f"參考上限約 **{shares:,}股／{position_value:,.0f}**。"
        )

        if analysis.positives:
            st.success("有利條件：" + "、".join(analysis.positives[:8]))
        if analysis.risks:
            st.warning("風險提醒：" + "、".join(analysis.risks[:8]))

        st.plotly_chart(
            technical_chart(analysis.data, analysis.ticker),
            use_container_width=True,
        )

with tab_news:
    if not analyses:
        st.info("請先完成一次分析。")
    else:
        selected_news_ticker = st.selectbox(
            "新聞追蹤股票",
            [item["analysis"].ticker for item in analyses],
            key="news_ticker",
        )

        st.caption(
            "此功能只分析鉅亨網文章標題、時間、分類與來源，不擷取或重製新聞全文；情緒判讀屬自動推論。"
        )

        try:
            news = fetch_cnyes_news(
                selected_news_ticker,
                days=news_days,
                limit=8,
            )
            overview = news_overview(news)

            n1, n2, n3, n4 = st.columns(4)
            n1.metric(
                "標題情緒分數",
                overview["score"] if overview["score"] is not None else "無資料",
            )
            n2.metric("偏利多", overview["positive"])
            n3.metric("偏利空", overview["negative"])
            n4.metric("中性", overview["neutral"])

            st.write(f"**整體判讀：{overview['label']}**")
            st.caption("新聞情緒目前不納入核心進場分數，避免僅憑標題造成過度判斷。")

            if not news:
                st.warning("近期香港沒有找到符合的鉅亨新聞。")
            else:
                for row in news:
                    icon = (
                        "🟢"
                        if row["sentiment"] == "偏利多"
                        else "🔴"
                        if row["sentiment"] == "偏利空"
                        else "⚪"
                    )
                    st.markdown(
                        f"#### {icon} {row['title']}"
                    )
                    st.write(
                        f"{row['published']}｜{row['category']}｜"
                        f"{row['signature']}｜{row['evidence_class']}｜"
                        f"**{row['sentiment']}**"
                    )
                    if row["matched_words"]:
                        st.caption(
                            "標題觸發詞：" + "、".join(row["matched_words"])
                        )
                    st.link_button(
                        "閱讀鉅亨網原文",
                        row["url"],
                    )
                    st.divider()

        except Exception as exc:
            st.warning(
                f"鉅亨新聞暫時無法取得：{exc}"
            )
            st.link_button(
                "改到鉅亨網搜尋",
                cnyes_search_url(selected_news_ticker),
            )

with tab_portfolio:
    st.subheader("💼 持股追蹤")
    st.caption("持股只保存在目前工作階段；請使用CSV下載備份。")

    uploaded = st.file_uploader("上傳持股CSV", type=["csv"])
    if uploaded is not None:
        try:
            st.session_state["portfolio_41"] = pd.read_csv(uploaded)
        except Exception:
            st.error("CSV格式無法讀取。")

    portfolio = st.session_state.get(
        "portfolio_41",
        pd.DataFrame(columns=["股票", "買進成本", "股數"]),
    )

    with st.form("portfolio_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        ticker_value = c1.text_input("股票代碼")
        cost_value = c2.number_input("買進成本", min_value=0.0)
        shares_value = c3.number_input("股數", min_value=0.0)
        submitted = st.form_submit_button("加入持股")

        if submitted and ticker_value and cost_value > 0 and shares_value > 0:
            new_row = pd.DataFrame(
                [{
                    "股票": ticker_value.upper().strip(),
                    "買進成本": cost_value,
                    "股數": shares_value,
                }]
            )
            portfolio = pd.concat([portfolio, new_row], ignore_index=True)
            st.session_state["portfolio_41"] = portfolio
            st.rerun()

    if portfolio.empty:
        st.info("尚未加入持股。")
    else:
        output = []
        for _, row in portfolio.iterrows():
            ticker = str(row["股票"]).upper().strip()
            cost = float(row["買進成本"])
            shares = float(row["股數"])
            matched = next(
                (
                    item
                    for item in analyses
                    if item["analysis"].ticker == ticker
                ),
                None,
            )

            if matched:
                current = matched["analysis"].price
                score = matched["analysis"].total_score
                pnl_percent = (current / cost - 1) * 100
                if pnl_percent > 0 and score >= 68:
                    advice = "續抱並逐步提高停利"
                elif pnl_percent < 0 and score < 55:
                    advice = "風險升高，檢查原訂停損"
                else:
                    advice = "續觀察，不急著加碼"
            else:
                current = None
                score = None
                pnl_percent = None
                advice = "請先把此股票加入左側自選股"

            output.append(
                {
                    "股票": ticker,
                    "買進成本": round(cost, 2),
                    "股數": shares,
                    "最新價": round(current, 2) if current is not None else "無資料",
                    "報酬率": (
                        f"{pnl_percent:.1f}%"
                        if pnl_percent is not None
                        else "無資料"
                    ),
                    "綜合分數": score if score is not None else "無資料",
                    "判讀": advice,
                }
            )

        st.dataframe(
            pd.DataFrame(output),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "下載持股CSV",
            portfolio.to_csv(index=False).encode("utf-8-sig"),
            "my_portfolio_4_1.csv",
            "text/csv",
        )

with tab_help:
    st.markdown(
        """
### 4.1 的核心改進

1. **動態權重**  
   基本面或大盤資料缺漏時，系統會降低該項權重，再重新計算總分，不會把缺資料直接當成零分。

2. **可執行的分批計畫**  
   顯示第一批區間、第二批參考、突破加碼、停損與兩段目標價。

3. **鉅亨新聞追蹤**  
   僅讀取標題、時間、來源、分類與文章連結，使用關鍵詞做標題情緒判讀，不擷取全文。

4. **專業圖表**  
   提供K線、成交量、RSI與MACD，可縮放查看。

### 分數不是勝率

綜合分數只代表目前條件符合程度，不能解讀為上漲機率。  
「資料完整度」代表有多少評分資料成功取得，也不是模型信心或獲利機率。

### 風險提醒

免費行情、基本面及新聞資料可能延遲、缺漏或暫時中斷。  
新聞標題可能帶有媒體語氣，標題情緒不能取代閱讀原文。  
所有價格區間都是研究參考，實際交易仍應考量稅費、滑價與個人風險。
"""
    )

if errors:
    st.error("以下股票分析失敗：\n\n" + "\n".join(errors))
