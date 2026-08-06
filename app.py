from __future__ import annotations

import math
import re
from io import BytesIO

import pandas as pd
import streamlit as st

from config import (
    APP_TITLE,
    DEFAULT_WATCHLIST,
    TAIWAN_RADAR_UNIVERSE,
    US_RADAR_UNIVERSE,
)
from core.scoring import analyze_stock
from core.strategy import build_trade_plan
from core.summary import build_summary, score_label
from data.market import resolve_stock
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

st.title("📊 台美股 AI 投資助理 4.1.5")
st.caption(
    "動態權重評分、分批進場計畫、鉅亨新聞標題追蹤與專業技術圖表｜僅供研究"
)

with st.sidebar:
    st.header("⚙️ 分析設定")
    st.info("可直接輸入股票名稱或代號；系統會自動轉換並判斷市場。")
    watchlist = st.text_area(
        "我的自選股",
        value=st.session_state.get("watchlist_41", DEFAULT_WATCHLIST),
        height=220,
        help="例如：台積電、2330、群創、主動野村台灣50、輝達、NVDA。",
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

    st.divider()
    st.subheader("📡 機會雷達")
    radar_market = st.selectbox(
        "掃描市場",
        ["台股＋美股", "台股", "美股"],
    )
    radar_threshold = st.slider(
        "最低候選分數",
        60,
        90,
        72,
        1,
        help="只顯示達到此分數的非自選股候選。",
    )
    radar_limit = st.slider(
        "最多顯示幾檔",
        3,
        15,
        8,
    )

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


PORTFOLIO_COLUMN_ALIASES = {
    "ticker": [
        "股票", "股票代碼", "股票代號", "證券代碼", "證券代號",
        "商品代碼", "商品代號", "標的代碼", "標的代號",
        "代碼", "代號", "symbol", "ticker",
    ],
    "unit_cost": [
        "買進成本", "平均成本", "成本均價", "成本價", "持有成本",
        "單位成本", "成交均價", "平均買價", "avgcost", "averagecost",
    ],
    "total_cost": [
        "成本金額", "總成本", "投資成本", "持有成本金額",
        "costamount", "totalcost",
    ],
    "shares": [
        "股數", "持有股數", "庫存股數", "庫存數量", "持有數量",
        "剩餘股數", "可用股數", "數量", "quantity", "shares", "qty",
    ],
}


def normalize_header(value) -> str:
    text = str(value).replace("\ufeff", "").strip().lower()
    return re.sub(r"[\s_\-－—（）()\[\]【】/:：]+", "", text)


def find_portfolio_column(columns, aliases):
    normalized_columns = {
        column: normalize_header(column)
        for column in columns
    }
    normalized_aliases = [normalize_header(alias) for alias in aliases]

    for column, normalized in normalized_columns.items():
        if normalized in normalized_aliases:
            return column

    for alias in normalized_aliases:
        if len(alias) < 2:
            continue
        for column, normalized in normalized_columns.items():
            if alias in normalized or normalized in alias:
                return column

    return None


def parse_number(value):
    if pd.isna(value):
        return None

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "-", "--"}:
        return None

    negative = text.startswith("(") and text.endswith(")")
    text = (
        text.replace(",", "")
        .replace("元", "")
        .replace("$", "")
        .replace("NTD", "")
        .replace("USD", "")
        .replace("%", "")
        .replace("(", "")
        .replace(")", "")
    )

    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None

    number = float(match.group())
    return -abs(number) if negative else number


def clean_ticker(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).upper().strip()
    text = text.replace('="', "").replace('"', "").replace("'", "")

    taiwan_code = re.search(r"(?<!\d)(\d{4,6}[A-Z]?)(?![A-Z0-9])", text)
    if taiwan_code:
        return taiwan_code.group(1)

    us_symbol = re.search(r"(?<![A-Z])([A-Z]{1,6})(?![A-Z])", text)
    if us_symbol:
        return us_symbol.group(1)

    return re.sub(r"\s+", "", text)


def normalize_security_name(value) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip().upper()
    text = text.replace("臺", "台")
    return re.sub(
        r"[\s_\-－—（）()【】\[\]股份有限公司]+",
        "",
        text,
    )


def stock_label(analysis) -> str:
    if analysis.name and analysis.name != analysis.ticker:
        return f"{analysis.name}（{analysis.ticker}）"
    return analysis.ticker


def match_canonical_ticker(raw_ticker: str, analyses):
    raw_text = "" if pd.isna(raw_ticker) else str(raw_ticker).strip()
    cleaned = clean_ticker(raw_text)
    cleaned_base = cleaned.split(".")[0]
    normalized_name = normalize_security_name(raw_text)

    for item in analyses:
        analysis = item["analysis"]
        canonical = analysis.ticker.upper()
        canonical_base = canonical.split(".")[0]
        analysis_name = normalize_security_name(analysis.name)

        if cleaned == canonical or cleaned_base == canonical_base:
            return canonical

        if normalized_name and analysis_name:
            if normalized_name == analysis_name:
                return canonical

    try:
        return resolve_stock(raw_text).ticker
    except Exception:
        return cleaned or raw_text


def standardize_portfolio_frame(frame: pd.DataFrame, analyses):
    if frame is None or frame.empty:
        return (
            pd.DataFrame(columns=["股票", "買進成本", "股數"]),
            {},
            None,
        )

    ticker_column = find_portfolio_column(
        frame.columns,
        PORTFOLIO_COLUMN_ALIASES["ticker"],
    )
    unit_cost_column = find_portfolio_column(
        frame.columns,
        PORTFOLIO_COLUMN_ALIASES["unit_cost"],
    )
    total_cost_column = find_portfolio_column(
        frame.columns,
        PORTFOLIO_COLUMN_ALIASES["total_cost"],
    )
    shares_column = find_portfolio_column(
        frame.columns,
        PORTFOLIO_COLUMN_ALIASES["shares"],
    )

    mapping = {
        "股票": ticker_column,
        "買進成本": unit_cost_column or total_cost_column,
        "股數": shares_column,
    }

    if not ticker_column or not shares_column or not (unit_cost_column or total_cost_column):
        missing = [
            label
            for label, column in mapping.items()
            if column is None
        ]
        return None, mapping, "無法辨識必要欄位：" + "、".join(missing)

    rows = []
    for _, row in frame.iterrows():
        ticker = match_canonical_ticker(row.get(ticker_column), analyses)
        shares = parse_number(row.get(shares_column))

        if unit_cost_column:
            cost = parse_number(row.get(unit_cost_column))
        else:
            total_cost = parse_number(row.get(total_cost_column))
            cost = (
                total_cost / shares
                if total_cost is not None and shares not in (None, 0)
                else None
            )

        if not ticker or cost is None or shares is None:
            continue
        if cost <= 0 or shares <= 0:
            continue

        rows.append(
            {
                "股票": ticker,
                "買進成本": float(cost),
                "股數": float(shares),
            }
        )

    if not rows:
        return None, mapping, "找到欄位，但沒有可用的持股資料列。"

    standardized = pd.DataFrame(rows)
    standardized = (
        standardized.groupby("股票", as_index=False)
        .apply(
            lambda group: pd.Series(
                {
                    "買進成本": (
                        (group["買進成本"] * group["股數"]).sum()
                        / group["股數"].sum()
                    ),
                    "股數": group["股數"].sum(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    if "level_0" in standardized.columns:
        standardized = standardized.drop(columns=["level_0"])

    return standardized[["股票", "買進成本", "股數"]], mapping, None


def read_portfolio_csv(file_bytes: bytes, analyses):
    best_frame = None
    best_mapping = {}
    best_score = -1
    last_columns = []

    for encoding in ["utf-8-sig", "utf-8", "cp950", "big5"]:
        for header_row in range(0, 12):
            try:
                candidate = pd.read_csv(
                    BytesIO(file_bytes),
                    encoding=encoding,
                    header=header_row,
                    sep=None,
                    engine="python",
                    on_bad_lines="skip",
                )
            except Exception:
                continue

            candidate = candidate.dropna(axis=1, how="all")
            if candidate.empty:
                continue

            last_columns = [str(column) for column in candidate.columns]
            standardized, mapping, error = standardize_portfolio_frame(
                candidate,
                analyses,
            )
            score = sum(column is not None for column in mapping.values())

            if score > best_score:
                best_score = score
                best_frame = standardized
                best_mapping = mapping

            if error is None and standardized is not None:
                return standardized, mapping, None, last_columns

    return (
        best_frame,
        best_mapping,
        "券商CSV欄位無法自動對應，請查看偵測到的欄位名稱。",
        last_columns,
    )



def get_or_analyze_portfolio_stock(raw_value, analyses):
    """Resolve a portfolio name/code and analyze it even if it is not in the sidebar watchlist."""
    identity = resolve_stock(str(raw_value))

    matched = next(
        (
            item
            for item in analyses
            if item["analysis"].ticker == identity.ticker
        ),
        None,
    )
    if matched:
        return identity, matched, None

    cache = st.session_state.setdefault("portfolio_analysis_cache_414", {})
    if identity.ticker in cache:
        return identity, cache[identity.ticker], None

    try:
        analysis = analyze_stock(
            identity.ticker,
            name=identity.name,
            market_name=identity.market,
        )
        plan = build_trade_plan(analysis)
        item = {
            "analysis": analysis,
            "plan": plan,
            "summary": build_summary(analysis, plan),
        }
        cache[identity.ticker] = item
        st.session_state["portfolio_analysis_cache_414"] = cache
        return identity, item, None
    except Exception as exc:
        return identity, None, str(exc)



def current_excluded_tickers(analyses, portfolio_frame):
    excluded = {
        item["analysis"].ticker
        for item in analyses
    }

    if portfolio_frame is not None and not portfolio_frame.empty:
        for raw_value in portfolio_frame.get("股票", []):
            try:
                excluded.add(resolve_stock(str(raw_value)).ticker)
            except Exception:
                continue

    return excluded


def build_radar_universe(selected_market: str) -> list[str]:
    if selected_market == "台股":
        return list(TAIWAN_RADAR_UNIVERSE)
    if selected_market == "美股":
        return list(US_RADAR_UNIVERSE)
    return list(TAIWAN_RADAR_UNIVERSE) + list(US_RADAR_UNIVERSE)


def run_opportunity_radar(
    selected_market: str,
    minimum_score: int,
    maximum_results: int,
    analyses,
    portfolio_frame,
):
    excluded = current_excluded_tickers(
        analyses,
        portfolio_frame,
    )
    candidates = []
    errors = []

    universe = build_radar_universe(selected_market)
    progress = st.progress(0)
    status = st.empty()

    for index, raw_value in enumerate(universe):
        try:
            identity = resolve_stock(raw_value)

            if identity.ticker in excluded:
                continue

            status.write(
                f"機會雷達掃描中：{identity.name}（{identity.ticker}）"
            )

            analysis = analyze_stock(
                identity.ticker,
                name=identity.name,
                market_name=identity.market,
            )
            plan = build_trade_plan(analysis)

            # 只有分數達標，且交易計畫允許首批布局時才列入。
            if (
                analysis.total_score >= minimum_score
                and plan.first_ratio > 0
            ):
                candidates.append(
                    {
                        "analysis": analysis,
                        "plan": plan,
                        "summary": build_summary(analysis, plan),
                    }
                )
        except Exception as exc:
            errors.append(f"{raw_value}: {exc}")
        finally:
            progress.progress(
                (index + 1) / max(1, len(universe))
            )

    status.empty()

    candidates.sort(
        key=lambda item: (
            item["analysis"].total_score,
            item["analysis"].data_confidence,
        ),
        reverse=True,
    )

    return candidates[:maximum_results], errors


if run:
    raw_tokens = [
        value.strip()
        for value in watchlist.replace(",", "\n").splitlines()
        if value.strip()
    ]

    identities = []
    resolve_errors = []

    for token in raw_tokens:
        try:
            identities.append(resolve_stock(token))
        except Exception as exc:
            resolve_errors.append(f"{token}: {exc}")

    analyses = []
    errors = list(resolve_errors)
    progress = st.progress(0)
    status = st.empty()

    for index, identity in enumerate(identities):
        status.write(
            f"分析中：{identity.name}（{identity.ticker}）"
        )
        try:
            analysis = analyze_stock(
                identity.ticker,
                name=identity.name,
                market_name=identity.market,
            )
            plan = build_trade_plan(analysis)
            analyses.append(
                {
                    "analysis": analysis,
                    "plan": plan,
                    "summary": build_summary(analysis, plan),
                }
            )
        except Exception as exc:
            errors.append(f"{identity.raw}: {exc}")

        progress.progress((index + 1) / max(1, len(identities)))

    status.empty()
    st.session_state["analyses_41"] = analyses
    st.session_state["errors_41"] = errors

analyses = st.session_state.get("analyses_41", [])
errors = st.session_state.get("errors_41", [])

tab_home, tab_radar, tab_stock, tab_news, tab_portfolio, tab_help = st.tabs(
    [
        "🏠 首頁",
        "📡 機會雷達",
        "🔎 個股分析",
        "📰 鉅亨新聞",
        "💼 持股",
        "📘 說明",
    ]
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
<div style="font-size:1.55rem;font-weight:800;">{analysis.name}</div>
<div class="muted">{analysis.ticker}｜{analysis.market_name}</div>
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
                    "股票名稱": item["analysis"].name,
                    "代號": item["analysis"].ticker,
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


with tab_radar:
    st.subheader("📡 非自選股機會雷達")
    st.caption(
        "從內建台美股候選池中，排除目前自選股與持股，再篩選符合分數及分批策略門檻的標的。"
    )

    st.warning(
        "這裡顯示的是條件候選，不是保證買進建議。請仍查看個股風險、財報與新聞原文。"
    )

    portfolio_for_radar = st.session_state.get(
        "portfolio_41",
        pd.DataFrame(columns=["股票", "買進成本", "股數"]),
    )

    if st.button(
        "🔎 開始掃描非自選股",
        type="primary",
        use_container_width=True,
        key="run_radar_button",
    ):
        radar_results, radar_errors = run_opportunity_radar(
            selected_market=radar_market,
            minimum_score=radar_threshold,
            maximum_results=radar_limit,
            analyses=analyses,
            portfolio_frame=portfolio_for_radar,
        )
        st.session_state["radar_results_415"] = radar_results
        st.session_state["radar_errors_415"] = radar_errors

    radar_results = st.session_state.get(
        "radar_results_415",
        [],
    )
    radar_errors = st.session_state.get(
        "radar_errors_415",
        [],
    )

    if not radar_results:
        st.info(
            "尚未掃描，或目前沒有股票達到你設定的候選門檻。"
        )
    else:
        radar_table = pd.DataFrame(
            [
                {
                    "排名": index + 1,
                    "股票名稱": item["analysis"].name,
                    "代號": item["analysis"].ticker,
                    "市場": item["analysis"].market_name,
                    "綜合分數": item["analysis"].total_score,
                    "資料完整度": f'{item["analysis"].data_confidence}%',
                    "最新價": round(item["analysis"].price, 2),
                    "首批區間": (
                        f'{item["plan"].first_entry_low:.2f}'
                        f'～{item["plan"].first_entry_high:.2f}'
                    ),
                    "首批比例": f'{item["plan"].first_ratio}%',
                    "停損參考": round(
                        item["plan"].stop_loss,
                        2,
                    ),
                    "策略": item["plan"].action,
                }
                for index, item in enumerate(radar_results)
            ]
        )

        st.dataframe(
            radar_table,
            hide_index=True,
            use_container_width=True,
        )

        for index, item in enumerate(radar_results):
            analysis = item["analysis"]
            plan = item["plan"]

            with st.expander(
                f"{index + 1}. {analysis.name}（{analysis.ticker}）"
                f"｜{analysis.total_score}分"
            ):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "綜合分數",
                    f"{analysis.total_score}/100",
                )
                c2.metric(
                    "最新價",
                    f"{analysis.price:,.2f}",
                )
                c3.metric(
                    "首批區間",
                    f"{plan.first_entry_low:,.2f}"
                    f"～{plan.first_entry_high:,.2f}",
                    f"{plan.first_ratio}%",
                )
                c4.metric(
                    "停損參考",
                    f"{plan.stop_loss:,.2f}",
                )

                st.info(item["summary"])

                if analysis.positives:
                    st.success(
                        "有利條件："
                        + "、".join(analysis.positives[:6])
                    )
                if analysis.risks:
                    st.warning(
                        "風險提醒："
                        + "、".join(analysis.risks[:6])
                    )

                if st.button(
                    f"加入自選股：{analysis.name}",
                    key=f"add_radar_{analysis.ticker}",
                ):
                    current_lines = [
                        line.strip()
                        for line in st.session_state.get(
                            "watchlist_41",
                            "",
                        ).splitlines()
                        if line.strip()
                    ]
                    normalized_existing = {
                        normalize_security_name(line)
                        for line in current_lines
                    }
                    normalized_name = normalize_security_name(
                        analysis.name
                    )

                    if normalized_name not in normalized_existing:
                        current_lines.append(analysis.name)
                        st.session_state["watchlist_41"] = (
                            "\n".join(current_lines)
                        )
                        st.success(
                            f"{analysis.name}已加入左側自選股。"
                        )
                    else:
                        st.info("這檔股票已在自選股中。")

        st.download_button(
            "下載機會雷達候選CSV",
            radar_table.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "opportunity_radar_4_1_5.csv",
            "text/csv",
        )

    if radar_errors:
        with st.expander("掃描時未取得資料的股票"):
            for message in radar_errors:
                st.write("• " + message)

with tab_stock:
    if not analyses:
        st.info("請先完成一次分析。")
    else:
        stock_options = {
            item["analysis"].ticker: stock_label(item["analysis"])
            for item in analyses
        }
        selected = st.selectbox(
            "選擇股票",
            list(stock_options.keys()),
            format_func=lambda value: stock_options[value],
        )
        item = next(
            value
            for value in analyses
            if value["analysis"].ticker == selected
        )
        analysis = item["analysis"]
        plan = item["plan"]

        st.subheader(
            f"{analysis.name}（{analysis.ticker}）｜"
            f"{score_label(analysis.total_score)}"
        )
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
            technical_chart(
                analysis.data,
                f"{analysis.name}（{analysis.ticker}）",
            ),
            use_container_width=True,
        )

with tab_news:
    if not analyses:
        st.info("請先完成一次分析。")
    else:
        news_options = {
            item["analysis"].ticker: stock_label(item["analysis"])
            for item in analyses
        }
        selected_news_ticker = st.selectbox(
            "新聞追蹤股票",
            list(news_options.keys()),
            format_func=lambda value: news_options[value],
            key="news_ticker",
        )
        selected_news_analysis = next(
            item["analysis"]
            for item in analyses
            if item["analysis"].ticker == selected_news_ticker
        )

        st.caption(
            "此功能只分析鉅亨網文章標題、時間、分類與來源，不擷取或重製新聞全文；情緒判讀屬自動推論。"
        )

        try:
            news = fetch_cnyes_news(
                selected_news_ticker,
                days=news_days,
                limit=8,
                display_name=selected_news_analysis.name,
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
                cnyes_search_url(
                    selected_news_ticker,
                    selected_news_analysis.name,
                ),
            )

with tab_portfolio:
    st.subheader("💼 持股追蹤")
    st.caption(
        "上傳券商CSV後，持股會自動辨識名稱與代號，並直接抓取行情及分析，不必逐檔加入左側自選股。"
    )

    uploaded = st.file_uploader(
        "上傳持股CSV",
        type=["csv"],
        help="支援 UTF-8、Big5、CP950，並會自動嘗試前12列作為標題列。",
    )

    if uploaded is not None:
        try:
            standardized, mapping, import_error, detected_columns = read_portfolio_csv(
                uploaded.getvalue(),
                analyses,
            )

            if import_error is None and standardized is not None:
                st.session_state["portfolio_41"] = standardized
                mapped_text = "、".join(
                    f"{target}←{source}"
                    for target, source in mapping.items()
                    if source is not None
                )
                st.success(f"持股CSV匯入成功：{mapped_text}")
            else:
                st.warning(import_error or "持股CSV無法匯入。")
                if mapping:
                    st.write(
                        "目前辨識結果：",
                        {
                            target: source or "未辨識"
                            for target, source in mapping.items()
                        },
                    )
                if detected_columns:
                    st.caption(
                        "偵測到的欄位：" + "、".join(detected_columns[:30])
                    )
                st.info(
                    "仍可使用下方表單手動加入持股；程式不會因CSV格式不同而中斷。"
                )
        except Exception as exc:
            st.warning(f"CSV格式無法讀取：{exc}")

    portfolio_state = st.session_state.get(
        "portfolio_41",
        pd.DataFrame(columns=["股票", "買進成本", "股數"]),
    )

    portfolio, _, state_error = standardize_portfolio_frame(
        portfolio_state,
        analyses,
    )
    if state_error:
        portfolio = pd.DataFrame(columns=["股票", "買進成本", "股數"])
        st.session_state["portfolio_41"] = portfolio

    with st.form("portfolio_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        ticker_value = c1.text_input("股票名稱或代號")
        cost_value = c2.number_input("買進成本", min_value=0.0)
        shares_value = c3.number_input("股數", min_value=0.0)
        submitted = st.form_submit_button("加入持股")

        if submitted and ticker_value and cost_value > 0 and shares_value > 0:
            canonical_ticker = match_canonical_ticker(ticker_value, analyses)
            new_row = pd.DataFrame(
                [{
                    "股票": canonical_ticker,
                    "買進成本": cost_value,
                    "股數": shares_value,
                }]
            )
            combined = pd.concat([portfolio, new_row], ignore_index=True)
            portfolio, _, _ = standardize_portfolio_frame(
                combined,
                analyses,
            )
            st.session_state["portfolio_41"] = portfolio
            st.rerun()

    if portfolio.empty:
        st.info("尚未加入可辨識的持股。")
    else:
        if st.button("同步全部持股到左側自選股"):
            existing = [
                value.strip()
                for value in st.session_state.get("watchlist_41", "").splitlines()
                if value.strip()
            ]
            additions = []
            for raw_value in portfolio["股票"].tolist():
                try:
                    identity = resolve_stock(str(raw_value))
                    additions.append(identity.name)
                except Exception:
                    additions.append(str(raw_value))

            merged = []
            seen = set()
            for value in existing + additions:
                key = normalize_security_name(value)
                if key and key not in seen:
                    seen.add(key)
                    merged.append(value)

            st.session_state["watchlist_41"] = "\n".join(merged)
            st.success("持股已同步到左側自選股；按下『更新全部分析』即可納入首頁排行榜。")

        output = []
        analysis_errors = []
        progress = st.progress(0)
        status = st.empty()

        total_holdings = len(portfolio)
        for index, (_, row) in enumerate(portfolio.iterrows()):
            raw_stock = row.get("股票")
            status.write(f"正在更新持股行情：{raw_stock}")

            try:
                cost = parse_number(row.get("買進成本"))
                shares = parse_number(row.get("股數"))

                if cost is None or shares is None or cost <= 0 or shares <= 0:
                    analysis_errors.append(f"{raw_stock}：成本或股數無效")
                    continue

                identity, matched, analysis_error = get_or_analyze_portfolio_stock(
                    raw_stock,
                    analyses,
                )

                ticker = identity.ticker
                display_name = identity.name

                if matched:
                    current = matched["analysis"].price
                    score = matched["analysis"].total_score
                    pnl_percent = (current / cost - 1) * 100
                    pnl_amount = (current - cost) * shares
                    plan = matched["plan"]

                    if pnl_percent > 0 and score >= 68:
                        advice = "續抱，並依停利計畫逐步保護獲利"
                    elif pnl_percent < 0 and score < 55:
                        advice = "風險升高，請檢查原訂停損"
                    elif score >= 68:
                        advice = "趨勢尚可，續觀察但不急著加碼"
                    else:
                        advice = "條件普通，先控制部位"

                    stop_reference = round(plan.stop_loss, 2)
                else:
                    current = None
                    score = None
                    pnl_percent = None
                    pnl_amount = None
                    stop_reference = "無資料"
                    advice = (
                        f"行情分析失敗：{analysis_error}"
                        if analysis_error
                        else "暫時無法取得行情"
                    )
                    analysis_errors.append(f"{display_name}（{ticker}）：{advice}")

                output.append(
                    {
                        "股票名稱": display_name,
                        "代號": ticker,
                        "買進成本": round(cost, 2),
                        "股數": shares,
                        "最新價": (
                            round(current, 2)
                            if current is not None
                            else "無資料"
                        ),
                        "報酬率": (
                            f"{pnl_percent:.1f}%"
                            if pnl_percent is not None
                            else "無資料"
                        ),
                        "未實現損益": (
                            round(pnl_amount, 0)
                            if pnl_amount is not None
                            else "無資料"
                        ),
                        "綜合分數": (
                            score
                            if score is not None
                            else "無資料"
                        ),
                        "停損參考": stop_reference,
                        "判讀": advice,
                    }
                )
            except Exception as exc:
                analysis_errors.append(f"{raw_stock}：{exc}")
            finally:
                progress.progress((index + 1) / max(1, total_holdings))

        status.empty()

        if output:
            portfolio_output = pd.DataFrame(output)
            st.dataframe(
                portfolio_output,
                hide_index=True,
                use_container_width=True,
            )

            valid_pnl = pd.to_numeric(
                portfolio_output["未實現損益"],
                errors="coerce",
            ).dropna()
            if not valid_pnl.empty:
                m1, m2, m3 = st.columns(3)
                m1.metric("持股檔數", len(portfolio_output))
                m2.metric("合計未實現損益", f"{valid_pnl.sum():,.0f}")
                m3.metric(
                    "有行情資料",
                    f"{portfolio_output['最新價'].ne('無資料').sum()}/{len(portfolio_output)}",
                )

            st.download_button(
                "下載標準格式持股CSV",
                portfolio.to_csv(index=False).encode("utf-8-sig"),
                "my_portfolio_4_1_4.csv",
                "text/csv",
            )
        else:
            st.warning("持股資料列存在，但沒有可供計算的有效內容。")

        if analysis_errors:
            with st.expander("部分持股的資料取得狀況"):
                for message in analysis_errors:
                    st.write("• " + message)

        if st.button("清除全部持股"):
            st.session_state["portfolio_41"] = pd.DataFrame(
                columns=["股票", "買進成本", "股數"]
            )
            st.session_state["portfolio_analysis_cache_414"] = {}
            st.rerun()

with tab_help:
    st.markdown(
        """
### 4.1.5 的核心改進

0. **非自選股機會雷達**  
   從內建台美股候選池中排除自選股與持股，再找出達到分數及分批布局條件的候選標的，可一鍵加入自選股。

### 4.1.4 的核心改進

0. **持股自動分析**  
   券商CSV匯入後，每一檔持股都會自動辨識名稱與市場、抓取最新價、計算報酬率及綜合分數，不必先加入左側自選股。

### 4.1.3 的核心改進

0. **名稱與代號雙向辨識**  
   可輸入「台積電」「群創」「主動野村台灣50」「蘋果」「輝達」或股票代號。完整名稱會直接轉換；部分名稱只有一個結果時會自動選取，多個結果時會列出候選。

### 4.1.2 的核心改進

0. **代號自動辨識與中文名稱**  
   台股只輸入代號，系統會從證交所與櫃買中心名冊自動判斷上市／上櫃，並顯示證券名稱。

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
