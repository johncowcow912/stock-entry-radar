from __future__ import annotations

from dataclasses import dataclass

from config import BASE_WEIGHTS
from core.technical import add_indicators
from data.fundamentals import fetch_fundamentals
from data.market import download_price, market_index_for


@dataclass
class ComponentScore:
    score: int
    coverage: float
    positives: list[str]
    risks: list[str]


@dataclass
class Analysis:
    ticker: str
    name: str
    market_name: str
    price: float
    total_score: int
    data_confidence: int
    technical: ComponentScore
    fundamental: ComponentScore
    market: ComponentScore
    risk: ComponentScore
    positives: list[str]
    risks: list[str]
    data: object
    fundamentals: dict


def evaluate_technical(df) -> ComponentScore:
    latest = df.iloc[-1]
    previous = df.iloc[-2]
    points = 0
    positives, risks = [], []

    if latest["Close"] > latest["MA20"]:
        points += 18
        positives.append("股價站上20日均線")
    else:
        risks.append("股價在20日均線下方")

    if latest["Close"] > latest["MA60"]:
        points += 18
        positives.append("股價站上60日均線")
    else:
        risks.append("股價在60日均線下方")

    if latest["MA20"] > previous["MA20"]:
        points += 12
        positives.append("20日均線向上")
    else:
        risks.append("20日均線尚未轉強")

    rsi = float(latest["RSI14"])
    if 45 <= rsi <= 65:
        points += 18
        positives.append(f"RSI位於健康區間（{rsi:.1f}）")
    elif 35 <= rsi < 45:
        points += 10
        positives.append(f"RSI接近低檔（{rsi:.1f}）")
    elif 65 < rsi <= 72:
        points += 7
        risks.append(f"RSI偏高（{rsi:.1f}）")
    elif rsi > 72:
        risks.append(f"RSI過熱（{rsi:.1f}）")
    else:
        risks.append(f"RSI偏弱（{rsi:.1f}）")

    if latest["MACD"] > latest["MACD_SIGNAL"]:
        points += 14
        positives.append("MACD維持多方")
    else:
        risks.append("MACD尚未轉多")

    if latest["Volume"] > latest["VOL20"] * 1.2:
        points += 10
        positives.append("成交量明顯放大")
    elif latest["Volume"] > latest["VOL20"]:
        points += 5
        positives.append("成交量高於20日均量")
    else:
        risks.append("成交量未明顯放大")

    if latest["Close"] > latest["HIGH20_PREV"]:
        points += 10
        positives.append("突破前20日高點")
    elif latest["Close"] >= latest["MA20"] * 0.98:
        points += 6
        positives.append("股價接近20日均線支撐")
    else:
        risks.append("尚未形成突破或有效回測")

    return ComponentScore(
        score=min(100, round(points)),
        coverage=1.0,
        positives=positives,
        risks=risks,
    )


def evaluate_fundamental(values: dict) -> ComponentScore:
    points = 0.0
    available_weight = 0.0
    total_weight = 100.0
    positives, risks = [], []

    def add_metric(value, weight, evaluator):
        nonlocal points, available_weight
        if not isinstance(value, (int, float)):
            return
        available_weight += weight
        metric_points, positive, risk = evaluator(float(value), weight)
        points += metric_points
        if positive:
            positives.append(positive)
        if risk:
            risks.append(risk)

    add_metric(
        values.get("revenueGrowth"),
        25,
        lambda value, weight: (
            weight if value >= 0.15 else weight * 0.6 if value > 0 else 0,
            f"營收成長{value*100:.1f}%" if value > 0 else None,
            f"營收衰退{abs(value)*100:.1f}%" if value < 0 else None,
        ),
    )

    add_metric(
        values.get("earningsGrowth"),
        25,
        lambda value, weight: (
            weight if value >= 0.15 else weight * 0.6 if value > 0 else 0,
            f"獲利成長{value*100:.1f}%" if value > 0 else None,
            f"獲利衰退{abs(value)*100:.1f}%" if value < 0 else None,
        ),
    )

    add_metric(
        values.get("profitMargins"),
        15,
        lambda value, weight: (
            weight if value >= 0.20 else weight * 0.65 if value >= 0.08 else weight * 0.25 if value > 0 else 0,
            f"淨利率{value*100:.1f}%" if value >= 0.08 else None,
            "公司目前淨利率為負" if value < 0 else None,
        ),
    )

    add_metric(
        values.get("returnOnEquity"),
        15,
        lambda value, weight: (
            weight if value >= 0.20 else weight * 0.65 if value >= 0.10 else weight * 0.25 if value > 0 else 0,
            f"ROE {value*100:.1f}%" if value >= 0.10 else None,
            "ROE偏弱" if value <= 0 else None,
        ),
    )

    add_metric(
        values.get("debtToEquity"),
        10,
        lambda value, weight: (
            weight if value < 80 else weight * 0.5 if value < 160 else 0,
            "負債權益比相對可控" if value < 80 else None,
            "負債權益比偏高" if value >= 160 else None,
        ),
    )

    add_metric(
        values.get("freeCashflow"),
        10,
        lambda value, weight: (
            weight if value > 0 else 0,
            "自由現金流為正" if value > 0 else None,
            "自由現金流為負" if value < 0 else None,
        ),
    )

    coverage = available_weight / total_weight
    normalized_score = round(points / available_weight * 100) if available_weight else 0

    if coverage < 0.35:
        risks.append("基本面可用資料偏少，已自動降低權重")

    return ComponentScore(
        score=max(0, min(100, normalized_score)),
        coverage=coverage,
        positives=positives,
        risks=risks,
    )


def evaluate_market(ticker: str) -> ComponentScore:
    positives, risks = [], []
    points = 0

    try:
        df = add_indicators(download_price(market_index_for(ticker)))
        latest = df.iloc[-1]
        previous = df.iloc[-2]

        if latest["Close"] > latest["MA60"]:
            points += 45
            positives.append("大盤站上60日均線")
        else:
            risks.append("大盤在60日均線下方")

        if latest["Close"] > latest["MA20"]:
            points += 30
            positives.append("大盤站上20日均線")
        else:
            risks.append("大盤短線未站上20日均線")

        if latest["MA20"] > previous["MA20"]:
            points += 25
            positives.append("大盤20日均線向上")
        else:
            risks.append("大盤20日均線走勢偏弱")

        return ComponentScore(
            score=min(100, points),
            coverage=1.0,
            positives=positives,
            risks=risks,
        )
    except Exception:
        return ComponentScore(
            score=50,
            coverage=0.0,
            positives=[],
            risks=["大盤資料暫時無法取得，已自動降低權重"],
        )


def evaluate_risk(df) -> ComponentScore:
    latest = df.iloc[-1]
    positives, risks = [], []
    volatility = float(latest["VOLATILITY20"])
    atr_pct = float(latest["ATR14"] / latest["Close"] * 100)

    score = 100

    if volatility > 65:
        score -= 45
        risks.append(f"年化波動率偏高（{volatility:.1f}%）")
    elif volatility > 45:
        score -= 25
        risks.append(f"年化波動率較高（{volatility:.1f}%）")
    else:
        positives.append(f"波動率相對可控（{volatility:.1f}%）")

    if atr_pct > 6:
        score -= 30
        risks.append(f"單日波動幅度偏大（ATR {atr_pct:.1f}%）")
    elif atr_pct > 3.5:
        score -= 15
        risks.append(f"單日波動幅度較高（ATR {atr_pct:.1f}%）")
    else:
        positives.append(f"ATR風險尚可（{atr_pct:.1f}%）")

    return ComponentScore(
        score=max(0, min(100, score)),
        coverage=1.0,
        positives=positives,
        risks=risks,
    )


def dynamic_weighted_score(components: dict[str, ComponentScore]) -> tuple[int, int]:
    effective = {}
    confidence = 0.0

    for name, component in components.items():
        base = BASE_WEIGHTS[name]
        effective[name] = base * component.coverage
        confidence += base * component.coverage

    total_weight = sum(effective.values())
    if total_weight <= 0:
        return 0, 0

    score = sum(
        components[name].score * effective[name]
        for name in components
    ) / total_weight

    return round(score), round(confidence * 100)


def analyze_stock(
    ticker: str,
    name: str | None = None,
    market_name: str | None = None,
) -> Analysis:
    data = add_indicators(download_price(ticker))
    fundamentals = fetch_fundamentals(ticker)

    technical = evaluate_technical(data)
    fundamental = evaluate_fundamental(fundamentals)
    market = evaluate_market(ticker)
    risk = evaluate_risk(data)

    components = {
        "technical": technical,
        "fundamental": fundamental,
        "market": market,
        "risk": risk,
    }

    total_score, confidence = dynamic_weighted_score(components)

    positives = (
        technical.positives
        + fundamental.positives
        + market.positives
        + risk.positives
    )
    risks = (
        technical.risks
        + fundamental.risks
        + market.risks
        + risk.risks
    )

    return Analysis(
        ticker=ticker,
        name=name or ticker,
        market_name=market_name or "美股／其他",
        price=float(data.iloc[-1]["Close"]),
        total_score=total_score,
        data_confidence=confidence,
        technical=technical,
        fundamental=fundamental,
        market=market,
        risk=risk,
        positives=positives,
        risks=risks,
        data=data,
        fundamentals=fundamentals,
    )
