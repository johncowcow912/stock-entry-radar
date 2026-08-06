from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TradePlan:
    action: str
    first_entry_low: float
    first_entry_high: float
    second_entry: float
    breakout_entry: float
    stop_loss: float
    target_1: float
    target_2: float
    first_ratio: int
    second_ratio: int
    breakout_ratio: int
    reserve_ratio: int
    note: str


def build_trade_plan(analysis) -> TradePlan:
    latest = analysis.data.iloc[-1]
    price = float(latest["Close"])
    ma20 = float(latest["MA20"])
    ma60 = float(latest["MA60"])
    atr = float(latest["ATR14"])
    previous_high = float(latest["HIGH20_PREV"])
    recent_low = float(latest["LOW20"])
    rsi = float(latest["RSI14"])

    stop_loss = max(recent_low * 0.99, price - 2.2 * atr)
    stop_loss = min(stop_loss, price * 0.99)

    support = max(stop_loss * 1.025, min(ma20, price))
    first_low = max(stop_loss * 1.02, support - 0.35 * atr)
    first_high = max(first_low, min(price, support + 0.25 * atr))
    second_entry = max(stop_loss * 1.02, min(ma60, first_low - 0.75 * atr))
    breakout_entry = max(price, previous_high * 1.003)

    risk_per_share = max(price - stop_loss, atr)
    target_1 = price + 1.5 * risk_per_share
    target_2 = price + 2.5 * risk_per_share

    extension = (price / ma20 - 1) * 100 if ma20 else 0

    if analysis.total_score >= 82 and rsi <= 70 and extension <= 5:
        action = "條件偏強，可等待價格進入首批區間後分批"
        ratios = (25, 20, 20, 35)
        note = "不建議一次滿倉；首批成交後仍須遵守停損。"
    elif analysis.total_score >= 68:
        action = "條件偏多，但以回測不破或突破確認為主"
        ratios = (20, 15, 15, 50)
        note = "保留至少一半現金，避免在震盪區一次投入。"
    elif analysis.total_score >= 55:
        action = "多空混合，先列入觀察"
        ratios = (10, 10, 10, 70)
        note = "只有出現回測止穩或帶量突破時才考慮小額測試。"
    else:
        action = "條件偏弱，暫不建立新部位"
        ratios = (0, 0, 0, 100)
        note = "先等待趨勢與大盤環境改善。"

    if rsi > 72 or extension > 8:
        action = "短線偏熱，不追價；優先等待回測"
        ratios = (10, 10, 10, 70)
        note = "股價偏離20日均線較遠，追價的風險報酬不佳。"

    return TradePlan(
        action=action,
        first_entry_low=first_low,
        first_entry_high=first_high,
        second_entry=second_entry,
        breakout_entry=breakout_entry,
        stop_loss=stop_loss,
        target_1=target_1,
        target_2=target_2,
        first_ratio=ratios[0],
        second_ratio=ratios[1],
        breakout_ratio=ratios[2],
        reserve_ratio=ratios[3],
        note=note,
    )
