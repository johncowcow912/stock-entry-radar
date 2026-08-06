from __future__ import annotations


def build_summary(analysis, plan) -> str:
    positives = "、".join(analysis.positives[:3]) or "暫無明顯優勢"
    risks = "、".join(analysis.risks[:3]) or "暫無明顯警訊"

    if analysis.total_score >= 82:
        tone = "整體條件偏強，但仍不適合忽略價格與風險。"
    elif analysis.total_score >= 68:
        tone = "整體偏多，較適合等待回測或突破確認。"
    elif analysis.total_score >= 55:
        tone = "多空訊號混合，目前以觀察為主。"
    else:
        tone = "整體條件偏弱，保留現金較有彈性。"

    return (
        f"{analysis.ticker}綜合評分為{analysis.total_score}分，"
        f"資料完整度為{analysis.data_confidence}%。{tone}"
        f"主要優勢：{positives}。主要風險：{risks}。"
        f"目前交易計畫：{plan.action}。"
    )


def score_label(score: int) -> str:
    if score >= 82:
        return "🟢 條件偏強"
    if score >= 68:
        return "🟡 偏多等待"
    if score >= 55:
        return "🟠 觀察"
    return "🔴 偏弱"
