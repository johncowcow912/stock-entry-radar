from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def technical_chart(df, ticker: str):
    view = df.tail(180)

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.52, 0.16, 0.16, 0.16],
        subplot_titles=("K線與均線", "成交量", "RSI", "MACD"),
    )

    fig.add_trace(
        go.Candlestick(
            x=view.index,
            open=view["Open"],
            high=view["High"],
            low=view["Low"],
            close=view["Close"],
            name="K線",
        ),
        row=1,
        col=1,
    )

    for name in ["MA20", "MA60", "MA120"]:
        fig.add_trace(
            go.Scatter(
                x=view.index,
                y=view[name],
                mode="lines",
                name=name,
                line={"width": 1.4},
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(x=view.index, y=view["Volume"], name="成交量"),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=view.index, y=view["RSI14"], name="RSI14"),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", row=3, col=1)

    fig.add_trace(
        go.Bar(x=view.index, y=view["MACD_HIST"], name="MACD柱"),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["MACD"], name="MACD"),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=view.index, y=view["MACD_SIGNAL"], name="訊號線"),
        row=4,
        col=1,
    )

    fig.update_layout(
        title=f"{ticker} 技術圖表",
        height=900,
        xaxis_rangeslider_visible=False,
        legend_orientation="h",
        legend_y=1.02,
        margin={"l": 10, "r": 10, "t": 70, "b": 10},
    )
    return fig
