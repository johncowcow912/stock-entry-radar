APP_TITLE = "台美股 AI 投資助理 4.1.1"
DEFAULT_WATCHLIST = """2330.TW
2317.TW
6770.TW
AAPL
MSFT
NVDA
CRCL"""

BASE_WEIGHTS = {
    "technical": 0.40,
    "fundamental": 0.30,
    "market": 0.20,
    "risk": 0.10,
}

TICKER_ALIASES = {
    "2330.TW": "台積電 2330 TSMC",
    "2317.TW": "鴻海 2317 Foxconn",
    "2454.TW": "聯發科 2454 MediaTek",
    "2303.TW": "聯電 2303 UMC",
    "6770.TW": "力積電 6770",
    "0050.TW": "元大台灣50 0050",
    "AAPL": "蘋果 Apple AAPL",
    "MSFT": "微軟 Microsoft MSFT",
    "NVDA": "輝達 NVIDIA NVDA",
    "CRCL": "Circle CRCL 穩定幣",
    "TSM": "台積電 TSM TSMC",
    "TSLA": "特斯拉 Tesla TSLA",
    "AMD": "超微 AMD",
    "GOOGL": "Alphabet Google GOOGL",
    "AMZN": "亞馬遜 Amazon AMZN",
    "META": "Meta META",
}
