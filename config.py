APP_TITLE = "台美股 AI 投資助理 4.1.5"
DEFAULT_WATCHLIST = """台積電
鴻海
力積電
蘋果
微軟
輝達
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


# 常見美股中英文名稱轉代號。
US_NAME_ALIASES = {
    "蘋果": "AAPL",
    "APPLE": "AAPL",
    "APPLEINC": "AAPL",
    "微軟": "MSFT",
    "MICROSOFT": "MSFT",
    "MICROSOFTCORPORATION": "MSFT",
    "輝達": "NVDA",
    "英偉達": "NVDA",
    "NVIDIA": "NVDA",
    "特斯拉": "TSLA",
    "TESLA": "TSLA",
    "超微": "AMD",
    "AMD": "AMD",
    "台積電ADR": "TSM",
    "TSMC": "TSM",
    "GOOGLE": "GOOGL",
    "谷歌": "GOOGL",
    "ALPHABET": "GOOGL",
    "亞馬遜": "AMZN",
    "AMAZON": "AMZN",
    "META": "META",
    "臉書": "META",
    "FACEBOOK": "META",
    "CIRCLE": "CRCL",
    "CRCL": "CRCL",
}

# 官方名冊暫時無法取得時的少量備援。
# 正常情況仍以證交所／櫃買中心公開名冊為準。
TAIWAN_NAME_FALLBACKS = {
    "台積電": {"ticker": "2330.TW", "name": "台積電", "market": "台股上市"},
    "鴻海": {"ticker": "2317.TW", "name": "鴻海", "market": "台股上市"},
    "聯發科": {"ticker": "2454.TW", "name": "聯發科", "market": "台股上市"},
    "聯電": {"ticker": "2303.TW", "name": "聯電", "market": "台股上市"},
    "力積電": {"ticker": "6770.TW", "name": "力積電", "market": "台股上市"},
    "群創": {"ticker": "3481.TW", "name": "群創", "market": "台股上市"},
    "宏達電": {"ticker": "2498.TW", "name": "宏達電", "market": "台股上市"},
    "矽統": {"ticker": "2363.TW", "name": "矽統", "market": "台股上市"},
    "偉詮電": {"ticker": "2436.TW", "name": "偉詮電", "market": "台股上市"},
    "正文": {"ticker": "4906.TW", "name": "正文", "market": "台股上市"},
    "信昌電": {"ticker": "6173.TWO", "name": "信昌電", "market": "台股上櫃"},
    "青雲": {"ticker": "5386.TWO", "name": "青雲", "market": "台股上櫃"},
    "大魯閣": {"ticker": "1432.TW", "name": "大魯閣", "market": "台股上市"},
    "主動野村台灣50": {
        "ticker": "00985A.TW",
        "name": "主動野村台灣50",
        "market": "台股上市",
    },
}


# 「機會雷達」內建候選池。
# 採用較常見、流動性通常較高的台美股作為掃描起點，
# 不是推薦名單，也不代表未來一定上漲。
TAIWAN_RADAR_UNIVERSE = [
    "2330", "2317", "2454", "2308", "2881",
    "2882", "2891", "2303", "3711", "2382",
    "2357", "3034", "2379", "2603", "2615",
    "2886", "2884", "3008", "6669", "2327",
]

US_RADAR_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "AMD", "AVGO", "NFLX",
    "PLTR", "CRCL", "TSM", "MU", "ARM",
    "ORCL", "CRM", "JPM", "V", "COST",
]
