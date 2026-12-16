
import pandas as pd

from analysis.indicators import (
    calculate_ema,
    calculate_rsi,
    calculate_macd,
    calculate_atr
)


def analyze_coin(df):

    if len(df) < 30:
        return None

    df = df.copy()

    df["EMA_14"] = calculate_ema(df["close"], 14)
    df["RSI_14"] = calculate_rsi(df["close"], 14)

    (
        df["MACD"],
        df["MACD_SIGNAL"],
        df["MACD_HIST"]
    ) = calculate_macd(df["close"])

    df["ATR_14"] = calculate_atr(df, 14)

    latest = df.iloc[-1]

    return {
        "price": latest["close"],
        "ema": latest["EMA_14"],
        "rsi": latest["RSI_14"],
        "macd": latest["MACD"],
        "macd_signal": latest["MACD_SIGNAL"],
        "atr": latest["ATR_14"]
    }

