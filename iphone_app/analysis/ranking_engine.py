
import pandas as pd


STABLECOINS = {
    "USDT", "USDC", "DAI", "FDUSD",
    "TUSD", "USDE", "USDS", "USDD"
}


def rank_market(df):

    if df.empty:
        return df.copy()

    df = df.copy()

    required = [
        "symbol",
        "price",
        "ema",
        "rsi",
        "macd",
        "macd_signal",
        "atr"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # Remove stablecoins
    symbol_base = (
        df["symbol"]
        .astype(str)
        .str.upper()
        .str.strip()
        .str.split("/")
        .str[0]
    )

    df = df[
        ~symbol_base.isin(STABLECOINS)
    ].copy()

    if df.empty:
        return df

    # Convert numeric columns
    numeric_columns = [
        "price", "ema", "rsi",
        "macd", "macd_signal", "atr"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # Remove invalid values
    df = df.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    df = df.dropna(
        subset=numeric_columns
    )

    df = df[
        (df["price"] > 0)
        & (df["atr"] >= 0)
    ].copy()

    if df.empty:
        return df

    # Calculate relative volatility
    df["atr_pct"] = (
        df["atr"] / df["price"] * 100
    )

    # Momentum score
    df["momentum_score"] = (
        (df["macd"] > df["macd_signal"]).astype(int) * 40
        + df["rsi"].between(50, 70).astype(int) * 30
        + (df["price"] > df["ema"]).astype(int) * 30
    )

    # Volatility penalty
    df["volatility_penalty"] = (
        df["atr_pct"].clip(0, 10) * 3
    )

    # Final score
    df["score"] = (
        df["momentum_score"]
        - df["volatility_penalty"]
    )

    # Ranking
    df = df.sort_values(
        by="score",
        ascending=False
    ).reset_index(drop=True)

    df["rank"] = range(1, len(df) + 1)

    # Classification
    df["classification"] = df["score"].apply(
        lambda score:
        "BULLISH" if score >= 60
        else "NEUTRAL" if score >= 30
        else "BEARISH"
    )

    print("Ranking completed.")
    print("Remaining coins:", len(df))

    return df
