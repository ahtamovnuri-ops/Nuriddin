from __future__ import annotations

import ast
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

from analysis.multi_coin_analysis import analyze_coin
from analysis.ranking_engine import rank_market


ROOT = Path(__file__).resolve().parent
TOP_MARKET_FILE = ROOT / "data" / "top100_market.csv"
NEWS_FILE = ROOT / "data" / "news" / "processed" / "news_master.csv"

POSITIVE_WORDS = {
    "approve", "adoption", "bull", "bullish", "buy", "gain", "growth",
    "launch", "partnership", "rally", "rise", "surge", "upgrade", "inflow",
    "record", "support", "breakout", "investment", "approval",
}
NEGATIVE_WORDS = {
    "ban", "bear", "bearish", "crash", "decline", "drop", "exploit",
    "hack", "lawsuit", "liquidation", "loss", "outflow", "risk", "sanction",
    "sell", "security breach", "investigation", "fraud", "plunge", "fall",
}


st.set_page_config(
    page_title="Nexus AI | Market signals",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1500px; padding-top: 2rem; padding-bottom: 3rem;}
      div[data-testid="stMetric"] {background: linear-gradient(145deg,#172033,#101827); border: 1px solid #29364b; padding: 14px 18px; border-radius: 14px;}
      div[data-testid="stMetricLabel"] {color: #9aabc2;}
      div[data-testid="stMetricValue"] {color: #f1f5f9;}
      div[data-testid="stMetricDelta"] {font-size: .82rem;}
      div[data-testid="stVerticalBlockBorderWrapper"] {border-color: #29364b; border-radius: 14px;}
      .stTabs [data-baseweb="tab-list"] {gap: 12px;}
      .stTabs [data-baseweb="tab"] {height: 48px; padding: 0 18px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=900, show_spinner=False)
def load_top_assets() -> pd.DataFrame:
    """Load CoinGecko's largest assets, with the last downloaded list as fallback."""
    try:
        response = requests.get(
            "https://api.coingecko.com/api/v3/coins/markets",
            params={
                "vs_currency": "usd",
                "order": "market_cap_desc",
                "per_page": 100,
                "page": 1,
                "sparkline": "false",
            },
            timeout=15,
        )
        response.raise_for_status()
        assets = pd.DataFrame(response.json())
        if assets.empty or "symbol" not in assets:
            raise ValueError("CoinGecko returned an empty asset list.")
        TOP_MARKET_FILE.parent.mkdir(parents=True, exist_ok=True)
        assets.to_csv(TOP_MARKET_FILE, index=False)
        return assets
    except (requests.RequestException, ValueError) as error:
        if TOP_MARKET_FILE.exists():
            assets = pd.read_csv(TOP_MARKET_FILE)
            if "symbol" in assets:
                return assets
        raise RuntimeError(f"Could not load the asset list: {error}") from error


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market(timeframe: str, candle_limit: int, asset_count: int):
    """Fetch closed candles and derive the existing Nexus indicators and signals."""
    assets = load_top_assets()
    exchange = ccxt.kraken({"enableRateLimit": True, "timeout": 20000})
    markets = exchange.load_markets()
    rows = []
    histories = {}
    errors = []
    seen = set()
    news = load_news()
    now = pd.Timestamp.now(tz="UTC")

    for _, asset in assets.iterrows():
        if len(rows) >= asset_count:
            break
        symbol = str(asset["symbol"]).strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        pair = f"{symbol}/USD"
        if pair not in markets:
            continue
        try:
            candles = exchange.fetch_ohlcv(
                pair, timeframe=timeframe, limit=candle_limit
            )
            frame = pd.DataFrame(
                candles,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            if len(frame) > 1:
                frame = frame.iloc[:-1].copy()  # Ignore the still-forming candle.
            if len(frame) < 30:
                errors.append(f"{symbol}: not enough closed candles")
                continue
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
            analysis = analyze_coin(frame)
            if analysis is None:
                continue
            image_url = asset.get("image", "")
            if pd.isna(image_url):
                image_url = ""
            recent = frame.tail(21)
            baseline_volume = recent["volume"].iloc[:-1].median()
            latest_volume = recent["volume"].iloc[-1]
            volume_ratio = float(latest_volume / baseline_volume) if baseline_volume > 0 else 1.0
            return_5 = float((recent["close"].iloc[-1] / recent["close"].iloc[-6] - 1) * 100)
            volume_impulse = (
                (1 if return_5 > 0 else -1 if return_5 < 0 else 0)
                * min(50, 20 * abs(math.log2(max(volume_ratio, 0.01))))
            )
            volume_score = float(max(0, min(100, 50 + volume_impulse)))
            news_score, news_count = calculate_news_score(news, symbol, now)
            rows.append({
                "symbol": symbol,
                "image": str(image_url),
                **analysis,
                "volume_ratio": volume_ratio,
                "return_5": return_5,
                "volume_score": volume_score,
                "news_score": news_score,
                "news_count": news_count,
            })
            histories[symbol] = frame
        except (ccxt.BaseError, ValueError, KeyError) as error:
            errors.append(f"{symbol}: {error}")

    if not rows:
        raise RuntimeError(
            "No supported USD markets returned usable candles. "
            + (" ".join(errors[:3]) if errors else "Check the exchange connection.")
        )

    ranked = rank_market(pd.DataFrame(rows))
    ranked["composite_score"] = (
        ranked["score"].clip(0, 100) * 0.50
        + ranked["volume_score"] * 0.25
        + ranked["news_score"] * 0.25
    )
    ranked["signal"] = "WAIT"
    ranked.loc[
        (ranked["composite_score"] >= 67)
        & (ranked["price"] > ranked["ema"])
        & (ranked["macd"] > ranked["macd_signal"]),
        "signal",
    ] = "BUY"
    ranked.loc[
        (ranked["composite_score"] <= 33)
        & (ranked["price"] < ranked["ema"])
        & (ranked["macd"] < ranked["macd_signal"]),
        "signal",
    ] = "SELL"
    ranked = ranked.sort_values("composite_score", ascending=False).reset_index(drop=True)
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked, histories, errors


def calculate_news_score(news: pd.DataFrame, symbol: str, now: pd.Timestamp):
    if news.empty:
        return 50.0, 0
    recent = news[
        news["published_at_utc"].notna()
        & (news["published_at_utc"] >= now - pd.Timedelta(days=7))
        & news["asset_list"].apply(lambda values: symbol in values)
    ]
    weighted_polarity = 0.0
    total_weight = 0.0
    for _, article in recent.iterrows():
        title = str(article.get("title", "")).lower()
        summary = str(article.get("summary", "")).lower()
        text = f"{title} {title} {summary}"
        positive = sum(text.count(word.strip()) for word in POSITIVE_WORDS)
        negative = sum(text.count(word.strip()) for word in NEGATIVE_WORDS)
        total = positive + negative
        if total == 0:
            continue
        age_hours = max(0.0, (now - article["published_at_utc"]).total_seconds() / 3600)
        weight = 2 ** (-age_hours / 48)
        weighted_polarity += ((positive - negative) / total) * weight
        total_weight += weight
    if total_weight == 0:
        return 50.0, len(recent)
    polarity = weighted_polarity / total_weight
    confidence = min(1.0, total_weight / 4)
    return round(50 + polarity * 50 * confidence, 1), len(recent)


@st.cache_data(ttl=300, show_spinner=False)
def load_news() -> pd.DataFrame:
    if not NEWS_FILE.exists():
        return pd.DataFrame()
    news = pd.read_csv(NEWS_FILE, keep_default_na=False)
    for column in ["title", "summary", "source", "url", "published_at_utc", "matched_assets"]:
        if column not in news.columns:
            news[column] = ""
    news["published_at_utc"] = pd.to_datetime(
        news["published_at_utc"], utc=True, errors="coerce"
    )

    def asset_list(value):
        if isinstance(value, list):
            return [str(item).upper() for item in value]
        try:
            parsed = json.loads(str(value))
        except (json.JSONDecodeError, TypeError):
            try:
                parsed = ast.literal_eval(str(value))
            except (ValueError, SyntaxError):
                parsed = []
        return [str(item).upper() for item in parsed] if isinstance(parsed, list) else []

    news["asset_list"] = news["matched_assets"].apply(asset_list)
    for hint_column in ["source_asset_hint_normalized", "source_asset_hints_normalized_all"]:
        if hint_column in news.columns:
            hints = news[hint_column].apply(asset_list)
            single_hints = (
                news[hint_column].astype(str).str.upper().str.strip()
                if hint_column == "source_asset_hint_normalized"
                else pd.Series([""] * len(news), index=news.index)
            )
            news["asset_list"] = [
                sorted(set(assets + list(extra) + ([single] if single not in {"", "GENERAL", "NAN"} else [])))
                for assets, extra, single in zip(news["asset_list"], hints, single_hints)
            ]
    return news.sort_values("published_at_utc", ascending=False, na_position="last")


def render_news_tab():
    st.subheader("Новостная лента")
    st.caption("Публикации из локальной базы новостей Nexus AI. Тональность текста пока не классифицируется.")
    try:
        news = load_news()
    except Exception as error:
        st.error(f"Не удалось прочитать новостную базу: {error}")
        return
    if news.empty:
        st.info("Новостей пока нет. Сначала соберите RSS-ленту командой: python news_data_engine.py")
        return

    news = news[news["title"].astype(str).str.strip().ne("")].copy()
    counts = st.columns(4)
    counts[0].metric("Статей в базе", f"{len(news):,}")
    counts[1].metric("Источников", news["source"].replace("", "Не указан").nunique())
    counts[2].metric("С упоминанием актива", int(news["asset_list"].map(bool).sum()))
    latest = news["published_at_utc"].dropna()
    counts[3].metric("Последняя публикация", latest.max().strftime("%d.%m.%Y") if not latest.empty else "—")

    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("#### Публикации по дням")
        daily = (
            news.dropna(subset=["published_at_utc"])
            .assign(day=lambda frame: frame["published_at_utc"].dt.floor("D"))
            .groupby("day").size().rename("Статей")
        )
        if not daily.empty:
            st.area_chart(daily, width="stretch")
    with right:
        st.markdown("#### Источники")
        source_counts = news["source"].replace("", "Не указан").value_counts().head(8)
        st.bar_chart(source_counts, horizontal=True, width="stretch")

    asset_counts = pd.Series(
        [asset for assets in news["asset_list"] for asset in assets], dtype="string"
    ).value_counts()
    if not asset_counts.empty:
        st.markdown("#### Активы в публикациях")
        st.bar_chart(asset_counts.rename("Статей"), horizontal=True, width="stretch")

    assets = sorted(asset_counts.index.tolist()) if not asset_counts.empty else []
    selected_asset = st.selectbox("Фильтр по активу", ["Все активы", *assets])
    if selected_asset != "Все активы":
        news = news[news["asset_list"].apply(lambda values: selected_asset in values)]

    st.markdown(f"#### Последние публикации · {len(news)}")
    for _, article in news.head(30).iterrows():
        published = article["published_at_utc"]
        timestamp = published.strftime("%d.%m.%Y %H:%M UTC") if pd.notna(published) else "Дата не указана"
        article_assets = ", ".join(article["asset_list"]) or "Без привязки к активу"
        with st.container(border=True):
            st.markdown(f"**{article['title']}**")
            st.caption(f"{article['source'] or 'Источник не указан'} · {timestamp} · {article_assets}")
            if str(article["summary"]).strip():
                st.write(article["summary"])
            if str(article["url"]).startswith(("https://", "http://")):
                st.markdown(f"[Открыть публикацию]({article['url']})")


def main():
    components.html(
        """
        <script>
          const head = window.parent.document.head;
          const addLink = (rel, href, extra = {}) => {
            let item = head.querySelector(`link[rel='${rel}']`);
            if (!item) { item = window.parent.document.createElement('link'); item.rel = rel; head.appendChild(item); }
            item.href = href;
            Object.entries(extra).forEach(([key, value]) => item.setAttribute(key, value));
          };
          addLink('manifest', '/app/static/manifest.json');
          addLink('apple-touch-icon', '/app/static/apple-touch-icon.png');
          const capable = window.parent.document.querySelector('meta[name="apple-mobile-web-app-capable"]') || window.parent.document.createElement('meta');
          capable.name = 'apple-mobile-web-app-capable'; capable.content = 'yes'; head.appendChild(capable);
          const status = window.parent.document.querySelector('meta[name="apple-mobile-web-app-status-bar-style"]') || window.parent.document.createElement('meta');
          status.name = 'apple-mobile-web-app-status-bar-style'; status.content = 'black-translucent'; head.appendChild(status);
          const theme = window.parent.document.querySelector('meta[name="theme-color"]') || window.parent.document.createElement('meta');
          theme.name = 'theme-color'; theme.content = '#0b1220'; head.appendChild(theme);
        </script>
        """,
        height=0,
    )
    st.title("Nexus AI")
    st.caption("Рынок криптовалют и мониторинг новостей")

    with st.sidebar:
        st.header("Параметры рынка")
        timeframe = st.selectbox("Таймфрейм", ["1h", "4h", "1d"], index=0)
        asset_count = st.slider("Активов", 5, 30, 10)
        candle_limit = st.select_slider(
            "Свечей", options=[100, 250, 500], value=100
        )
        if st.button("Обновить рынок и новости", type="primary", width="stretch"):
            fetch_market.clear()
            load_top_assets.clear()
            load_news.clear()
            st.rerun()

    market_tab, news_tab = st.tabs(["📊 Рынок и сигналы", "📰 Новости"])
    with market_tab:
        try:
            with st.spinner("Загружаю рынок и рассчитываю индикаторы…"):
                signals, histories, errors = fetch_market(timeframe, candle_limit, asset_count)
        except Exception as error:
            st.error(str(error))
            st.info("Проверьте подключение к интернету. Новостная вкладка работает по сохранённой базе.")
        else:
            buys = int((signals["signal"] == "BUY").sum())
            sells = int((signals["signal"] == "SELL").sum())
            waits = int((signals["signal"] == "WAIT").sum())
            st.caption(f"Рынок обновлён: {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} · данные кэшируются 5 минут")
            metric_columns = st.columns(4)
            metric_columns[0].metric("Рынки", len(signals))
            metric_columns[1].metric("BUY", buys)
            metric_columns[2].metric("SELL", sells)
            metric_columns[3].metric("WAIT", waits)
            st.subheader("Рыночные сигналы")
            signal_filter = st.multiselect("Показать сигналы", ["BUY", "SELL", "WAIT"], default=["BUY", "SELL", "WAIT"])
            visible = signals[signals["signal"].isin(signal_filter)]
            display = visible[["rank", "image", "symbol", "signal", "price", "composite_score", "score", "volume_ratio", "news_score", "news_count"]].rename(
                columns={"rank": "Место", "image": "Значок", "symbol": "Монета", "signal": "Сигнал", "price": "Цена, USD", "composite_score": "Общий балл", "score": "Техника", "volume_ratio": "Объём / средний", "news_score": "Новости", "news_count": "Статей · 7д"}
            )
            st.dataframe(display, hide_index=True, width="stretch", column_config={
                "Значок": st.column_config.ImageColumn("Значок", help="Иконка монеты"),
                "Цена, USD": st.column_config.NumberColumn(format="$%.6f"),
                "Общий балл": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                "Техника": st.column_config.NumberColumn(format="%.1f / 100"),
                "Объём / средний": st.column_config.NumberColumn(format="%.2fx"),
                "Новости": st.column_config.NumberColumn(format="%.1f / 100"),
            })
            if not signals.empty:
                st.markdown("### Детали монеты")
                selected = st.selectbox("Выбери монету", signals["symbol"].tolist())
                coin = signals.loc[signals["symbol"] == selected].iloc[0]
                logo_col, name_col = st.columns([0.12, 0.88])
                if str(coin.get("image", "")).startswith("https://"):
                    logo_col.image(coin["image"], width=64)
                name_col.markdown(f"### {selected} · {coin['signal']}")
                detail = st.columns(4)
                detail[0].metric("Итоговый балл", f"{coin['composite_score']:.1f} / 100")
                detail[1].metric("Техническая оценка", f"{coin['score']:.1f} / 100")
                detail[2].metric("Объём к медиане", f"{coin['volume_ratio']:.2f}×", f"Доходность 5 свечей: {coin['return_5']:.2f}%")
                detail[3].metric("Новостная оценка", f"{coin['news_score']:.1f} / 100", f"Свежих статей: {int(coin['news_count'])}")
                st.markdown("#### Диапазон движения по текущей волатильности")
                hourly_atr_pct = float(coin["atr"] / coin["price"] * 100)
                forecast_rows = []
                for hours in [4, 12, 24]:
                    move_pct = hourly_atr_pct * math.sqrt(hours)
                    forecast_rows.append({
                        "Горизонт": f"{hours} ч",
                        "Оценочный диапазон": f"−{move_pct:.2f}% … +{move_pct:.2f}%",
                        "Нижний уровень": coin["price"] * (1 - move_pct / 100),
                        "Верхний уровень": coin["price"] * (1 + move_pct / 100),
                    })
                st.dataframe(pd.DataFrame(forecast_rows), hide_index=True, width="stretch", column_config={
                    "Нижний уровень": st.column_config.NumberColumn(format="$%.6f"),
                    "Верхний уровень": st.column_config.NumberColumn(format="$%.6f"),
                })
                st.caption("Это диапазон волатильности ATR, а не прогноз направления или обещание роста. Он показывает возможный масштаб колебаний за горизонт.")
                detail_left, detail_right = st.columns([1.5, 1])
                frame = histories[selected].set_index("timestamp")
                with detail_left:
                    st.markdown("#### Цена и EMA 14")
                    price_chart = frame[["close"]].copy()
                    price_chart["EMA 14"] = frame["close"].ewm(span=14, adjust=False).mean()
                    st.line_chart(price_chart, width="stretch")
                with detail_right:
                    st.markdown("#### Объём торгов")
                    st.bar_chart(frame[["volume"]].tail(60), width="stretch")
                st.caption("Общий балл = 50% техника + 25% объём + 25% новости. Нет свежих новостей — новостная часть нейтральна (50/100). Словарная оценка новостей приблизительная.")
            st.caption("Показатели помогают исследовать рынок, но не являются гарантией результата и не учитывают комиссии или индивидуальный риск.")
            if errors:
                with st.expander(f"Пропущено рынков: {len(errors)}"):
                    st.write("\n".join(errors))

    with news_tab:
        render_news_tab()


if __name__ == "__main__":
    main()

