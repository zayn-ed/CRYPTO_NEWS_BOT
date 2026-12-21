import feedparser
from google import genai
from datetime import datetime, timedelta
from html.parser import HTMLParser
import time
import requests
import os
import re
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Insert your API Keys
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

news_sources = {
    "CoinTelegraph": "https://cointelegraph.com/rss",
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "The Block": "https://www.theblock.co/rss.xml",
    "CNBC": "https://search.cnbc.com/rs/search/combinedcms/view.xml?id=10000664",
    "Business Recorder": "https://www.brecorder.com/feeds/latest-news",
    "Bloomberg Crypto": "https://feeds.bloomberg.com/crypto/news.rss",
    "The Economist": "https://www.economist.com/finance-and-economics/rss.xml",
    "Financial Times": "https://www.ft.com/markets?format=rss",
    "Yahoo Finance": "https://finance.yahoo.com/news/rssindex",
    "Wall Street Journal": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "Forbes": "https://news.google.com/rss/search?q=site%3Aforbes.com+crypto+OR+markets&hl=en-US&gl=US&ceid=US:en",
    "Investing.com": "https://www.investing.com/rss/news_25.rss",
    "Reuters Financial News": "https://news.google.com/rss/search?q=site%3Areuters.com+finance+OR+markets&hl=en-US&gl=US&ceid=US:en",
    "BBC": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "New York Times": "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",
    "Economic Times": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "Investopedia": "https://www.investopedia.com/feedbuilder/feed/getfeed?feedName=rss_articles",
    "Forex Factory": "https://news.google.com/rss/search?q=site%3Aforexfactory.com+forex+OR+markets&hl=en-US&gl=US&ceid=US:en",
    "Nasdaq": "https://www.nasdaq.com/feed/rssoutbound?category=markets"
}


# ==========================================
# 1. BITCOIN PRICE PREDICTION MODEL (ML)
# ==========================================
def get_btc_price_prediction():
    print("Running Bitcoin ML Price Predictor...")
    try:
        df = yf.download("BTC-USD", start="2018-01-01", progress=False)
        if df.empty:
            return "Bitcoin Price Prediction: Could not fetch BTC market data."

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]

        df = df.reset_index().dropna()
        df['Date'] = pd.to_datetime(df['Date'])
        df['month'] = df['Date'].dt.month

        # Feature Engineering
        df['is_quarter_end'] = np.where(df['month'] % 3 == 0, 1, 0)
        df['open-close'] = df['Open'] - df['Close']
        df['low-high'] = df['Low'] - df['High']
        df['daily_return'] = df['Close'].pct_change()
        df['sma_7_ratio'] = df['Close'] / df['Close'].rolling(7).mean()

        # Target: 1 if tomorrow's Close > today's Close, else 0
        df['target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

        latest_row = df.iloc[-1:].copy()
        current_price = float(latest_row['Close'].values[0])
        latest_date = latest_row['Date'].dt.strftime('%Y-%m-%d').values[0]

        train_df = df.iloc[:-1].dropna()
        feature_cols = ['open-close', 'low-high', 'is_quarter_end', 'daily_return', 'sma_7_ratio']

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(train_df[feature_cols])

        model = LogisticRegression()
        model.fit(X_scaled, train_df['target'])

        X_latest = scaler.transform(latest_row[feature_cols])
        prob_up = model.predict_proba(X_latest)[0][1]
        prob_down = 1 - prob_up

        if prob_up >= 0.50:
            direction = "🟢 BULLISH (UP)"
            confidence = prob_up * 100
        else:
            direction = "🔴 BEARISH (DOWN)"
            confidence = prob_down * 100

        return (
            f"Latest Close Date: {latest_date} | Price: ${current_price:,.2f} | "
            f"Next-Day Forecast: {direction} | Model Confidence: {confidence:.1f}%"
        )

    except Exception as e:
        print(f"⚠️ BTC Prediction Error: {e}")
        return f"Bitcoin Price Prediction Error: {e}"


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def _clean_summary(entry):
    content = getattr(entry, "content", [])
    summary = next(
        (part.get("value", "") for part in content if part.get("value")),
        "",
    )
    summary = summary or getattr(entry, "summary", "") or getattr(entry, "description", "")
    parser = _HTMLTextExtractor()
    parser.feed(summary)
    text = " ".join(" ".join(parser.parts).split())
    return text[:1500].rstrip() + ("..." if len(text) > 1500 else "")


def _normalized_title(title):
    return " ".join(re.sub(r"[\W_]+", " ", title.casefold()).split())


def fetch_analyze_and_send():
    if not DISCORD_WEBHOOK_URL:
        raise RuntimeError("DISCORD_WEBHOOK_URL is missing")
    btc_prediction_data = get_btc_price_prediction()
    today_date = datetime.now().strftime("%B %d, %Y")

    print("Fetching market news...\n")
    time_limit = datetime.now() - timedelta(days=1)
    articles_by_title = {}

    for source, url in news_sources.items():
        try:
            response = requests.get(url, timeout=(5, 10))
            response.raise_for_status()
        except requests.RequestException as e:
            print(f"⚠️ Could not fetch {source}: {e}")
            continue

        feed = feedparser.parse(response.content)
        for entry in feed.entries[:2]:
            published = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
            if not published:
                continue

            entry_date = datetime.fromtimestamp(time.mktime(published))
            title = getattr(entry, "title", "").strip()
            link = getattr(entry, "link", "").strip()
            if entry_date < time_limit or not title or not link:
                continue

            key = _normalized_title(title)
            article = articles_by_title.get(key)
            if article is None:
                article = {
                    "title": title,
                    "summary": _clean_summary(entry),
                    "published": entry_date,
                    "sources": [],
                }
                articles_by_title[key] = article
            elif not article["summary"]:
                article["summary"] = _clean_summary(entry)

            source_link = (source, link)
            if source_link not in article["sources"]:
                article["sources"].append(source_link)

    if not articles_by_title:
        raise RuntimeError("No readable news found in the last 24 hours.")

    all_news_text = ""
    links_section = "## 🔗 Source Links by Story\n\n"
    for article in articles_by_title.values():
        all_news_text += f"- Headline: {article['title']}\n"
        all_news_text += f"  Published: {article['published'].strftime('%Y-%m-%d %H:%M')}\n"
        all_news_text += f"  Article summary: {article['summary'] or 'No summary provided by the feed.'}\n"
        links_section += f"- **{article['title']}**: " + ", ".join(
            f"[{source}](<{link}>)" for source, link in article["sources"]
        ) + "\n"

    print("AI is crafting a deep-dive, organized report...\n" + "=" * 50)

    prompt = f"""
You are a senior crypto and global macro analyst writing a comprehensive, deeply informative daily briefing for Discord. Your goal is to explain every story so thoroughly and clearly that the reader gets the complete picture without ever needing to click on the source links.

Use ONLY the supplied Bitcoin prediction data and news feed. Do not invent facts, figures, or quotes.

Follow this exact Markdown structure, using real line breaks and a blank line between every heading, paragraph, and list item:

# 📊 Crypto & Global Markets Deep-Dive — {today_date}

## 🧭 Executive Overview

Write 2 well-structured paragraphs (3–4 sentences each) summarizing the biggest themes, macro shifts, and crypto market sentiment across the past 24 hours. Connect the dots between global events and digital assets in plain, engaging English.

## 🤖 Bitcoin 24-Hour ML Outlook

Present the supplied Bitcoin prediction data clearly in 3–4 sentences. State the exact Latest Close Date, Price, Next-Day Forecast direction, and Model Confidence percentage exactly as provided. Briefly explain what this momentum-based signal suggests for short-term price action, while noting that it is a statistical estimate rather than a guarantee.

## 📰 In-Depth Market Stories

Cover all major distinct stories from the feed (combine duplicate headlines about the same event into one unified breakdown). For EACH story, write a thorough, magazine-quality analysis using this exact layout:

### [Clear, Descriptive Headline]

**The Full Story:** Write 1–2 detailed paragraphs (4–6 sentences total) covering every key fact available in the feed: who is involved, exact dollar amounts, percentages, timelines, policy details, and the sequence of events. Do not skip numbers or important context. If the feed only provides a brief headline without extra details, explicitly state what is confirmed and what details have not yet been disclosed.

**Deep-Dive Market Impact:** Write 1–2 detailed paragraphs (4–6 sentences total) explaining *why* this matters. Break down the cause-and-effect chain: how this affects crypto liquidity, investor psychology, institutional flows, or traditional markets, and what specific catalysts or risks traders should watch next. Clearly separate reported facts from your analytical perspective.

**Signal:** 🟢 Bullish / 🔴 Bearish / ⚪ Neutral — Give a clear 1–2 sentence explanation of the directional takeaway.

**Confidence:** [X]% — Explain in 1–2 sentences what supports this estimate and what key unknowns could change the outcome.

## 📖 Essential Market Glossary

Define 5–7 important financial, macro, or crypto terms used in today's report. Write 1–2 clear, beginner-friendly sentences for each term so any reader can follow complex market concepts effortlessly.

STRICT FORMATTING RULES:
- Use clean spacing: always leave a blank line before and after every heading (`#`, `##`, `###`) and between paragraphs.
- Never join a heading directly onto the following sentence.
- Keep individual paragraphs focused (4–6 sentences max) so they are easy to read on Discord—never dump a 20-line wall of text.
- Put **Signal:** and **Confidence:** on their own separate lines with a blank line between them.
- Do NOT include a "Sources" section, timestamps list, or any URLs anywhere in your output—source links will be appended automatically at the very end by the script.
- Output ONLY the finished report with no intro or outro commentary.

Supplied Bitcoin Prediction Data:
{btc_prediction_data}

Supplied News Data:
{all_news_text}
"""

    report_text = None
    models = list(dict.fromkeys(m.strip() for m in os.environ.get(
        "GEMINI_MODELS", "gemini-4-hydrogen"
    ).split(",") if m.strip()))

    # Discover compatible Flash models using the existing API key.
    # Listing models does not establish free-tier eligibility or remaining quota.
    try:
        available = []
        for item in client.models.list():
            name = (item.name or "").removeprefix("models/")
            actions = item.supported_actions or []
            if (name.startswith("gemini-") and "flash" in name
                    and not any(x in name for x in ("image", "audio", "tts", "live", "robotics"))
                    and "generateContent" in actions):
                available.append(name)
        models = list(dict.fromkeys(models + sorted(available, key=lambda n: ("lite" not in n, n))))
    except Exception as e:
        print(f"Model discovery unavailable: {type(e).__name__}")

    for model_name in models[:8]:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name, contents=prompt
                )
                report_text = response.text
                if report_text and report_text.strip():
                    break
            except Exception as e:
                status = getattr(e, "code", None)
                message = str(e)
                print(f"AI error: {model_name}: {status} {type(e).__name__}")
                if "429" in message or "RESOURCE_EXHAUSTED" in message:
                    print("Quota or rate limit reached; skipping retries for this model.")
                    break
                if "503" in message or "UNAVAILABLE" in message:
                    if attempt < 2:
                        time.sleep(15 * (2 ** attempt))
                    continue
                break
        if report_text and report_text.strip():
            break

    if not report_text or not report_text.strip():
        print("AI unavailable; delivering raw news instead.")
        report_text = f"# Market News — {today_date}\n\nAI summary unavailable. Raw feed headlines and summaries follow.\n\n"
        report_text += all_news_text

    # Clean line-by-line chunking (never splits words or links in half)
    def make_chunks(text, limit=1900):
        chunks = []
        current = ""
        for line in text.splitlines(keepends=True):
            while len(line) > limit:
                if current:
                    chunks.append(current)
                    current = ""
                cut = line.rfind(" ", 0, limit)
                if cut <= 0:
                    cut = limit
                chunks.append(line[:cut])
                line = line[cut:]
            if len(current) + len(line) > limit:
                if current:
                    chunks.append(current)
                current = line
            else:
                current += line
        if current:
            chunks.append(current)
        return chunks

    # Report chunks first, then Links chunks strictly at the end
    report_chunks = make_chunks(report_text)
    links_chunks = make_chunks(links_section)

    all_chunks = report_chunks + links_chunks
    total_parts = len(all_chunks)
    all_delivered = True

    print(f"Sending report in {total_parts} clean parts to Discord...")

    for index, chunk in enumerate(all_chunks):
        payload = {
            "content": f"**Part {index + 1}/{total_parts}**\n{chunk}",
            "flags": 4,  # Suppresses link embeds
            "allowed_mentions": {"parse": []}
        }
        try:
            post_res = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=(5, 15))
            post_res.raise_for_status()
            print(f"✅ Part {index + 1}/{total_parts} delivered.")
        except requests.RequestException as e:
            all_delivered = False
            print(f"❌ Failed to send Part {index + 1}/{total_parts}: {type(e).__name__}, HTTP {getattr(e.response, 'status_code', None)}")

        time.sleep(1.5)

    if all_delivered:
        print("✅ Detailed report successfully delivered to Discord!")
    else:
        raise RuntimeError("The report was not fully delivered to Discord.")


if __name__ == "__main__":
    fetch_analyze_and_send()
