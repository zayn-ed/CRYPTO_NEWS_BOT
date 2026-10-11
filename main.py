import feedparser
from google import genai
from datetime import datetime, timedelta
import time
import requests
import os

# Insert your API Keys
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")

news_sources = {
    "CoinTelegraph": "https://cointelegraph.com/rss",
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "The Block": "https://www.theblock.co/rss.xml",
    "CNBC": "https://search.cnbc.com/rs/search/combinedcms/view.xml?id=10000664",
    "Business Recorder": "https://www.brecorder.com/feeds/latest-news"
}

def fetch_analyze_and_send():
    print("Fetching market news...\n")
    time_limit = datetime.now() - timedelta(days=1)
    
    all_news_text = ""
    links_section = "\n🔗 **Links for Detailed Reading:**\n"
    
    for source, url in news_sources.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:2]: 
                if hasattr(entry, 'published_parsed') and entry.published_parsed:
                    entry_date = datetime.fromtimestamp(time.mktime(entry.published_parsed))
                    if entry_date >= time_limit:
                        all_news_text += f"- {entry.title} ({source})\n"
                        links_section += f"- {source}: {entry.link}\n"
        except Exception:
            pass
            
    if not all_news_text:
        print("No significant news found in the last 24 hours.")
        return

    print("AI is crafting an in-depth, long-form report...\n" + "="*50)
    
    # Strictly enforced prompt for deep analytical articles per event
    prompt = f"""
    You are a senior crypto and macroeconomic strategist. Analyze the provided news data and write an extensive, highly detailed market intelligence report.
    
    CRITICAL INSTRUCTIONS:
    1. Do NOT write short 2-line summaries or quick bullet points.
    2. For EACH news topic/event, write a full multi-paragraph article breakdown that covers:
       - What happened (Context & Facts).
       - Technical & Macro implications (Why it matters for traders and market structure).
       - Market outlook & potential risk factors.
    3. End each topic section with:
       - Signal: 🟢 Bullish | 🔴 Bearish | ⚪ Neutral
       - Confidence Score: [X]%
    4. Aim for deep analytical richness so the entire report spans 3 to 4 detailed sections.

    News Data:
    {all_news_text}
    """
    
   # Set up a retry loop for the API call
    max_retries = 3
    response = None
    
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model='gemini-3.8-flash',
                contents=prompt
            )
            break  # If successful, break out of the retry loop
        except Exception as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                wait_time = 5 * (attempt + 1)
                print(f"⚠️ Google API is busy. Retrying in {wait_time} seconds... (Attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            else:
                print(f"❌ Error communicating with AI: {e}")
                return
    
    # If it fails after all retries, stop the script for this run
    if not response:
        print("❌ Failed to get AI response after maximum retries. Skipping this cycle.")
        return

    # If successful, combine and send to Discord
    full_message = response.text + "\n\n" + links_section
    print("Sending detailed report to Discord...")
    
    chunk_size = 1900
    chunks = [full_message[i:i+chunk_size] for i in range(0, len(full_message), chunk_size)]
    
    for index, chunk in enumerate(chunks):
        payload = {"content": f"**Part {index + 1}/{len(chunks)}**\n{chunk}"}
        post_res = requests.post(DISCORD_WEBHOOK_URL, json=payload)
        
        if post_res.status_code in [200, 204]:
            print(f"✅ Part {index + 1}/{len(chunks)} delivered.")
        else:
            print(f"❌ Failed to send Part {index + 1}. Error Code: {post_res.status_code}")
        
        time.sleep(1.5)
        
    print("✅ Detailed report successfully delivered to Discord!")

if __name__ == "__main__":
    fetch_analyze_and_send()