from textblob import TextBlob
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os
import json
from news_fetcher import NewsFetcher
from analytics import AnalyticsEngine

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
news_fetcher = NewsFetcher()
analytics_engine = AnalyticsEngine()

# Serve static files (dashboard, data)
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("dashboard.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/data/data.js")
async def get_data_js():
    with open("data/data.js", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), media_type="application/javascript")

@app.get("/api/news")
async def get_news():
    news = news_fetcher.get_latest_news()
    # Analyze sentiment for each news item on the fly
    analyzed_news = []
    for item in news:
        try:
            blob = TextBlob(item['title'])
            polarity = blob.sentiment.polarity
            if polarity > 0.1:
                sentiment = "Positive"
            elif polarity < -0.1:
                sentiment = "Negative"
            else:
                sentiment = "Neutral"
        except:
            sentiment = "Neutral"
        
        item['sentiment'] = sentiment
        analyzed_news.append(item)
    return analyzed_news

@app.get("/api/analytics/trends")
async def get_trends():
    return analytics_engine.get_sentiment_trends()

@app.get("/api/analytics/keywords")
async def get_keywords():
    return analytics_engine.get_top_keywords()

@app.post("/api/analyze")
async def analyze_text(request: Request):
    data = await request.json()
    text = data.get("text", "")
    if not text:
        return {"sentiment": "Error"}
    
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0.1:
        sentiment = "Positive"
    elif polarity < -0.1:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return {"sentiment": sentiment, "score": polarity}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
