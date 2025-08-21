# backend.py
import os
import requests
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()
ALPHA_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")
NEWS_KEY = os.getenv("NEWS_API_KEY")

if not ALPHA_KEY:
    raise ValueError("⚠️ Missing ALPHA_VANTAGE_API_KEY in .env file")
if not NEWS_KEY:
    raise ValueError("⚠️ Missing NEWS_API_KEY in .env file")

# --- Initialize FastAPI ---
app = FastAPI(title="Credit Intelligence API")

# Allow frontend (Streamlit) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to ["http://localhost:8501"] for stricter security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Helper: Fetch stock prices from Alpha Vantage ---
def fetch_stock_data(ticker: str):
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": ticker,
        "apikey": ALPHA_KEY
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        if "Time Series (Daily)" not in data:
            raise HTTPException(status_code=400, detail=f"Invalid response for {ticker}")
        return data["Time Series (Daily)"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stock API error: {str(e)}")


# --- Helper: Fetch news from NewsAPI ---
def fetch_news(ticker: str):
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": ticker,
        "sortBy": "publishedAt",
        "apiKey": NEWS_KEY,
        "language": "en",
        "pageSize": 5
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        articles = response.json().get("articles", [])
        return [
            {"title": a.get("title"), "source": a.get("source", {}).get("name")}
            for a in articles
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"News API error: {str(e)}")


# --- Credit scoring logic (dummy example for now) ---
def calculate_credit_score(stock_data: dict) -> float:
    df = pd.DataFrame.from_dict(stock_data, orient="index", dtype=float)
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    # Example scoring logic: recent volatility → lower score
    df["close"] = df["4. close"]
    recent = df.tail(20)["close"]
    volatility = recent.std()
    base_score = 85.0
    score = max(0, min(100, base_score - volatility / 2))
    return score


# --- API Endpoint ---
@app.get("/score/{ticker}")
def get_credit_score(ticker: str):
    try:
        stock_data = fetch_stock_data(ticker)
        score = calculate_credit_score(stock_data)
        news = fetch_news(ticker)

        explanation = {
            "Volatility": -0.5,
            "Base Score": 85,
            "Recent Performance": 1.2
        }

        return {
            "ticker": ticker,
            "credit_score": score,
            "model_features": {"volatility": "Recent std dev of returns"},
            "explanation": explanation,
            "latest_news": news
        }
    except HTTPException as http_err:
        raise http_err
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
