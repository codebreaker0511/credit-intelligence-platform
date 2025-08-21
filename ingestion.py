import os
import pandas as pd
import yfinance as yf
import requests
from sqlalchemy import create_engine
from dotenv import load_dotenv
from datetime import datetime, timedelta
import pandas_datareader.data as web

# --- Configuration ---
load_dotenv()

TICKERS = ["AAPL", "TSLA", "JNJ", "JPM", "XOM"]

# Load API key
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
if not NEWS_API_KEY:
    raise RuntimeError("NEWS_API_KEY not found in .env file. Please add it.")

# Database
DATABASE_URL = "sqlite:///credit_data.db"
engine = create_engine(DATABASE_URL)


# --- 1. Fetch Stock Prices ---
def fetch_stock_data(tickers):
    """Fetch OHLCV data for tickers from Yahoo Finance."""
    print("Fetching historical stock data (OHLCV)...")
    data = yf.download(tickers, period="5y", auto_adjust=True)

    # Reshape from wide to long
    data = data.stack(level=1).rename_axis(['date', 'ticker']).reset_index()

    # Make column names lowercase for consistency
    data.columns = data.columns.str.lower()

    print(f"  -> Retrieved {len(data)} stock price rows for {len(tickers)} tickers.")
    return data


# --- 2. Fetch Macroeconomic Data ---
def fetch_macro_data():
    """Fetch macro indicators from FRED."""
    print("Fetching macroeconomic data...")
    start_date = "2010-01-01"

    macro_symbols = {
        "DGS10": "treasury_10y_rate",
        "VIXCLS": "vix_close",
        "FEDFUNDS": "fed_funds_rate",
    }

    macro_data = web.DataReader(list(macro_symbols.keys()), "fred", start_date)
    macro_data.rename(columns=macro_symbols, inplace=True)
    macro_data.reset_index(inplace=True)
    macro_data.rename(columns={"DATE": "Date"}, inplace=True)

    print(f"  -> Retrieved {len(macro_data)} macroeconomic rows.")
    return macro_data


# --- 3. Fetch News Data ---
def fetch_news_data(tickers, api_key):
    """Fetch recent news headlines for tickers using NewsAPI."""
    print("Fetching news headlines...")
    all_news = []
    from_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

    for ticker in tickers:
        print(f"  - Fetching news for {ticker}...")
        url = (
            f"https://newsapi.org/v2/everything?"
            f'q="{ticker}"&'
            f"from={from_date}&"
            f"sortBy=publishedAt&"
            f"apiKey={api_key}"
        )

        try:
            response = requests.get(url)
            response.raise_for_status()
            articles = response.json().get("articles", [])

            for article in articles:
                all_news.append(
                    {
                        "ticker": ticker,
                        "publishedAt": article.get("publishedAt"),
                        "title": article.get("title", "No Title"),
                        "source": article.get("source", {}).get("name", "Unknown"),
                    }
                )
        except Exception as e:
            print(f"    Failed to fetch news for {ticker}: {e}")

    news_df = pd.DataFrame(all_news)
    if not news_df.empty:
        news_df["publishedAt"] = pd.to_datetime(news_df["publishedAt"])

    print(f"  -> Retrieved {len(news_df)} news articles.")
    return news_df


# --- 4. Save Data to Database ---
def save_to_db(df, table_name, db_engine):
    """Save DataFrame to SQLite table."""
    if df.empty:
        print(f"  Skipping save: {table_name} is empty.")
        return

    print(f"Saving {len(df)} rows to table: {table_name}...")
    try:
        df.to_sql(table_name, db_engine, if_exists="replace", index=False)
        print(f"  Successfully saved {len(df)} rows to {table_name}.")
    except Exception as e:
        print(f"  Error saving to {table_name}: {e}")


# --- Main Execution ---
if __name__ == "__main__":
    print("\n--- Starting Data Ingestion Pipeline ---")

    # Step 1: Stock Data
    stock_df = fetch_stock_data(TICKERS)

    # Step 2: News Data
    news_df = fetch_news_data(TICKERS, NEWS_API_KEY)

    # Step 3: Macro Data
    macro_df = fetch_macro_data()

    # Step 4: Save to DB
    save_to_db(stock_df, "stock_prices", engine)
    save_to_db(news_df, "news_articles", engine)
    save_to_db(macro_df, "macro_data", engine)

    print("--- Data Ingestion Pipeline Finished ---\n")
