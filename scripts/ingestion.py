import os
import pandas as pd
import yfinance as yf
import requests
from sqlalchemy import create_engine
from dotenv import load_dotenv
from datetime import datetime, timedelta
import pandas_datareader.data as web # <-- NEW IMPORT

# --- Configuration ---
# Load environment variables from .env file
load_dotenv()

# List of company tickers we are interested in
TICKERS = ["AAPL", "TSLA", "JNJ", "JPM", "XOM"]

# Get NewsAPI Key from environment variables
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
if not NEWS_API_KEY:
    raise ValueError("NEWS_API_KEY not found in .env file. Please add it.")

# Database setup
DATABASE_URL = "sqlite:///credit_data.db" # Create the db in the root folder
engine = create_engine(DATABASE_URL)

# --- 1. Fetch Structured Data 1 (Stock Prices) ---
def fetch_stock_data(tickers):
    """Fetches historical stock data for the given tickers from Yahoo Finance."""
    print("Fetching historical stock data...")
    # Fetch data for the last 5 years
    data = yf.download(tickers, period="5y", auto_adjust=True)
    
    # We only need the closing prices for this example
    stock_prices = data['Close']
    
    # Reset index to make 'Date' a column and melt the dataframe
    stock_prices = stock_prices.reset_index()
    stock_prices = stock_prices.melt(id_vars="Date", var_name="Ticker", value_name="Close")
    
    print(f"Successfully fetched {len(stock_prices)} rows of stock data.")
    return stock_prices

# --- 2. Fetch Structured Data 2 (Macroeconomic) ---
def fetch_macro_data():
    """Fetches 10-Year Treasury Rate from FRED."""
    print("Fetching macroeconomic data (10-Year Treasury Rate)...")
    # Set start date for the data
    start_date = '2010-01-01'
    # DGS10 is the symbol for the 10-Year Treasury Rate
    macro_data = web.DataReader('DGS10', 'fred', start_date)
    macro_data.reset_index(inplace=True)
    macro_data.rename(columns={'DATE': 'Date', 'DGS10': 'treasury_10y_rate'}, inplace=True)
    print("Successfully fetched macro data.")
    return macro_data

# --- 3. Fetch Unstructured Data (News Headlines) ---
def fetch_news_data(tickers, api_key):
    """Fetches recent news headlines for the given tickers from NewsAPI."""
    print("Fetching news headlines...")
    all_news = []
    # Fetch news from the last 30 days
    from_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')

    for ticker in tickers:
        print(f"  - Fetching news for {ticker}")
        url = (f'https://newsapi.org/v2/everything?'
               f'q="{ticker}"&' # Using ticker as the search query
               f'from={from_date}&'
               f'sortBy=publishedAt&'
               f'apiKey={api_key}')
        
        response = requests.get(url)
        if response.status_code != 200:
            print(f"    Failed to fetch news for {ticker}. Status: {response.status_code}")
            continue

        articles = response.json().get("articles", [])
        
        for article in articles:
            all_news.append({
                "Ticker": ticker,
                "publishedAt": article["publishedAt"],
                "title": article["title"],
                "source": article["source"]["name"]
            })

    news_df = pd.DataFrame(all_news)
    # Convert publishedAt to datetime objects
    news_df['publishedAt'] = pd.to_datetime(news_df['publishedAt'])
    
    print(f"Successfully fetched {len(news_df)} news articles.")
    return news_df

# --- 4. Save Data to Database ---
def save_to_db(df, table_name, db_engine):
    """Saves a DataFrame to a specified table in the SQLite database."""
    print(f"Saving data to table: {table_name}...")
    try:
        # Use 'replace' to overwrite the table if it exists. Good for hackathons.
        df.to_sql(table_name, db_engine, if_exists='replace', index=False)
        print(f"  Successfully saved to {table_name}.")
    except Exception as e:
        print(f"  Error saving to {table_name}: {e}")

# --- Main Execution ---
if __name__ == "__main__":
    print("--- Starting Data Ingestion Pipeline ---")
    
    # Step 1: Fetch stock data
    stock_df = fetch_stock_data(TICKERS)
    
    # Step 2: Fetch news data
    news_df = fetch_news_data(TICKERS, NEWS_API_KEY)
    
    # Step 3: Fetch macro data
    macro_df = fetch_macro_data()

    # Step 4: Save all dataframes to the database
    if not stock_df.empty:
        save_to_db(stock_df, "stock_prices", engine)
    
    if not news_df.empty:
        save_to_db(news_df, "news_articles", engine)

    if not macro_df.empty:
        save_to_db(macro_df, "macro_data", engine)

    print("--- Data Ingestion Pipeline Finished ---")