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
    """
    Fetches historical OHLCV data for the given tickers from Yahoo Finance.
    """
    print("Fetching historical stock data (OHLCV)...")
    # Fetch data for the last 5 years
    data = yf.download(tickers, period="5y", auto_adjust=True)
    
    # The downloaded data has multi-level columns ('Open', 'AAPL'), ('Close', 'AAPL'), etc.
    # We need to restructure it into a "long" format.
    
    # "Stack" the Ticker level from columns into the index
    data = data.stack()

    # Reset the index to turn 'Date' and 'Ticker' from index levels into columns
    data.reset_index(inplace=True)

    # Make column names lowercase for consistency
    data.columns = data.columns.str.lower()
    
    print(f"Successfully fetched {len(data)} rows of stock data.")
    return data

# --- 2. Fetch Structured Data 2 (Macroeconomic) ---
def fetch_macro_data():
    """Fetches multiple macroeconomic indicators from FRED."""
    print("Fetching macroeconomic data...")

    # Define the start date and the list of FRED symbols
    start_date = '2010-01-01'
    macro_symbols = {
        'DGS10': 'treasury_10y_rate',
        'VIXCLS': 'vix_close',
        'FEDFUNDS': 'fed_funds_rate'
    }

    # Fetch all symbols at once
    macro_data = web.DataReader(list(macro_symbols.keys()), 'fred', start_date)

    # Rename columns to be more descriptive
    macro_data.rename(columns=macro_symbols, inplace=True)

    macro_data.reset_index(inplace=True)
    macro_data.rename(columns={'DATE': 'Date'}, inplace=True)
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
                "ticker": ticker,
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