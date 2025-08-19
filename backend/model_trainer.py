import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import xgboost as xgb
import shap
import pickle
from sklearn.model_selection import train_test_split
from transformers import pipeline
import pandas_ta as ta # <-- NEW IMPORT

# --- Configuration ---
DATABASE_URL = "sqlite:///credit_data.db"
MODEL_PATH = "backend/credit_model.xgb"
EXPLAINER_PATH = "backend/shap_explainer.pkl"

# --- 1. Load Data ---
def load_data(db_engine):
    """Loads all data tables from the database."""
    print("Loading data from database...")
    stock_prices_df = pd.read_sql("SELECT * FROM stock_prices", db_engine)
    news_articles_df = pd.read_sql("SELECT * FROM news_articles", db_engine)
    macro_data_df = pd.read_sql("SELECT * FROM macro_data", db_engine)

    # Convert date columns to datetime objects, using lowercase names
    stock_prices_df['date'] = pd.to_datetime(stock_prices_df['date']) # <-- CHANGED
    news_articles_df['publishedAt'] = pd.to_datetime(news_articles_df['publishedAt'])
    macro_data_df['Date'] = pd.to_datetime(macro_data_df['Date'])
    
    print("Data loaded successfully.")
    return stock_prices_df, news_articles_df, macro_data_df

def engineer_features(stock_df, news_df, macro_df):
    """Performs sentiment analysis and merges all data sources to create features."""
    print("Starting feature engineering...")

    # Part A: NLP for Sentiment Analysis
    print("  - Performing sentiment analysis...")
    sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    news_df = news_df.sort_values('publishedAt', ascending=False).groupby('ticker').head(500)
    sentiments = sentiment_pipeline(news_df['title'].tolist())
    news_df['sentiment_score'] = [s['score'] if s['label'] == 'POSITIVE' else -s['score'] for s in sentiments]
    daily_sentiment = news_df.groupby([news_df['publishedAt'].dt.date, 'ticker'])['sentiment_score'].mean().reset_index()
    daily_sentiment.rename(columns={'publishedAt': 'date'}, inplace=True)
    daily_sentiment['date'] = pd.to_datetime(daily_sentiment['date'])

    # Part B: Combine All Data Sources
    print("  - Combining all data sources...")
    macro_df.rename(columns={'Date': 'date'}, inplace=True)
    df = pd.merge(stock_df, daily_sentiment, on=['date', 'ticker'], how='left')
    df = pd.merge(df, macro_df, on='date', how='left').ffill()
    df.sort_values(['ticker', 'date'], inplace=True)

    # Part C: Create Technical Features using pandas-ta
    print("  - Creating advanced technical features for each company...")
    df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
    
    # Group by ticker and apply the functions. This is cleaner than a loop.
    df['rsi_14'] = df.groupby('ticker')['Close'].transform(lambda x: ta.rsi(x, length=14))
    df['ma_50'] = df.groupby('ticker')['Close'].transform(lambda x: ta.sma(x, length=50))
    df['ma_200'] = df.groupby('ticker')['Close'].transform(lambda x: ta.sma(x, length=200))
    
    # ATR needs multiple columns, so we apply it carefully
    df['atr_14'] = df.groupby('ticker').apply(lambda x: ta.atr(x['High'], x['Low'], x['Close'], length=14)).reset_index(level=0, drop=True)
    
    df['ma_diff'] = df['ma_50'] - df['ma_200']
    
    # Part D: Define the Target Variable
    df['future_min_price_30d'] = df.groupby('ticker')['Close'].transform(lambda x: x.rolling(window=30, min_periods=1).min().shift(-30))
    df['price_drop_pct'] = (df['future_min_price_30d'] - df['Close']) / df['Close']
    df['target'] = (df['price_drop_pct'] < -0.10).astype(int)
    
    print("Feature engineering complete.")
    return df

# --- 3. Train Model and Explainer ---
def train_model(df):
    """Trains an XGBoost model and creates a SHAP explainer."""
    print("Training XGBoost model...")
    
    # Define our NEW, more powerful feature set
    features = [
        'sentiment_score', 
        'treasury_10y_rate', 
        'vix_close',
        'fed_funds_rate',
        'rsi_14', 
        'atr_14', 
        'ma_diff'
    ]
    
    # --- NEW, SMARTER CLEANUP ---
    # Select only the columns we need for the model (features + target)
    model_df = df[features + ['target']].copy()
    
    # Now, drop rows with NaNs only from this smaller, relevant DataFrame
    model_df.dropna(inplace=True)
    
    X = model_df[features]
    y = model_df['target']
    # --- END OF NEW CLEANUP ---

    # Check if we have enough data to train
    if len(X) == 0:
        raise ValueError("After cleaning, there is no data left to train the model. Check feature engineering.")

    # Split data for training and testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train the model
    model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', use_label_encoder=False)
    model.fit(X_train, y_train)

    print("Model training complete.")
    
    print("Creating SHAP explainer...")
    explainer = shap.TreeExplainer(model)
    print("SHAP explainer created.")

    return model, explainer

# --- Main Execution ---
if __name__ == "__main__":
    db_engine = create_engine(DATABASE_URL)
    
    stock_prices, news_articles, macro_data = load_data(db_engine) # <-- MODIFIED
    
    if stock_prices.empty or news_articles.empty:
        print("No data found. Exiting.")
    else:
        featured_data = engineer_features(stock_prices, news_articles, macro_data) # <-- MODIFIED
        
        credit_model, shap_explainer = train_model(featured_data)
        
        print(f"Saving model to {MODEL_PATH}...")
        credit_model.save_model(MODEL_PATH)
        
        print(f"Saving explainer to {EXPLAINER_PATH}...")
        with open(EXPLAINER_PATH, 'wb') as f:
            pickle.dump(shap_explainer, f)
            
        print("Model and explainer saved successfully. Day 2 is complete!")