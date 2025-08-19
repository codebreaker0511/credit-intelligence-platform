import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import xgboost as xgb
import shap
import pickle
from sklearn.model_selection import train_test_split
from transformers import pipeline

# --- Configuration ---
DATABASE_URL = "sqlite:///credit_data.db"
MODEL_PATH = "backend/credit_model.xgb"
EXPLAINER_PATH = "backend/shap_explainer.pkl"

# --- 1. Load Data ---
def load_data(db_engine):
    """Loads all data tables from the database.""" # <-- MODIFIED
    print("Loading data from database...")
    stock_prices_df = pd.read_sql("SELECT * FROM stock_prices", db_engine)
    news_articles_df = pd.read_sql("SELECT * FROM news_articles", db_engine)
    macro_data_df = pd.read_sql("SELECT * FROM macro_data", db_engine) # <-- NEW

    # Convert date columns to datetime objects
    stock_prices_df['Date'] = pd.to_datetime(stock_prices_df['Date'])
    news_articles_df['publishedAt'] = pd.to_datetime(news_articles_df['publishedAt'])
    macro_data_df['Date'] = pd.to_datetime(macro_data_df['Date']) # <-- NEW
    
    print("Data loaded successfully.")
    return stock_prices_df, news_articles_df, macro_data_df # <-- MODIFIED

# --- 2. Feature Engineering & NLP ---
def engineer_features(stock_df, news_df, macro_df): # <-- MODIFIED
    """Performs sentiment analysis and merges all data sources to create features."""
    print("Starting feature engineering...")
    
    # Part A: NLP for Sentiment Analysis
    print("  - Performing sentiment analysis on news headlines...")
    sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    news_df = news_df.sort_values('publishedAt', ascending=False).groupby('Ticker').head(500)
    sentiments = sentiment_pipeline(news_df['title'].tolist())
    news_df['sentiment_score'] = [s['score'] if s['label'] == 'POSITIVE' else -s['score'] for s in sentiments]
    daily_sentiment = news_df.groupby([news_df['publishedAt'].dt.date, 'Ticker'])['sentiment_score'].mean().reset_index()
    daily_sentiment.rename(columns={'publishedAt': 'Date'}, inplace=True)
    daily_sentiment['Date'] = pd.to_datetime(daily_sentiment['Date'])
    
    # Part B: Combine All Data Sources
    print("  - Combining stock, sentiment, and macro data...")
    df = pd.merge(stock_df, daily_sentiment, on=['Date', 'Ticker'], how='left')
    
    # Merge macro data - forward-fill to apply the latest rate to subsequent days
    df = pd.merge(df, macro_df, on='Date', how='left').fillna(method='ffill')
    
    # Sort data to ensure correct rolling calculations
    df.sort_values(['Ticker', 'Date'], inplace=True)
    
    # Part C: Create Technical Features
    print("  - Creating technical features...")
    df['volatility_30d'] = df.groupby('Ticker')['Close'].transform(lambda x: x.pct_change().rolling(window=30).std())
    df['price_change_30d'] = df.groupby('Ticker')['Close'].transform(lambda x: x.pct_change(periods=30))
    
    # Part D: Define the Target Variable
    df['future_min_price_30d'] = df.groupby('Ticker')['Close'].transform(lambda x: x.rolling(window=30, min_periods=1).min().shift(-30))
    df['price_drop_pct'] = (df['future_min_price_30d'] - df['Close']) / df['Close']
    df['target'] = (df['price_drop_pct'] < -0.10).astype(int)
    
    # Clean up data
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=['volatility_30d', 'price_change_30d', 'target', 'treasury_10y_rate'], inplace=True) # <-- MODIFIED
    
    print("Feature engineering complete.")
    return df

# --- 3. Train Model and Explainer ---
def train_model(df):
    """Trains an XGBoost model and creates a SHAP explainer."""
    print("Training XGBoost model...")
    
    # Define features (X) and target (y)
    features = ['Close', 'sentiment_score', 'volatility_30d', 'price_change_30d', 'treasury_10y_rate'] # <-- MODIFIED
    X = df[features]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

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