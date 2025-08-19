import pandas as pd
import xgboost as xgb
import shap
import pickle
from sqlalchemy import create_engine
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import pandas_ta as ta
from transformers import pipeline # <-- NEW IMPORT

# --- 1. SETUP & MODEL/PIPELINE LOADING ---

app = FastAPI(
    title="Explainable Credit Intelligence API",
    description="API to serve real-time credit scores and explanations."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold the loaded models
model = None
explainer = None
sentiment_pipeline = None

@app.on_event("startup")
def load_models():
    """Load all models and pipelines once on server startup."""
    global model, explainer, sentiment_pipeline
    try:
        model = xgb.XGBClassifier()
        model.load_model("backend/credit_model.xgb")
        
        with open("backend/shap_explainer.pkl", "rb") as f:
            explainer = pickle.load(f)
            
        # Load the sentiment analysis pipeline on startup
        sentiment_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        
        print("Model, explainer, and sentiment pipeline loaded successfully.")
    except Exception as e:
        print(f"Error loading models or pipeline: {e}")

# Connect to the database
DATABASE_URL = "sqlite:///credit_data.db"
engine = create_engine(DATABASE_URL)


def get_latest_features(ticker: str):
    """
    Fetches the most recent data for a given ticker from the database
    and engineers the features required by the model.
    """
    query = f"SELECT * FROM stock_prices WHERE Ticker = '{ticker}' ORDER BY date DESC LIMIT 250"
    stock_df = pd.read_sql(query, engine, index_col='date', parse_dates=['date'])
    stock_df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
    stock_df.sort_index(inplace=True)
    
    macro_df = pd.read_sql("SELECT * FROM macro_data ORDER BY Date DESC LIMIT 250", engine, index_col='Date', parse_dates=['Date'])
    
    news_query = f"SELECT * FROM news_articles WHERE ticker = '{ticker}' ORDER BY publishedAt DESC LIMIT 10"
    news_df = pd.read_sql(news_query, engine, parse_dates=['publishedAt'])

    df = pd.merge(stock_df, macro_df, left_index=True, right_index=True, how='left').ffill()

    df['rsi_14'] = ta.rsi(df['Close'], length=14)
    df['atr_14'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
    df['ma_50'] = ta.sma(df['Close'], length=50)
    df['ma_200'] = ta.sma(df['Close'], length=200)
    df['ma_diff'] = df['ma_50'] - df['ma_200']
    
    # --- THIS IS THE CORRECTED SENTIMENT LOGIC ---
    live_sentiment_score = 0.0
    if not news_df.empty and sentiment_pipeline:
        sentiments = sentiment_pipeline(news_df['title'].tolist())
        # Correctly apply positive/negative value based on label
        scores = [s['score'] if s['label'] == 'POSITIVE' else -s['score'] for s in sentiments]
        if scores:
            live_sentiment_score = sum(scores) / len(scores)

    df['sentiment_score'] = live_sentiment_score
    
    latest_features = df.dropna().tail(1)
    return latest_features, news_df

# --- 3. API ENDPOINT ---
# (Your @app.get("/score/{ticker}") function remains the same, no changes needed there)

# --- 3. API ENDPOINT ---

@app.get("/score/{ticker}")
def get_credit_score(ticker: str):
    """
    Generates a credit score and explanation for a given company ticker.
    """
    if model is None or explainer is None:
        return {"error": "Model not loaded. Please check server logs."}

    # 1. Get the latest features for the requested ticker
    latest_features, latest_news = get_latest_features(ticker.upper())
    
    if latest_features.empty:
        return {"error": f"Not enough data to generate a score for {ticker}."}

    # 2. Define the feature set for the model
    features_for_model = ['sentiment_score', 'treasury_10y_rate', 'vix_close', 'fed_funds_rate', 'rsi_14', 'atr_14', 'ma_diff']
    X = latest_features[features_for_model]

    # 3. Predict the probability of a "high risk" event
    risk_probability = model.predict_proba(X)[0][1]
    
    # Our "credit score" is the inverse of risk (1 - probability of risk)
    credit_score = (1 - risk_probability) * 100

    # 4. Get SHAP values for explanation
    shap_values = explainer.shap_values(X)
    
    # 5. CONVERT NUMPY TYPES TO STANDARD PYTHON TYPES FOR JSON
    # Convert explanation values to standard floats
    explanation = {feature: float(round(value, 4)) for feature, value in zip(X.columns, shap_values[0])} # <-- MODIFIED

    # Convert model features to standard floats
    model_features_dict = X.to_dict('records')[0]
    sanitized_features = {key: float(value) for key, value in model_features_dict.items()} # <-- NEW

    return {
        "ticker": ticker.upper(),
        "credit_score": float(round(credit_score, 2)), # <-- MODIFIED
        "explanation": explanation,
        "model_features": sanitized_features, # <-- MODIFIED
        "latest_news": latest_news.to_dict('records')
    }