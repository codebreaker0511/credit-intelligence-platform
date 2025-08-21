# modeltrainer.py
import pandas as pd
import numpy as np
import shap
import pickle
import xgboost as xgb
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from transformers import pipeline
import pandas_ta as ta
import os

# --- Configuration ---
DATABASE_URL = "sqlite:///credit_data.db"
MODEL_PATH = "backend/credit_model.xgb"
EXPLAINER_PATH = "backend/shap_explainer.pkl"

# --- 1. Load Data ---
def load_data(db_engine):
    """Load stock prices, news, and macro data from the database."""
    try:
        print("Loading data from database...")
        stock_prices_df = pd.read_sql("SELECT * FROM stock_prices", db_engine)
        news_articles_df = pd.read_sql("SELECT * FROM news_articles", db_engine)
        macro_data_df = pd.read_sql("SELECT * FROM macro_data", db_engine)

        # Convert to datetime
        stock_prices_df["date"] = pd.to_datetime(stock_prices_df["date"])
        news_articles_df["publishedAt"] = pd.to_datetime(news_articles_df["publishedAt"])
        macro_data_df["Date"] = pd.to_datetime(macro_data_df["Date"])

        print("Data loaded successfully.")
        return stock_prices_df, news_articles_df, macro_data_df
    except Exception as e:
        raise RuntimeError(f"Error loading data: {e}")

# --- 2. Feature Engineering ---
def engineer_features(stock_df, news_df, macro_df):
    """Perform sentiment analysis + create technical and macro features."""
    print("Starting feature engineering...")

    # A. Sentiment analysis
    print("  - Performing sentiment analysis...")
    try:
        sentiment_pipeline = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        news_df = news_df.sort_values("publishedAt", ascending=False).groupby("ticker").head(500)
        sentiments = sentiment_pipeline(news_df["title"].tolist())
        news_df["sentiment_score"] = [
            s["score"] if s["label"] == "POSITIVE" else -s["score"] for s in sentiments
        ]
        daily_sentiment = (
            news_df.groupby([news_df["publishedAt"].dt.date, "ticker"])["sentiment_score"]
            .mean()
            .reset_index()
        )
        daily_sentiment.rename(columns={"publishedAt": "date"}, inplace=True)
        daily_sentiment["date"] = pd.to_datetime(daily_sentiment["date"])
    except Exception as e:
        raise RuntimeError(f"Error during sentiment analysis: {e}")

    # B. Merge all sources
    print("  - Combining stock, news, and macro data...")
    macro_df.rename(columns={"Date": "date"}, inplace=True)
    df = pd.merge(stock_df, daily_sentiment, on=["date", "ticker"], how="left")
    df = pd.merge(df, macro_df, on="date", how="left").ffill()
    df.sort_values(["ticker", "date"], inplace=True)

    # C. Technical indicators
    print("  - Creating technical indicators...")
    df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        },
        inplace=True,
    )
    df["rsi_14"] = df.groupby("ticker")["Close"].transform(lambda x: ta.rsi(x, length=14))
    df["ma_50"] = df.groupby("ticker")["Close"].transform(lambda x: ta.sma(x, length=50))
    df["ma_200"] = df.groupby("ticker")["Close"].transform(lambda x: ta.sma(x, length=200))
    df["atr_14"] = (
        df.groupby("ticker", group_keys=False)
        .apply(lambda g: ta.atr(g["High"], g["Low"], g["Close"], length=14))
        .reset_index(level=0, drop=True)
    )
    df["ma_diff"] = df["ma_50"] - df["ma_200"]

    # D. Target variable
    df["future_min_price_30d"] = (
        df.groupby("ticker")["Close"].transform(
            lambda x: x.rolling(window=30, min_periods=1).min().shift(-30)
        )
    )
    df["price_drop_pct"] = (df["future_min_price_30d"] - df["Close"]) / df["Close"]
    df["target"] = (df["price_drop_pct"] < -0.10).astype(int)

    print("Feature engineering complete.")
    return df

# --- 3. Train Model ---
def train_model(df):
    """Train XGBoost classifier and return model + SHAP explainer."""
    print("Training model...")

    features = [
        "sentiment_score",
        "treasury_10y_rate",
        "vix_close",
        "fed_funds_rate",
        "rsi_14",
        "atr_14",
        "ma_diff",
    ]

    # Use only relevant cols
    model_df = df[features + ["target"]].copy()
    model_df.dropna(inplace=True)

    if model_df.empty:
        raise ValueError("No data available for training after cleaning.")

    X = model_df[features]
    y = model_df["target"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train XGBoost
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        base_score=0.5,
    )
    model.fit(X_train, y_train)

    print("Model training complete.")

    # SHAP explainer
    print("Creating SHAP explainer...")
    explainer = shap.TreeExplainer(model)

    return model, explainer

# --- 4. Save Artifacts ---
def save_artifacts(model, explainer):
    """Save model and SHAP explainer to disk."""
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    print(f"Saving model to {MODEL_PATH}...")
    model.save_model(MODEL_PATH)

    print(f"Saving explainer to {EXPLAINER_PATH}...")
    with open(EXPLAINER_PATH, "wb") as f:
        pickle.dump(explainer, f)

    print("Artifacts saved successfully.")

# --- Main ---
if __name__ == "__main__":
    print("=== Model Training Pipeline Started ===")

    db_engine = create_engine(DATABASE_URL)
    stock_prices, news_articles, macro_data = load_data(db_engine)

    if stock_prices.empty or news_articles.empty or macro_data.empty:
        print("Database tables are empty. Exiting...")
    else:
        df = engineer_features(stock_prices, news_articles, macro_data)
        model, explainer = train_model(df)
        save_artifacts(model, explainer)

    print("=== Model Training Pipeline Finished ===")
