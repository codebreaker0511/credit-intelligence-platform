import streamlit as st
import requests
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Real-Time Credit Intelligence",
    page_icon="💳",
    layout="wide"
)

# --- App Title ---
st.title("📊 Real-Time Explainable Credit Intelligence Platform")


# --- Sidebar for User Input ---
st.sidebar.header("Issuer Selection")
TICKERS = ["AAPL", "TSLA", "JNJ", "JPM", "XOM"]
selected_ticker = st.sidebar.selectbox("Select a company ticker:", TICKERS)


# --- Helper Function for API Call ---
def fetch_credit_data(ticker: str):
    """Fetch credit score data from backend API safely."""
    api_url = f"http://127.0.0.1:8000/score/{ticker}"
    try:
        response = requests.get(api_url, timeout=10)
        if response.status_code == 200:
            return response.json(), None
        else:
            return None, f"API Error {response.status_code}: {response.text}"
    except requests.exceptions.ConnectionError:
        return None, "❌ Could not connect to the backend API. Is the server running?"
    except requests.exceptions.Timeout:
        return None, "⏳ API request timed out."
    except Exception as e:
        return None, f"⚠️ Unexpected error: {e}"


# --- API Call and Data Display ---
if selected_ticker:
    with st.spinner("Fetching credit data..."):
        data, error = fetch_credit_data(selected_ticker)

    if error:
        st.error(error)
    elif data:
        ticker = data.get("ticker", selected_ticker)
        score = data.get("credit_score", None)

        st.header(f"Credit Score for {ticker}")

        col1, col2 = st.columns(2)

        # --- Column 1: Score & Features ---
        with col1:
            if score is not None:
                st.metric(
                    label="Creditworthiness Score",
                    value=f"{score:.2f} / 100",
                    delta=f"{score - 80:.2f} vs. Strong Threshold (80)",
                    delta_color="normal" if score >= 80 else "inverse"
                )
            else:
                st.warning("Credit score unavailable.")

            st.subheader("Model Input Features")
            features = data.get("model_features", {})
            if features:
                features_df = pd.DataFrame([features])
                st.dataframe(features_df)
            else:
                st.write("No feature data available.")

        # --- Column 2: Explanation ---
        with col2:
            st.subheader("What's Driving the Score?")
            explanation_data = data.get("explanation", {})
            if explanation_data:
                explanation_df = pd.DataFrame.from_dict(
                    explanation_data,
                    orient="index",
                    columns=["Contribution"]
                )
                st.bar_chart(explanation_df)
                st.caption(
                    "🟢 Positive values = increase score (lower risk)\n\n🔴 Negative values = decrease score (higher risk)"
                )
            else:
                st.write("Explanation data is not available.")

        # --- News Section ---
        st.subheader("📰 Relevant News Headlines")
        with st.expander("Click to see the latest news articles"):
            latest_news = data.get("latest_news", [])
            if isinstance(latest_news, list) and latest_news:
                for article in latest_news:
                    title = article.get("title", "No Title")
                    source = article.get("source", "Unknown")
                    st.write(f"- **{title}** *(Source: {source})*")
            else:
                st.write("No news articles available.")
