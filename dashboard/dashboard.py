import streamlit as st
import requests
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Real-Time Credit Intelligence",
    page_icon=" credit_score",
    layout="wide"
)

# --- App Title ---
st.title(" Real-Time Explainable Credit Intelligence Platform")

# --- Sidebar for User Input ---
st.sidebar.header("Issuer Selection")
TICKERS = ["AAPL", "TSLA", "JNJ", "JPM", "XOM"]
selected_ticker = st.sidebar.selectbox("Select a company ticker:", TICKERS)

# --- API Call and Data Display ---
if selected_ticker:
    API_URL = f"http://127.0.0.1:8000/score/{selected_ticker}"
    
    try:
        response = requests.get(API_URL)
        data = response.json()

        if response.status_code == 200:
            st.header(f"Credit Score for {data['ticker']}")
            col1, col2 = st.columns(2)

            with col1:
                score = data['credit_score']
                st.metric(
                    label="Creditworthiness Score",
                    value=f"{score:.2f} / 100",
                    delta=f"{score - 80:.2f} vs. Strong Threshold (80)",
                    delta_color="normal" if score > 80 else "inverse"
                )
                st.subheader("Model Input Features")
                features_df = pd.DataFrame([data['model_features']])
                st.dataframe(features_df)

            with col2:
                st.subheader("What's Driving the Score?")
                
                # --- THIS IS THE CORRECTED GRAPH CODE ---
                explanation_data = data.get('explanation', {})
                if explanation_data:
                    explanation_df = pd.DataFrame.from_dict(
                        explanation_data, 
                        orient='index', 
                        columns=['Contribution']
                    )
                    st.bar_chart(explanation_df)
                    st.write("Positive values increase the score (lower risk), while negative values decrease it (higher risk).")
                else:
                    st.write("Explanation data is not available.")
            
            st.subheader("Relevant News Headlines")
            with st.expander("Click to see the latest news articles"):
                # Check if 'latest_news' key exists and is a list
                latest_news = data.get('latest_news', [])
                if isinstance(latest_news, list):
                    for article in latest_news:
                        st.write(f"- **{article.get('title', 'No Title')}** *(Source: {article.get('source', 'Unknown')})*")
                else:
                    st.write("News data is not in the expected format.")
        
        else:
            st.error(f"Error from API: {data.get('error', 'Unknown error')}")
            
    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Could not connect to the backend API. Is the uvicorn server running?")
    except requests.exceptions.JSONDecodeError:
        st.error("Failed to decode API response. The backend might have crashed. Please check the backend server's command prompt for errors.")