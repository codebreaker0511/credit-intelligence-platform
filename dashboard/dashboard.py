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
                explanation_df = pd.DataFrame(
                    data['explanation'].items(),
                    columns=['Feature', 'Contribution']
                )
                
                # --- THIS IS THE CORRECTED GRAPH CODE ---
                # Add a color column based on the value
                explanation_df['Color'] = ['#008000' if x > 0 else '#FF0000' for x in explanation_df['Contribution']]
                
                # Use the new color column in the chart
                st.bar_chart(
                    explanation_df.set_index('Feature'),
                    y='Contribution',
                    color='Color'
                )
                st.write("Positive values (green) increase the score (lower risk), while negative values (red) decrease it (higher risk).")
            
            st.subheader("Relevant News Headlines")
            with st.expander("Click to see the latest news articles"):
                for article in data['latest_news']:
                    st.write(f"- **{article['title']}** *(Source: {article['source']})*")
        
        else:
            st.error(f"Error from API: {data.get('error', 'Unknown error')}")
            
    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Could not connect to the backend API. Is the uvicorn server running?")