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
    # Define the API endpoint
    API_URL = f"http://127.0.0.1:8000/score/{selected_ticker}"
    
    try:
        # Call the API
        response = requests.get(API_URL)
        data = response.json()

        if response.status_code == 200:
            # --- Main Content ---
            st.header(f"Credit Score for {data['ticker']}")

            # Create two columns for the score and key features
            col1, col2 = st.columns(2)

            with col1:
                # Display the credit score with a color-coded metric
                score = data['credit_score']
                st.metric(
                    label="Creditworthiness Score",
                    value=f"{score:.2f} / 100",
                    delta=f"{score - 80:.2f} vs. Strong Threshold (80)", # Example delta
                    delta_color="normal" if score > 80 else "inverse"
                )

                # Display the raw features the model used
                st.subheader("Model Input Features")
                features_df = pd.DataFrame([data['model_features']])
                st.dataframe(features_df)

            with col2:
                # Display the feature explanation chart
                st.subheader("What's Driving the Score?")
                
                explanation_df = pd.DataFrame(
                    data['explanation'].items(),
                    columns=['Feature', 'Contribution']
                ).set_index('Feature')

                # Create separate columns for positive and negative contributions
                explanation_df['Positive'] = explanation_df['Contribution'].apply(lambda x: x if x > 0 else 0)
                explanation_df['Negative'] = explanation_df['Contribution'].apply(lambda x: x if x < 0 else 0)

                # Plot the two new columns. Streamlit will stack them, but since one is always 0,
                # it will look like a single bar colored correctly.
                st.bar_chart(explanation_df[['Positive', 'Negative']], color=['#008000', '#FF0000'])
                
                st.write("""
                - **Green bars (Positive)** are features that increased the credit score (reduced perceived risk).
                - **Red bars (Negative)** are features that decreased the credit score (increased perceived risk).
                """)
            
            # Display latest news in an expander
            st.subheader("Relevant News Headlines")
            with st.expander("Click to see the latest news articles"):
                for article in data['latest_news']:
                    st.write(f"- **{article['title']}** *(Source: {article['source']})*")
        
        else:
            st.error(f"Error from API: {data.get('error', 'Unknown error')}")
            
    except requests.exceptions.ConnectionError:
        st.error("Connection Error: Could not connect to the backend API. Is the uvicorn server running?")