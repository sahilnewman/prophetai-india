import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="ProphetAI India", page_icon="🏙️", layout="wide")
st.title("🏙️ ProphetAI India")
st.caption("AI-assisted residential property price forecasting — experimental demonstration")

with st.sidebar:
    st.header("Forecast settings")
    city = st.selectbox("City", ["Mumbai","Pune","Hyderabad","Chennai","Bangalore","Delhi NCR",
        "Gurgaon","Noida","Chandigarh","Nagpur","Kolkata","Ahmedabad","Jaipur"])
    bhk = st.selectbox("BHK", [1,2,3,4,5], index=1)
    year = st.slider("Target year", 2025, 2045, 2029)
    area = st.number_input("Area (sq. ft.)", min_value=250, max_value=10000, value=1100, step=50)
    model = st.selectbox("Forecast model", ["ensemble", "prophet", "xgboost"])

tab1, tab2 = st.tabs(["Natural-language agent", "Structured forecast"])
with tab1:
    question = st.text_input("Ask a question", "I want to buy a 2 BHK flat in Hyderabad in 2029 around 1100 sqft. How much will it cost?")
    if st.button("Ask ProphetAI", type="primary"):
        try:
            r = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=180)
            r.raise_for_status()
            result = r.json()
            st.metric("Estimated total price", f"₹{result['estimated_total_price_inr']:,.0f}")
            st.metric("Estimated price / sq. ft.", f"₹{result['predicted_price_per_sqft_inr']:,.0f}")
            st.json(result)
        except Exception as e:
            st.error(f"Request failed: {e}")

with tab2:
    if st.button("Generate forecast", type="primary"):
        try:
            payload = {"city": city, "bhk": bhk, "target_year": year, "area_sqft": area, "model": model}
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=180)
            r.raise_for_status()
            result = r.json()
            c1, c2 = st.columns(2)
            c1.metric("Estimated total price", f"₹{result['estimated_total_price_inr']:,.0f}")
            c2.metric("Price per sq. ft.", f"₹{result['predicted_price_per_sqft_inr']:,.0f}")
            st.json(result)
        except Exception as e:
            st.error(f"Request failed: {e}")

st.warning("Synthetic demo data only. Not a valuation, market quote, guarantee, or financial advice.")
