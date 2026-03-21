import streamlit as st
import pandas as pd
import requests

API_URL = "http://127.0.0.1:8000/predict"

# ---------------- SESSION STATE ----------------
if "result" not in st.session_state:
    st.session_state.result = None
if "filter_choice" not in st.session_state:
    st.session_state.filter_choice = "All"
if "search_id" not in st.session_state:
    st.session_state.search_id = 0

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("📉 Customer Churn Prediction Dashboard")
st.write("Upload customer data (CSV) to predict churn risk and take business actions.")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("📄 Uploaded Data (Preview)")
    st.dataframe(df.head())

    # --------- PREDICT BUTTON ---------
    if st.button("🔍 Predict Churn"):

        # CASE 1: Predictions already exist in file
        required_cols = {"risk_level", "churn_probability", "top_churn_reasons"}
        if required_cols.issubset(df.columns):
            st.success("Predictions already present in uploaded file")
            st.session_state.result = df
            st.session_state.filter_choice = "All"
            st.session_state.search_id = int(df.index[0])

        # CASE 2: Raw data → Call FastAPI
        else:
            with st.spinner("Predicting churn risk..."):
                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "text/csv"
                    )
                }
                try:
                    response = requests.post(API_URL, files=files)
                    if response.status_code == 200:
                        st.session_state.result = pd.DataFrame(response.json())
                        st.session_state.filter_choice = "All"
                        st.session_state.search_id = int(st.session_state.result.index[0])
                    else:
                        st.error(f"❌ API Error: {response.status_code}")
                        st.text(response.text)
                except Exception as e:
                    st.error(f"❌ Could not connect to API: {e}")
                    st.info("Make sure FastAPI server is running: python -m uvicorn api.main:app --reload --port 8000")

# ================= DASHBOARD =================
if st.session_state.result is not None:
    result = st.session_state.result

    # ---------------- EXECUTIVE SUMMARY ----------------
    high_risk_df = result[result["risk_level"] == "High"]
    churn_rate = (result["risk_level"] == "High").mean() * 100

    st.info(f"""
📌 **Executive Summary**
- Total customers analyzed: {len(result)}
- High-risk customers: {len(high_risk_df)}
- Estimated churn rate: {churn_rate:.2f}%
""")

    # ---------------- FILTER BUTTONS ----------------
    st.subheader("📊 Risk Overview (Click to Filter)")
    high_cnt = (result["risk_level"] == "High").sum()
    med_cnt  = (result["risk_level"] == "Medium").sum()
    low_cnt  = (result["risk_level"] == "Low").sum()

    c1, c2, c3, c4 = st.columns(4)
    if c1.button(f"📋 All ({len(result)})"):
        st.session_state.filter_choice = "All"
    if c2.button(f"🔴 High ({high_cnt})"):
        st.session_state.filter_choice = "High"
    if c3.button(f"🟠 Medium ({med_cnt})"):
        st.session_state.filter_choice = "Medium"
    if c4.button(f"🟢 Low ({low_cnt})"):
        st.session_state.filter_choice = "Low"

    # ---------------- APPLY FILTER ----------------
    if st.session_state.filter_choice == "All":
        filtered_df = result
    else:
        filtered_df = result[result["risk_level"] == st.session_state.filter_choice]

    st.subheader("📋 Customer List")
    st.dataframe(filtered_df)

    # ---------------- SEARCH CUSTOMER ----------------
    st.subheader("🔍 Search Customer by Index")
    search_id = st.number_input(
        "Customer index",
        min_value=int(result.index.min()),
        max_value=int(result.index.max()),
        value=int(st.session_state.search_id),
        step=1
    )
    st.session_state.search_id = search_id
    st.dataframe(result.loc[[search_id]])

    if "risk_level" in result.columns:
        st.write("🧠 **Churn Explanation**")
        st.write("Risk Level:", result.loc[search_id, "risk_level"])
        st.write("Churn Probability:", result.loc[search_id, "churn_probability"])
        if "top_churn_reasons" in result.columns:
            st.write("Top Reasons:", result.loc[search_id, "top_churn_reasons"])

    # ---------------- CHART ----------------
    st.subheader("📊 Customer Risk Distribution")
    st.bar_chart(filtered_df["risk_level"].value_counts())

    # ---------------- DOWNLOAD ----------------
    st.subheader("⬇️ Download Results")
    csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Results",
        csv,
        "churn_predictions.csv",
        "text/csv"
    )
