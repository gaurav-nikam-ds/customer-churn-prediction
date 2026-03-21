import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ---- Page Config ----
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📉",
    layout="wide"
)

# ---- Load Model ----
@st.cache_resource
def load_model():
    return joblib.load("model/churn_model.pkl")

model = load_model()

# ---- Session State ----
if "result" not in st.session_state:
    st.session_state.result = None
if "filter_choice" not in st.session_state:
    st.session_state.filter_choice = "All"

# ---- Header ----
st.title("📉 Customer Churn Prediction Dashboard")
st.markdown("Upload customer data (CSV) to predict churn risk and identify who to retain.")
st.divider()

# ---- File Upload ----
uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    with st.expander("📄 Preview Uploaded Data"):
        st.dataframe(df.head(10), use_container_width=True)

    # ---- Predict Button ----
    if st.button("🔍 Run Churn Prediction", type="primary", use_container_width=True):

        # Case 1: Predictions already in file
        required_cols = {"risk_level", "churn_probability", "top_churn_reasons"}
        if required_cols.issubset(df.columns):
            st.success("✅ Pre-computed predictions detected — loading directly.")
            st.session_state.result = df

        # Case 2: Raw data → run model inference
        else:
            with st.spinner("Running model inference..."):
                try:
                    # Run prediction
                    probs = model.predict_proba(df)[:, 1]
                    predictions = (probs >= 0.5).astype(int)

                    # Risk tiers
                    def risk_label(p):
                        if p >= 0.70: return "High"
                        elif p >= 0.40: return "Medium"
                        else: return "Low"

                    result_df = df.copy()
                    result_df["churn_probability"] = probs.round(3)
                    result_df["predicted_churn"] = predictions
                    result_df["risk_level"] = [risk_label(p) for p in probs]

                    st.session_state.result = result_df
                    st.success("✅ Predictions complete!")

                except Exception as e:
                    st.error(f"❌ Prediction failed: {e}")
                    st.info("Make sure uploaded CSV columns match the model's training format.")

# ---- Dashboard ----
if st.session_state.result is not None:
    result = st.session_state.result

    st.divider()

    # Executive Summary
    high_cnt = (result["risk_level"] == "High").sum()
    med_cnt  = (result["risk_level"] == "Medium").sum()
    low_cnt  = (result["risk_level"] == "Low").sum()
    churn_rate = high_cnt / len(result) * 100

    st.subheader("📌 Executive Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(result):,}")
    col2.metric("🔴 High Risk", f"{high_cnt:,}", help="Churn probability ≥ 70%")
    col3.metric("🟡 Medium Risk", f"{med_cnt:,}", help="40–70% churn probability")
    col4.metric("🟢 Low Risk",  f"{low_cnt:,}", help="Churn probability < 40%")

    st.divider()

    # Risk Filter
    st.subheader("📋 Customer Risk List")
    filter_cols = st.columns(4)
    if filter_cols[0].button(f"All ({len(result)})"):
        st.session_state.filter_choice = "All"
    if filter_cols[1].button(f"🔴 High ({high_cnt})"):
        st.session_state.filter_choice = "High"
    if filter_cols[2].button(f"🟡 Medium ({med_cnt})"):
        st.session_state.filter_choice = "Medium"
    if filter_cols[3].button(f"🟢 Low ({low_cnt})"):
        st.session_state.filter_choice = "Low"

    filtered = result if st.session_state.filter_choice == "All" \
               else result[result["risk_level"] == st.session_state.filter_choice]

    st.dataframe(
        filtered.sort_values("churn_probability", ascending=False),
        use_container_width=True
    )

    st.divider()

    # Charts
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("📊 Risk Distribution")
        risk_counts = result["risk_level"].value_counts().reindex(["High", "Medium", "Low"])
        st.bar_chart(risk_counts)

    with col_b:
        st.subheader("📈 Churn Probability Distribution")
        hist_data = pd.cut(
            result["churn_probability"],
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
        ).value_counts().sort_index()
        st.bar_chart(hist_data)

    st.divider()

    # Download
    st.subheader("⬇️ Download Predictions")
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Results as CSV",
        data=csv,
        file_name="churn_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )

st.caption("Built by Gaurav Nikam · MCA Student · Aspiring Data Analyst · Pune")
