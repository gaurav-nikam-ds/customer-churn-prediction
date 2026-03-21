import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📉", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model/churn_model.pkl")

if "result" not in st.session_state:
    st.session_state.result = None
if "filter_choice" not in st.session_state:
    st.session_state.filter_choice = "All"

# -------------------------------------------------------
# Preprocessing for raw Telco CSV
# Handles: spaces in TotalCharges, Yes/No encoding,
#          categorical columns, missing values
# -------------------------------------------------------
def preprocess_telco(df):
    data = df.copy()

    # Drop customerID if present (not a feature)
    if 'customerID' in data.columns:
        data = data.drop(columns=['customerID'])

    # Drop target if present
    if 'Churn' in data.columns:
        data = data.drop(columns=['Churn'])

    # Fix TotalCharges — has ' ' (space) instead of NaN
    if 'TotalCharges' in data.columns:
        data['TotalCharges'] = data['TotalCharges'].astype(str).str.strip()
        data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
        data['TotalCharges'] = data['TotalCharges'].fillna(data['TotalCharges'].median())

    # Binary Yes/No columns → 1/0
    binary_cols = [
        'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
        'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    for col in binary_cols:
        if col in data.columns:
            data[col] = data[col].map(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

    # Gender
    if 'gender' in data.columns:
        data['gender'] = data['gender'].map(lambda x: 1 if str(x).strip().lower() == 'male' else 0)

    # SeniorCitizen — already 0/1 in Telco
    if 'SeniorCitizen' in data.columns:
        data['SeniorCitizen'] = pd.to_numeric(data['SeniorCitizen'], errors='coerce').fillna(0).astype(int)

    # InternetService — label encode
    if 'InternetService' in data.columns:
        internet_map = {'DSL': 0, 'Fiber optic': 1, 'No': 2}
        data['InternetService'] = data['InternetService'].map(internet_map).fillna(0)

    # Contract — label encode
    if 'Contract' in data.columns:
        contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
        data['Contract'] = data['Contract'].map(contract_map).fillna(0)

    # PaymentMethod — label encode
    if 'PaymentMethod' in data.columns:
        pm_map = {
            'Electronic check': 0,
            'Mailed check': 1,
            'Bank transfer (automatic)': 2,
            'Credit card (automatic)': 3
        }
        data['PaymentMethod'] = data['PaymentMethod'].map(pm_map).fillna(0)

    # Fill any remaining NaN
    data = data.fillna(0)

    # Ensure all numeric
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)

    return data


# -------------------------------------------------------
# App UI
# -------------------------------------------------------
st.title("📉 Customer Churn Prediction Dashboard")
st.markdown("Upload customer data (CSV) to predict churn risk and identify who to retain.")
st.divider()

uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    with st.expander("📄 Preview Uploaded Data"):
        st.dataframe(df.head(10), width="stretch")

    if st.button("🔍 Run Churn Prediction", type="primary", width="stretch"):
        required_cols = {"risk_level", "churn_probability", "top_churn_reasons"}

        # Case 1: Already has predictions
        if required_cols.issubset(df.columns):
            st.success("✅ Pre-computed predictions detected — loading directly.")
            st.session_state.result = df

        # Case 2: Raw data — preprocess then predict
        else:
            with st.spinner("Preprocessing and predicting..."):
                try:
                    model = load_model()

                    # Preprocess
                    processed = preprocess_telco(df)

                    # Predict
                    probs = model.predict_proba(processed)[:, 1]

                    def risk_label(p):
                        if p >= 0.70: return "High"
                        elif p >= 0.40: return "Medium"
                        else: return "Low"

                    result_df = df.copy()
                    result_df["churn_probability"] = probs.round(3)
                    result_df["predicted_churn"] = (probs >= 0.5).astype(int)
                    result_df["risk_level"] = [risk_label(p) for p in probs]

                    st.session_state.result = result_df
                    st.success("✅ Predictions complete!")

                except Exception as e:
                    st.error(f"❌ Prediction failed: {e}")
                    st.code(str(e))
                    st.info("Check that your CSV is the standard Telco Customer Churn dataset.")

# -------------------------------------------------------
# Dashboard
# -------------------------------------------------------
if st.session_state.result is not None:
    result = st.session_state.result
    st.divider()

    high_cnt = (result["risk_level"] == "High").sum()
    med_cnt  = (result["risk_level"] == "Medium").sum()
    low_cnt  = (result["risk_level"] == "Low").sum()

    st.subheader("📌 Executive Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(result):,}")
    col2.metric("🔴 High Risk",    f"{high_cnt:,}")
    col3.metric("🟡 Medium Risk",  f"{med_cnt:,}")
    col4.metric("🟢 Low Risk",     f"{low_cnt:,}")

    st.divider()
    st.subheader("📋 Customer Risk List")

    fc = st.columns(4)
    if fc[0].button(f"All ({len(result)})"): st.session_state.filter_choice = "All"
    if fc[1].button(f"🔴 High ({high_cnt})"): st.session_state.filter_choice = "High"
    if fc[2].button(f"🟡 Medium ({med_cnt})"): st.session_state.filter_choice = "Medium"
    if fc[3].button(f"🟢 Low ({low_cnt})"): st.session_state.filter_choice = "Low"

    filtered = result if st.session_state.filter_choice == "All" \
               else result[result["risk_level"] == st.session_state.filter_choice]

    st.dataframe(
        filtered.sort_values("churn_probability", ascending=False),
        width="stretch"
    )

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📊 Risk Distribution")
        st.bar_chart(result["risk_level"].value_counts().reindex(["High", "Medium", "Low"]))
    with col_b:
        st.subheader("📈 Churn Probability Distribution")
        hist = pd.cut(
            result["churn_probability"],
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
        ).value_counts().sort_index()
        st.bar_chart(hist)

    st.divider()
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Filtered Results",
        csv,
        "churn_predictions.csv",
        "text/csv",
        width="stretch"
    )

st.caption("Built by Gaurav Nikam · MCA Student · Aspiring Data Analyst · Pune")
