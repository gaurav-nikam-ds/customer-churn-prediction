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


def get_model_features(model):
    try:
        if hasattr(model, 'feature_names_in_'):
            return list(model.feature_names_in_)
        if hasattr(model, 'steps'):
            for _, step in reversed(model.steps):
                if hasattr(step, 'feature_names_in_'):
                    return list(step.feature_names_in_)
        return None
    except:
        return None


def preprocess_telco(df, model=None):
    data = df.copy()

    # Drop non-feature columns
    drop_cols = ['Unnamed: 0', 'customerID', 'Churn']
    data = data.drop(columns=[c for c in drop_cols if c in data.columns])

    # Fix TotalCharges blank strings
    if 'TotalCharges' in data.columns:
        data['TotalCharges'] = data['TotalCharges'].astype(str).str.strip().replace('', np.nan)
        data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
        data['TotalCharges'].fillna(data['TotalCharges'].median(), inplace=True)

    # gender
    if 'gender' in data.columns:
        data['gender'] = data['gender'].astype(str).str.strip().str.lower().map(
            lambda x: 1 if x == 'male' else 0
        )

    # SeniorCitizen
    if 'SeniorCitizen' in data.columns:
        data['SeniorCitizen'] = pd.to_numeric(data['SeniorCitizen'], errors='coerce').fillna(0)

    # Yes/No columns
    yes_no_cols = [
        'Partner','Dependents','PhoneService','PaperlessBilling',
        'MultipleLines','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport','StreamingTV','StreamingMovies'
    ]
    for col in yes_no_cols:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip().str.lower().map(
                lambda x: 1 if x == 'yes' else 0
            )

    # InternetService
    if 'InternetService' in data.columns:
        data['InternetService'] = data['InternetService'].astype(str).str.strip().map(
            {'DSL': 0, 'Fiber optic': 1, 'No': 2}
        ).fillna(0)

    # Contract
    if 'Contract' in data.columns:
        data['Contract'] = data['Contract'].astype(str).str.strip().map(
            {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
        ).fillna(0)

    # PaymentMethod
    if 'PaymentMethod' in data.columns:
        data['PaymentMethod'] = data['PaymentMethod'].astype(str).str.strip().map(
            {'Electronic check': 0, 'Mailed check': 1,
             'Bank transfer (automatic)': 2, 'Credit card (automatic)': 3}
        ).fillna(0)

    # Force numeric
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)

    # Reorder columns to match model
    if model is not None:
        expected = get_model_features(model)
        if expected:
            for col in expected:
                if col not in data.columns:
                    data[col] = 0.0
            data = data[expected]

    return data


# ---- UI ----
st.title("📉 Customer Churn Prediction Dashboard")
st.markdown("Upload the Telco Customer Churn CSV to predict churn risk.")
st.divider()

uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    with st.expander("📄 Preview Uploaded Data"):
        st.dataframe(df.head(5), width="stretch")

    if st.button("🔍 Run Churn Prediction", type="primary", width="stretch"):
        required_cols = {"risk_level", "churn_probability", "top_churn_reasons"}

        if required_cols.issubset(df.columns):
            st.success("✅ Pre-computed predictions detected.")
            st.session_state.result = df

        else:
            with st.spinner("Preprocessing and predicting..."):
                try:
                    model = load_model()
                    processed = preprocess_telco(df, model)

                    # KEY FIX: pass clean numpy array — avoids numpy version pickle mismatch
                    X = np.array(processed.values, dtype=np.float64)

                    probs = model.predict_proba(X)[:, 1]

                    def risk_label(p):
                        if p >= 0.70: return "High"
                        elif p >= 0.40: return "Medium"
                        else: return "Low"

                    result_df = df.copy()
                    result_df["churn_probability"] = probs.round(3)
                    result_df["predicted_churn"]   = (probs >= 0.5).astype(int)
                    result_df["risk_level"]        = [risk_label(p) for p in probs]

                    st.session_state.result = result_df
                    st.success("✅ Predictions complete!")

                except Exception as e:
                    st.error(f"❌ Prediction failed: {e}")

# ---- Dashboard ----
if st.session_state.result is not None:
    result = st.session_state.result
    st.divider()

    high_cnt = (result["risk_level"] == "High").sum()
    med_cnt  = (result["risk_level"] == "Medium").sum()
    low_cnt  = (result["risk_level"] == "Low").sum()

    st.subheader("📌 Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{len(result):,}")
    c2.metric("🔴 High Risk",    f"{high_cnt:,}")
    c3.metric("🟡 Medium Risk",  f"{med_cnt:,}")
    c4.metric("🟢 Low Risk",     f"{low_cnt:,}")

    st.divider()
    st.subheader("📋 Customer Risk List")

    fc = st.columns(4)
    if fc[0].button(f"All ({len(result)})"): st.session_state.filter_choice = "All"
    if fc[1].button(f"🔴 High ({high_cnt})"): st.session_state.filter_choice = "High"
    if fc[2].button(f"🟡 Medium ({med_cnt})"): st.session_state.filter_choice = "Medium"
    if fc[3].button(f"🟢 Low ({low_cnt})"): st.session_state.filter_choice = "Low"

    filtered = result if st.session_state.filter_choice == "All" \
               else result[result["risk_level"] == st.session_state.filter_choice]

    st.dataframe(filtered.sort_values("churn_probability", ascending=False), width="stretch")

    st.divider()
    ca, cb = st.columns(2)
    with ca:
        st.subheader("📊 Risk Distribution")
        st.bar_chart(result["risk_level"].value_counts().reindex(["High", "Medium", "Low"]))
    with cb:
        st.subheader("📈 Probability Distribution")
        hist = pd.cut(
            result["churn_probability"],
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
        ).value_counts().sort_index()
        st.bar_chart(hist)

    st.divider()
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Results", csv_bytes, "churn_predictions.csv", "text/csv", width="stretch")

st.caption("Built by Gaurav Nikam · MCA Student · Aspiring Data Analyst · Pune")
