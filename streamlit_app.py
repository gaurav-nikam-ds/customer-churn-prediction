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


def preprocess_telco(df):
    data = df.copy()

    # Drop non-feature columns
    drop_cols = ['customerID', 'Churn']
    data = data.drop(columns=[c for c in drop_cols if c in data.columns])

    # Fix TotalCharges — spaces → NaN → median
    if 'TotalCharges' in data.columns:
        data['TotalCharges'] = data['TotalCharges'].astype(str).str.strip().replace('', np.nan)
        data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
        data['TotalCharges'].fillna(data['TotalCharges'].median(), inplace=True)

    # Yes/No → 1/0 for all object columns with yes/no values
    for col in data.select_dtypes(include='object').columns:
        unique_vals = data[col].dropna().str.strip().str.lower().unique()
        if set(unique_vals).issubset({'yes', 'no', 'no internet service', 'no phone service'}):
            data[col] = data[col].str.strip().str.lower().map(
                lambda x: 1 if x == 'yes' else 0
            )

    # Gender
    if 'gender' in data.columns:
        data['gender'] = data['gender'].str.strip().str.lower().map(
            lambda x: 1 if x == 'male' else 0
        )

    # SeniorCitizen
    if 'SeniorCitizen' in data.columns:
        data['SeniorCitizen'] = pd.to_numeric(data['SeniorCitizen'], errors='coerce').fillna(0).astype(int)

    # InternetService
    if 'InternetService' in data.columns:
        data['InternetService'] = data['InternetService'].str.strip().map(
            {'DSL': 0, 'Fiber optic': 1, 'No': 2}
        ).fillna(0)

    # Contract
    if 'Contract' in data.columns:
        data['Contract'] = data['Contract'].str.strip().map(
            {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
        ).fillna(0)

    # PaymentMethod
    if 'PaymentMethod' in data.columns:
        data['PaymentMethod'] = data['PaymentMethod'].str.strip().map(
            {'Electronic check': 0, 'Mailed check': 1,
             'Bank transfer (automatic)': 2, 'Credit card (automatic)': 3}
        ).fillna(0)

    # Force ALL remaining columns to numeric
    for col in data.columns:
        data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)

    # Final dtype enforce — float64 for model compatibility
    data = data.astype(float)

    return data


# ---- UI ----
st.title("📉 Customer Churn Prediction Dashboard")
st.markdown("Upload customer data (CSV) to predict churn risk.")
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
                    processed = preprocess_telco(df)

                    # DEBUG INFO — will help identify column issues
                    with st.expander("🔧 Debug Info (columns after preprocessing)"):
                        st.write(f"Shape: {processed.shape}")
                        st.write("Dtypes:")
                        st.dataframe(processed.dtypes.reset_index().rename(
                            columns={'index': 'Column', 0: 'Dtype'}))
                        st.write("Sample (first 2 rows):")
                        st.dataframe(processed.head(2))

                    probs = model.predict_proba(processed)[:, 1]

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

                    # Show debug info even on failure
                    try:
                        processed = preprocess_telco(df)
                        st.warning("📋 Columns passed to model:")
                        st.dataframe(processed.dtypes.reset_index().rename(
                            columns={'index': 'Column', 0: 'Dtype'}))
                        st.write("Any non-float columns remaining:")
                        bad = processed.select_dtypes(exclude=['float64', 'int64', 'float32', 'int32'])
                        if bad.empty:
                            st.write("None — all numeric ✅")
                        else:
                            st.dataframe(bad.head())
                    except Exception as e2:
                        st.write(f"Debug also failed: {e2}")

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
    csv_data = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Results", csv_data, "churn_predictions.csv", "text/csv", width="stretch")

st.caption("Built by Gaurav Nikam · MCA Student · Aspiring Data Analyst · Pune")
