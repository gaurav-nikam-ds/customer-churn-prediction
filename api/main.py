from fastapi import FastAPI, UploadFile, File
import pandas as pd
import joblib
import numpy as np

app = FastAPI(title="Customer Churn Prediction API")

model_pipeline = joblib.load("model/churn_model.pkl")

preprocessor = model_pipeline.named_steps["preprocessor"]
model = model_pipeline.named_steps["model"]

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]

categorical_features = [
    col for col in preprocessor.feature_names_in_
    if col not in numeric_features
]

feature_names_cat = (
    preprocessor.named_transformers_["cat"]
    .named_steps["onehot"]
    .get_feature_names_out(categorical_features)
)

feature_names = np.concatenate([numeric_features, feature_names_cat])
coefficients = model.coef_[0]

@app.get("/health")
def health():
    return {"status": "OK"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)

    # Same cleaning as training
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # Predict churn probability
    probs = model_pipeline.predict_proba(df)[:, 1]

    # Risk level
    risk_level = pd.Series(
    pd.cut(
        probs,
        bins=[0, 0.3, 0.7, 1.0],
        labels=["Low", "Medium", "High"]
    ))

    # Explainability
    X_transformed = preprocessor.transform(df)
    X_array = (
        X_transformed.toarray()
        if hasattr(X_transformed, "toarray")
        else X_transformed
    )

    contributions = X_array * coefficients
    contrib_df = pd.DataFrame(contributions, columns=feature_names)

    explanations = []
    for i in range(len(df)):
        top_features = (
            contrib_df.iloc[i]
            .sort_values(ascending=False)
            .head(3)
            .index
            .tolist()
        )
        explanations.append(top_features)

    # Final response
    response = []
    for i in range(len(df)):
        response.append({
            "churn_probability": float(probs[i]),
            "risk_level": risk_level.iloc[i],
            "top_churn_reasons": explanations[i]
        })

    return response

