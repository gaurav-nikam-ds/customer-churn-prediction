# 📉 Customer Churn Prediction Dashboard

> **Business Problem:** A telecom company is losing customers silently. This project identifies *which customers are likely to leave* and *why* — before it's too late.

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Live App](https://img.shields.io/badge/Live%20App-Online-brightgreen?style=flat-square)](https://customer-churn-prediction-7dmchid9v9vkkyigyn3ivc.streamlit.app/)

🔗 **[Try the Live App →](https://customer-churn-prediction-7dmchid9v9vkkyigyn3ivc.streamlit.app/)**

---

## Decision brief

| Business question | Evidence / proposed action |
|---|---|
| Who needs review? | 1,769 of 7,043 records were flagged high-risk by the model; rank accounts by probability and investigate the highest-priority groups. |
| Can we trust the model? | Held-out test accuracy 81%, ROC-AUC 0.84, churn precision 0.66 and recall 0.56. |
| What should a retention team test? | A controlled outreach pilot for high-risk segments, with churn rate, contact cost and incremental retention as success measures. |
| What is not established? | The associations do not establish causes or quantify real retention savings; the model requires threshold validation and monitoring before operational use. |

**Review path:** executive screenshot below → risk list → model evaluation → notebooks and API.


## ⚡ At a Glance

| | |
|:--|:--|
| **🙋 My role** | Solo build: data cleaning, model, FastAPI endpoint, Streamlit dashboard and deployment |
| **📈 Result** | **1,769 of 7,043 customers (25.1%)** flagged high risk · **81% accuracy · 0.84 ROC-AUC** · month-to-month customers have nearly 3× observed churn rate |
| **🛠️ Stack** | Python · Pandas · Scikit-learn · FastAPI · Streamlit |
| **🔗 Live / Source** | [Live app](https://customer-churn-prediction-7dmchid9v9vkkyigyn3ivc.streamlit.app/) · notebooks and API in this repo |

## 🔍 Key Findings

- **1,769 out of 7,043 customers (25.1%) are High Risk** — candidates for retention review
- **Month-to-month contract customers churn at nearly 3× the rate** of annual contract customers — retention campaigns should target this group first
- **High monthly charges + less than 12 months tenure** is the strongest churn predictor — an association to investigate, not evidence of customer motives
- **Fiber optic internet customers dominate the High Risk segment** — a hypothesis to investigate; cause is not established

---

## 🎯 Project Overview

A demonstration ML system that:
1. **Predicts** which customers are likely to churn
2. **Segments** them into High / Medium / Low risk tiers
3. **Presents** everything in an interactive business dashboard with filters and download

---

## 🗂 Dataset

| Attribute | Details |
|-----------|---------|
| Source | [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Size | 7,043 customers, 20 features |
| Target | Binary — Churn (Yes / No) |

---

## 🧠 ML Approach

| Step | Decision | Why |
|------|----------|-----|
| Model | Logistic Regression | Interpretable, gives probability scores, explainable to business |
| Scaling | StandardScaler | Normalizes tenure vs MonthlyCharges range difference |
| Class weight | Balanced | Handles churn class imbalance |
| Pipeline | sklearn Pipeline | Scaler + model saved together — no preprocessing mismatch |

---

## 📏 Model Performance

Evaluated on a held-out 20% test set (1,409 customers, stratified split).

| Metric | Value |
|---|---|
| Accuracy | 0.81 |
| ROC-AUC | 0.84 |
| Churn precision | 0.66 |
| Churn recall | 0.56 |

**What this means:** the model catches a little over half of the customers who actually leave, and about two in three of its churn flags are correct. Next step: tune the decision threshold to raise recall, since missing a leaving customer costs more than a wasted retention offer.

## 📸 App Screenshots

### Upload & Predict
![Upload Screen](screenshots/01_upload.png)

### ✅ Predictions Complete — Executive Summary
![Executive Summary](screenshots/02_summary.png)

### Customer Risk List with Filters
![Risk List](screenshots/03_risk_list.png)

### Risk & Probability Distribution Charts
![Charts](screenshots/04_charts.png)

---

## 🚀 How to Run Locally

```bash
git clone https://github.com/gaurav-nikam-ds/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Upload `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the app to see predictions.

---

## 📂 Project Structure

```
customer-churn-prediction/
├── streamlit_app.py        # Streamlit dashboard (deployed)
├── app.py                  # Original app with FastAPI integration
├── api/main.py             # FastAPI backend
├── model/churn_model.pkl   # Trained sklearn Pipeline
├── notebooks/              # EDA & model training
├── data/raw/               # Dataset
├── requirements.txt
└── README.md
```

---

## 🙋 My Contribution

Individual project. What I did:

- Cleaned the Telco churn data and trained a Scikit-learn Logistic Regression pipeline in a documented notebook
- Built the FastAPI prediction endpoint (`api/main.py`) and the Streamlit app (`streamlit_app.py`) with risk lists and charts
- Deployed the app live on Streamlit Cloud

## 🧰 Skills Demonstrated

Python | Scikit-learn | Logistic Regression | Pandas | FastAPI | Streamlit | Model evaluation | Model deployment

## 👤 Author

**Gaurav Nikam** — Data Analyst | MCA Graduate (2026)
[LinkedIn](https://www.linkedin.com/in/gaurav-nikam-ds) · [GitHub](https://github.com/gaurav-nikam-ds) · [Portfolio](https://gauravnikam.vercel.app)
