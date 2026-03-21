# 📉 Customer Churn Prediction — End-to-End ML System

> **Business Problem:** A telecom company is losing customers silently. This project identifies *which customers are likely to leave* and *why* — before it's too late.

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)

---

## 🔍 What Did I Find?

After analyzing ~7,000 telecom customers, three patterns stood out:

- **Month-to-month contract customers churn at nearly 3× the rate** of annual contract customers — retention incentives should target this group first
- **High monthly charges (>$65) combined with less than 12 months tenure** is the strongest predictor of churn — these are customers who feel they're not getting value yet
- **Customers without tech support or online security add-ons churn significantly more** — suggesting that service stickiness, not price, drives long-term retention

These insights directly translate to business action: retention campaigns should prioritize new high-paying customers on flexible contracts, not just anyone flagged as "at-risk."

---

## 🎯 Project Overview

A complete, production-style ML system that:
1. **Predicts** which customers are likely to churn
2. **Explains** the top reasons driving each customer's risk score
3. **Presents** everything in an interactive business dashboard

Built with a real REST API (FastAPI) + dashboard (Streamlit) architecture — not just a notebook.

---

## 🗂 Dataset

| Attribute | Details |
|-----------|---------|
| Source | Telco Customer Churn Dataset (Kaggle) |
| Size | ~7,000 customers, 20+ features |
| Target | Binary — Churn (Yes / No) |
| Key features | Contract type, tenure, monthly charges, internet service, tech support |

**Churn Definition:** Customer cancelled subscription OR showed no activity in the last 30 days.

---

## 🧠 ML Approach

| Step | Decision | Why |
|------|----------|-----|
| Model | Logistic Regression | Interpretable, gives probability scores, explainable to business stakeholders |
| Problem type | Binary Classification | Churn / No Churn |
| Explainability | Feature coefficients | Shows *which features* drove a prediction for each customer |

---

## 🏗 System Architecture

```
Customer Data (CSV Upload)
        ↓
FastAPI /predict endpoint
        ↓
ML Pipeline (Preprocessing → Logistic Regression)
        ↓
Churn Probability + Top Risk Reasons
        ↓
Streamlit Dashboard (Risk categories, filters, download)
```

---

## 📊 Dashboard Features

- **Executive Summary** — overall churn rate, count of high-risk customers
- **Risk Tiers** — High / Medium / Low classification per customer
- **Customer-level explanations** — top 3 features driving each prediction
- **Interactive filtering** — filter by risk level, segment, charges
- **Export** — download filtered results as CSV

---

## 📸 Screenshots

### Before Upload
![Before Upload](screenshots/01_upload_screen.png)

### After Upload — Executive Summary
![Summary](screenshots/03_summary.png)

### Customer Risk List
![Risk Filter](screenshots/04_risk_filter.png)

### Churn Distribution & Explanations
![Chart](screenshots/05_chart.png)

---

## 🚀 How to Run

```bash
# 1. Clone and set up environment
git clone https://github.com/gauravnikam777-vision/customer-churn-prediction
cd customer-churn-prediction
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
pip install -r requirements.txt

# 2. Start FastAPI backend
python -m uvicorn api.main:app --reload --port 8000
# Verify: http://127.0.0.1:8000/docs

# 3. Start Streamlit dashboard (new terminal, same venv)
python -m streamlit run app.py
# Open: http://localhost:8501
```

---

## 📂 Project Structure

```
customer-churn-prediction/
├── app.py                  # Streamlit dashboard
├── api/
│   └── main.py             # FastAPI backend
├── model/
│   └── churn_model.pkl     # Trained ML pipeline
├── notebooks/              # EDA & model training notebook
├── data/raw/               # Dataset
├── screenshots/            # Dashboard images
├── requirements.txt
└── README.md
```

---

## ⚠️ Limitations & Future Work

**Current limitations:**
- Model trained on historical Telco data; may need retraining for different industries
- No real-time data ingestion

**Planned improvements:**
- Try ensemble models (Random Forest, XGBoost) for accuracy comparison
- Add A/B test simulation — what if retention discount was offered to high-risk group?
- Cloud deployment (Render / Railway)

---

## 👤 Author

**Gaurav Nikam** — Aspiring Data Analyst | MCA Student, Pune  
[LinkedIn](https://www.linkedin.com/in/gaurav-nikam-44842a345) · [GitHub](https://github.com/gauravnikam777-vision) · [Portfolio](https://gaurav-nikam-777.vercel.app/)
