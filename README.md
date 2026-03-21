# 📉 Customer Churn Prediction — End-to-End ML System

> **Business Problem:** A telecom company is losing customers silently. This project identifies *which customers are likely to leave* and *why* — before it's too late.

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)

---

## 🔍 Key Findings

- **Month-to-month contract customers churn at nearly 3× the rate** of annual contract customers — retention campaigns should target this group first
- **High monthly charges (>$65) + less than 12 months tenure** is the strongest predictor of churn — new high-paying customers feel they're not getting value yet
- **Customers without tech support or online security churn significantly more** — service stickiness, not price, drives long-term retention

---

## 🎯 Project Overview

A complete, production-style ML system that:
1. **Predicts** which customers are likely to churn
2. **Explains** the top reasons driving each customer's risk score
3. **Presents** everything in an interactive business dashboard

Built with FastAPI backend + Streamlit dashboard — not just a notebook.

---

## 🗂 Dataset

| Attribute | Details |
|-----------|---------|
| Source | Telco Customer Churn Dataset (Kaggle) |
| Size | ~7,000 customers, 20+ features |
| Target | Binary — Churn (Yes / No) |

---

## 🧠 ML Approach

| Step | Decision | Why |
|------|----------|-----|
| Model | Logistic Regression | Interpretable, gives probability scores |
| Problem type | Binary Classification | Churn / No Churn |

---

## 🏗 Architecture

```
Customer Data CSV Upload
        ↓
FastAPI /predict endpoint
        ↓
ML Pipeline (Preprocessing → Logistic Regression)
        ↓
Churn Probability + Risk Level
        ↓
Streamlit Dashboard
```

---

## 🚀 How to Run

```bash
git clone https://github.com/gauravnikam777-vision/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt

# Start FastAPI
python -m uvicorn api.main:app --reload --port 8000

# Start Streamlit (new terminal)
streamlit run streamlit_app.py
```

---

## 📂 Project Structure

```
customer-churn-prediction/
├── streamlit_app.py        # Streamlit dashboard
├── app.py                  # Original Streamlit app
├── api/main.py             # FastAPI backend
├── model/churn_model.pkl   # Trained ML pipeline
├── notebooks/              # EDA & training
├── data/raw/               # Dataset
├── requirements.txt
└── README.md
```

---

## 👤 Author

**Gaurav Nikam** — Aspiring Data Analyst | MCA Student, Pune
[LinkedIn](https://www.linkedin.com/in/gaurav-nikam-44842a345) · [GitHub](https://github.com/gauravnikam777-vision) · [Portfolio](https://gaurav-nikam-777.vercel.app)
