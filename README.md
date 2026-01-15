# 📉 Customer Churn Prediction Dashboard (Machine Learning Project)

## 📌 Project Overview
Customer churn is a major challenge for subscription-based businesses such as telecom, SaaS, and OTT platforms.  
This project implements a **complete end-to-end machine learning solution** that predicts customer churn risk and presents insights through an **interactive dashboard**.

The system combines **Machine Learning + FastAPI + Streamlit** to support business-driven retention strategies.

---

## 🧠 Key Highlights
- End-to-end ML pipeline (data preprocessing → prediction → explainability)
- REST API built using **FastAPI**
- Interactive dashboard built using **Streamlit**
- Supports two input modes:
  - Raw customer data (model inference)
  - Pre-predicted churn result files (direct visualization)
- Business-friendly risk categorization and explanations

---

## 🎯 Problem Statement
Customer churn directly affects revenue and growth.  
The objective of this project is to **identify high-risk customers early** so businesses can take proactive retention actions.

---

## 🧠 Churn Definition
A customer is considered **churned** if:
- The customer cancels the subscription, OR
- The customer shows no activity or transactions in the last 30 days

---

## 🗂 Dataset
- **Source:** Telco Customer Churn Dataset  
- **Type:** Subscription-based customer data  
- **Size:** ~7,000 records with 20+ features  

**Key attributes include:**
- Customer demographics  
- Service usage details  
- Contract and payment information  
- Monthly and total charges  

---

## ⚙️ Machine Learning Approach
- **Problem Type:** Binary Classification (Churn / No Churn)
- **Model Used:** Logistic Regression  

**Why Logistic Regression?**
- Interpretable for business stakeholders  
- Provides churn probability scores  
- Suitable for explainable decision-making  

---

## 🔍 Dashboard Features
- Executive summary (churn rate & high-risk customers)
- Risk categorization: High / Medium / Low
- Customer-level churn probability
- Top churn-driving features (explainability)
- Interactive filtering and search
- Downloadable prediction results

---

## 🧩 System Architecture
Streamlit Dashboard
↓
(If raw data)
FastAPI /predict endpoint
↓
ML Pipeline (Preprocessing + Model)
↓
Predictions + Explanations
↓
Interactive Dashboard

(If prediction file)
Direct Visualization in Streamlit


---

## 🛠 Tech Stack
- **Programming:** Python  
- **Data Analysis:** Pandas, NumPy  
- **Machine Learning:** scikit-learn  
- **API:** FastAPI  
- **Dashboard:** Streamlit  
- **Visualization:** Matplotlib, Seaborn  
- **Tools:** Git, GitHub  

---

## 📸 Project Screenshots

### 1️⃣ Dashboard – Before File Upload
![Before Upload](screenshots/01_upload_screen.png)

---

### 2️⃣ After Uploading Test File
![After Upload](screenshots/02_preview.png)

---

### 3️⃣ Executive Summary & Risk Overview
![Executive Summary](screenshots/03_summary.png)

---

### 4️⃣ Customer List & Filtering
![Customer List](screenshots/04_risk_filter.png)

---

### 5️⃣ Churn Explanation & Distribution
![Churn Explanation](screenshots/05_chart.png)

---

## 📂 Project Structure
customer-churn-prediction/
│
├── app.py # Streamlit dashboard
├── api/
│ └── main.py # FastAPI backend
├── model/
│ └── churn_model.pkl # Trained ML pipeline
├── requirements.txt
├── screenshots/
│ ├── 01_before_upload.png
│ ├── 02_after_upload.png
│ ├── 03_executive_summary.png
│ ├── 04_customer_list.png
│ └── 05_churn_explanation.png
└── README.md



---

## 🚀 How to Run the Project

### 1️⃣ Create and activate virtual environment
```bash
python -m venv .venv

.venv\Scripts\Activate.ps1

2️⃣ Install dependencies

pip install -r requirements.txt

3️⃣ Start FastAPI server

python -m uvicorn api.main:app --reload --port 8000
Verify API:

http://127.0.0.1:8000/docs

4️⃣ Start Streamlit dashboard
Open a new terminal, activate the same virtual environment, then run:

python -m streamlit run app.py
Open in browser:

http://localhost:8501

📥 Input File Options
✅ Option 1: Raw Customer Data
Upload the original Telco customer dataset.
The application will:

Call the FastAPI /predict endpoint

Generate churn predictions

Display results in the dashboard

✅ Option 2: Prediction File
Upload a file such as:


churn_predictions.csv
If the file already contains:

risk_level

churn_probability

top_churn_reasons

The dashboard will:

Skip model inference

Directly visualize the results

📊 Output
Churn probability per customer

Risk classification (High / Medium / Low)

Feature-based churn explanations

Downloadable filtered results

⚠️ Limitations
Model trained on historical data only

Requires consistent schema for raw input files

No real-time data ingestion

🔮 Future Enhancements
Real-time data streaming

Automated model retraining

Database integration

Cloud deployment with CI/CD

Authentication and role-based access

👤 Author
Gaurav Nikam
MCA Student | Aspiring Data Analyst / Data Scientist / ML Engineer