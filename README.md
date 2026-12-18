# credit-card-fraud-detection
# 💳 Credit Card Fraud Detection System

An end-to-end Machine Learning web application that detects fraudulent credit card transactions using a **Random Forest Classifier** trained on highly imbalanced data with **SMOTE**, deployed interactively with **Streamlit**.

## 🚀 Live Demo
**[Open the Live App](https://YOUR-APP-NAME.streamlit.app)** *(Replace with your Streamlit Cloud URL)*

---

## ✨ Features
- **Single Transaction Inspector:** Pick any row index (or a random transaction) from an uploaded CSV to view the predicted label (`NORMAL` / `FRAUD`), transaction amount, and live fraud probability score.
- **Batch Prediction:** Scan up to 5,000 rows at once, sort transactions by highest fraud risk, and download the scored results as a CSV file.
- **Adjustable Alert Threshold:** Use the sidebar slider (`0.10` – `0.90`) to tune the sensitivity between catching more fraud (higher recall) and reducing false alarms (higher precision).

---

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning:** `scikit-learn==1.8.0` (Random Forest, StandardScaler, Stratified Split), `imbalanced-learn` (SMOTE)
- **Data Processing:** `pandas`, `numpy`, `joblib`
- **Web App & Deployment:** Streamlit & Streamlit Community Cloud

---

## 📊 Dataset
This model was trained on the **Credit Card Fraud Detection** dataset from Kaggle (`mlg-ulb/creditcardfraud`), which contains **284,807** transactions with anonymized PCA features (`V1`–`V28`), `Time`, `Amount`, and `Class` (`0` = Normal, `1` = Fraud — ~0.17% of all records).

*Note: `creditcard.csv` is not included in this repository due to GitHub's file size limit. Upload `creditcard.csv` (or any sample CSV with the same columns) directly in the web app to test predictions.*

---

## 📁 Project Structure
```text
├── app.py                        # Streamlit web application
├── fraud_detection_model.pkl     # Trained Random Forest model
├── scaler.pkl                    # Saved StandardScaler
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
