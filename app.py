import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

st.title("💳 Credit Card Fraud Detection System")
st.markdown("Upload a CSV of transactions or test individual rows to get live fraud risk scores from your trained **Random Forest** model.")

# Load the saved model and scaler
@st.cache_resource
def load_assets():
    model = joblib.load("fraud_detection_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_assets()
except FileNotFoundError:
    st.error("Could not find `fraud_detection_model.pkl` or `scaler.pkl` in this folder. Make sure `app.py` is in the same directory as your saved model files.")
    st.stop()

# Sidebar settings
st.sidebar.header("Settings")
threshold = st.sidebar.slider(
    "Fraud Alert Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Lower values catch more fraud (higher recall) but may trigger more false alarms."
)

# Preprocess uploaded dataframe to match training format
def preprocess_data(df_input):
    df = df_input.copy()
    has_class = "Class" in df.columns
    actual_labels = df["Class"] if has_class else None

    if has_class:
        df = df.drop("Class", axis=1)

    if "Amount" in df.columns and "Time" in df.columns:
        # Scale Amount and Time consistently
        df["scaled_amount"] = StandardScaler().fit_transform(df["Amount"].values.reshape(-1, 1))
        df["scaled_time"] = StandardScaler().fit_transform(df["Time"].values.reshape(-1, 1))
        df = df.drop(["Time", "Amount"], axis=1)

    return df, actual_labels

# File uploader
uploaded_file = st.file_uploader("Upload a transactions CSV file (e.g., creditcard.csv or a sample subset)", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    st.success(f"Loaded **{len(raw_df):,}** transactions.")

    # Tabs for two modes
    tab1, tab2 = st.tabs(["🔍 Inspect Single Transaction", "📊 Batch Prediction (All Rows)"])

    X_processed, y_actual = preprocess_data(raw_df)

    # --- TAB 1: Single Transaction Inspector ---
    with tab1:
        st.subheader("Pick a Transaction to Analyze")
        col1, col2 = st.columns([2, 1])

        with col1:
            row_idx = st.number_input(
                "Select Row Index",
                min_value=0,
                max_value=len(raw_df) - 1,
                value=0,
                step=1
            )

        with col2:
            st.write("")
            if st.button("🎲 Pick Random Row"):
                row_idx = int(np.random.randint(0, len(raw_df)))
                st.info(f"Selected Row #{row_idx}")

        sample_raw = raw_df.iloc[[row_idx]]
        sample_proc = X_processed.iloc[[row_idx]]

        # Run prediction
        fraud_prob = model.predict_proba(sample_proc)[0][1]
        is_fraud = fraud_prob >= threshold

        # Display result cards
        st.markdown("---")
        m1, m2, m3 = st.columns(3)
        m1.metric("Transaction Amount", f"${sample_raw['Amount'].values[0]:.2f}" if "Amount" in sample_raw.columns else "N/A")
        m2.metric("Fraud Risk Score", f"{fraud_prob:.2%}")

        if is_fraud:
            m3.error("🚨 **PREDICTION: FRAUD**")
        else:
            m3.success("✅ **PREDICTION: NORMAL**")

        if y_actual is not None:
            actual_text = "FRAUD (1)" if y_actual.iloc[row_idx] == 1 else "NORMAL (0)"
            st.caption(f"Actual label in CSV: **{actual_text}**")

        with st.expander("View Raw Transaction Features"):
            st.dataframe(sample_raw)

    # --- TAB 2: Batch Prediction ---
    with tab2:
        st.subheader("Run Predictions on Multiple Rows")
        max_rows = min(5000, len(raw_df))
        n_rows = st.slider("Number of rows to scan (from top of CSV)", 10, max_rows, min(500, max_rows))

        if st.button("Run Batch Detection"):
            with st.spinner("Scoring transactions..."):
                subset_proc = X_processed.iloc[:n_rows]
                probs = model.predict_proba(subset_proc)[:, 1]
                preds = (probs >= threshold).astype(int)

                results_df = raw_df.iloc[:n_rows].copy()
                results_df.insert(0, "Fraud_Probability", np.round(probs * 100, 2))
                results_df.insert(0, "Prediction", np.where(preds == 1, "FRAUD", "NORMAL"))

                fraud_count = int(preds.sum())
                st.metric("Flagged as Fraud", f"{fraud_count} / {n_rows}")

                st.dataframe(
                    results_df[["Prediction", "Fraud_Probability"] + ([c for c in ["Time", "Amount", "Class"] if c in results_df.columns])]
                    .sort_values(by="Fraud_Probability", ascending=False),
                    use_container_width=True
                )

                csv_download = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv_download,
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )
else:
    st.info("Upload `creditcard.csv` (or a smaller sample CSV with the same columns) above to start testing.")
