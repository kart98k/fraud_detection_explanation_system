import streamlit as st
import pandas as pd
from transformers import pipeline

# Page config
st.set_page_config(page_title="Fraud Detection Explainer", layout="centered")

st.title("🛡️ Fraud Detection Explanation System")
st.write("Detect suspicious transactions and explain why they may be fraudulent.")

# Load Hugging Face model (FREE)
@st.cache_resource
def load_model():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=128
    )

llm = load_model()

# Load dataset
df = pd.read_csv("transactions.csv")

st.subheader("📄 Transaction Data")
st.dataframe(df)

def detect_fraud(row):
    reasons = []

    if row["amount"] > 1000:
        reasons.append("high transaction amount")

    if row["transaction_hour"] < 5:
        reasons.append("transaction at an unusual hour")

    if row["location"] == "International":
        reasons.append("international transaction")

    if row["risk_score"] > 0.8:
        reasons.append("high risk score")

    is_fraud = len(reasons) >= 2
    return is_fraud, reasons

st.subheader("🔍 Analyze Transaction")

transaction_id = st.selectbox(
    "Select Transaction ID",
    df["transaction_id"].tolist()
)

if st.button("Analyze Fraud Risk"):
    row = df[df["transaction_id"] == transaction_id].iloc[0]
    is_fraud, reasons = detect_fraud(row)

    if not is_fraud:
        st.success(f"Transaction {transaction_id} is NOT flagged as fraudulent.")
    else:
        reason_text = ", ".join(reasons)

        prompt = (
            "You are a financial fraud analyst.\n\n"
            f"The transaction has the following risk indicators: {reason_text}.\n\n"
            "Explain in simple terms why this transaction may be fraudulent."
        )

        explanation = llm(prompt)[0]["generated_text"]

        st.error(f"⚠️ Transaction {transaction_id} is flagged as FRAUD")
        st.write("### Explanation")
        st.write(explanation)
