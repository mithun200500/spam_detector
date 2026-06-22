"""
app.py
Simple Streamlit demo for the spam detector.

Run with: streamlit run app.py
"""

import streamlit as st
import joblib
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from preprocess import clean_text

st.set_page_config(page_title="Spam Detector", page_icon="📩")

st.title("📩 SMS Spam Detector")
st.write(
    "Type or paste a message below. The model (TF-IDF + Logistic Regression) "
    "will predict whether it's **spam** or **ham (not spam)**."
)


@st.cache_resource
def load_model():
    model = joblib.load("models/spam_model.joblib")
    vectorizer = joblib.load("models/vectorizer.joblib")
    return model, vectorizer


model, vectorizer = load_model()

message = st.text_area("Enter a message:", height=120, placeholder="e.g. Congratulations! You've won a free prize, click here to claim...")

if st.button("Check Message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(message)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]

        if pred == 1:
            st.error(f"🚫 This looks like **SPAM** (confidence: {prob[1]*100:.1f}%)")
        else:
            st.success(f"✅ This looks like **HAM** / not spam (confidence: {prob[0]*100:.1f}%)")

        with st.expander("See details"):
            st.write("**Cleaned text used for prediction:**")
            st.code(cleaned)
            st.write(f"Spam probability: {prob[1]*100:.2f}%")
            st.write(f"Ham probability: {prob[0]*100:.2f}%")

st.markdown("---")
st.caption("Model trained on the SMS Spam Collection dataset using TF-IDF vectorization and Logistic Regression.")
