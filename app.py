"""
Spam Detection App
-------------------
A Streamlit interface for the trained spam/ham classifier.
Run with:  streamlit run app.py
(Make sure vectorizer.pkl, model.pkl, and model_info.pkl are in the same folder —
 generate them by running `python train_model.py` first.)
"""

import re
import string
import pickle

import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Spam Detector", page_icon="📩", layout="centered")

# ---------------------------------------------------------------------------
# Setup: NLTK resources + preprocessing (must match train_model.py exactly)
# ---------------------------------------------------------------------------
nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [STEMMER.stem(t) for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Load trained artifacts (cached so they load once)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model_info.pkl", "rb") as f:
        info = pickle.load(f)
    return vectorizer, model, info


try:
    vectorizer, model, info = load_artifacts()
    artifacts_loaded = True
except FileNotFoundError:
    artifacts_loaded = False

# ---------------------------------------------------------------------------
# Sidebar: model info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "This app classifies text messages as **Spam** or **Ham** (legitimate) "
        "using a TF-IDF + machine learning pipeline trained on the SMS Spam "
        "Collection dataset."
    )
    if artifacts_loaded:
        st.subheader("Model in use")
        st.write(f"**{info['model_name']}**")
        metrics_df = pd.DataFrame(info["metrics"]).set_index("Model")
        st.dataframe(metrics_df.style.format("{:.3f}"))

        with st.expander("Confusion matrix (test set)"):
            cm = info["confusion_matrix"]
            cm_df = pd.DataFrame(
                cm, index=["Actual: ham", "Actual: spam"], columns=["Pred: ham", "Pred: spam"]
            )
            st.dataframe(cm_df)
    else:
        st.warning("Model files not found. Run `python train_model.py` first.")

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("📩 Spam Detection")
st.write("Paste a message below and I'll tell you whether it's **spam** or **ham** (not spam).")

example_col1, example_col2 = st.columns(2)
example_spam = "Congratulations! You've WON a $1000 Walmart gift card. Click here to claim now!!!"
example_ham = "Hey, are we still meeting for lunch tomorrow at 1pm?"

if "message_input" not in st.session_state:
    st.session_state.message_input = ""

with example_col1:
    if st.button("Try a spam example"):
        st.session_state.message_input = example_spam
with example_col2:
    if st.button("Try a ham example"):
        st.session_state.message_input = example_ham

message = st.text_area(
    "Message", value=st.session_state.message_input, height=140, placeholder="Type or paste a message here..."
)

if st.button("Classify", type="primary", disabled=not artifacts_loaded):
    if not message.strip():
        st.info("Please enter a message to classify.")
    else:
        cleaned = clean_text(message)
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]

        # Confidence score when the model supports probabilities;
        # LinearSVC doesn't have predict_proba, so use decision_function instead.
        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            confidence = proba[prediction]
        elif hasattr(model, "decision_function"):
            score = model.decision_function(features)[0]
            confidence = 1 / (1 + pow(2.718281828, -score))  # sigmoid approximation

        if prediction == 1:
            st.error("🚨 This looks like **SPAM**")
        else:
            st.success("✅ This looks like **HAM** (legitimate)")

        if confidence is not None:
            st.progress(min(max(confidence, 0.0), 1.0))
            st.caption(f"Confidence: {confidence * 100:.1f}%")

        with st.expander("See preprocessed text used for prediction"):
            st.code(cleaned if cleaned else "(empty after cleaning)")

st.divider()
st.caption(
    "Built with scikit-learn (TF-IDF + classifier) and Streamlit. "
    "Model trained on the SMS Spam Collection dataset."
)
