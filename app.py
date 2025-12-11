import streamlit as st
from transformers import pipeline

# -------------------------------
# Simple Sentiment Analysis App
# -------------------------------
# This app uses a small, fast HuggingFace model (DistilBERT).
# It is suitable for demo / portfolio usage.
# In production you might use a hosted model or a smaller custom model.

@st.cache_resource(show_spinner=False)
def load_model():
    # Load the sentiment-analysis pipeline once and cache it
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

# Load model (cached)
classifier = load_model()

# Streamlit page config
st.set_page_config(page_title="AI Sentiment Analyzer", layout="centered")

# App UI
st.title("🤖 AI Sentiment Analyzer")
st.write("Enter any text and the AI will predict the sentiment (positive/negative).")

# Input area
user_input = st.text_area("Enter text here:")

# Analyze button
if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        # Run the model
        result = classifier(user_input)[0]
        label = result["label"]
        score = result["score"]

        # Display results
        if label.upper() == "POSITIVE":
            st.success(f"Sentiment: {label}  — Confidence: {score:.2f}")
        else:
            st.error(f"Sentiment: {label}  — Confidence: {score:.2f}")

# Footer / notes
st.markdown("---")
st.caption("Model: distilbert-base-uncased-finetuned-sst-2-english (HuggingFace).")
