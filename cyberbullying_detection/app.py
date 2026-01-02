import streamlit as st
import joblib
import re
import numpy as np

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="CyberGuard AI",
    page_icon="🛡️",
    layout="centered"
)

# --- 2. LOAD THE TRAINED PIPELINE & ENCODER ---
@st.cache_resource  # Keeps the model in memory so the app is fast
def load_assets():
    # These must match the filenames in your training code
    pipeline = joblib.load("cyberbullying_model_pipeline.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    return pipeline, label_encoder

try:
    model, le = load_assets()
except Exception as e:
    st.error("⚠️ Model files not found! Please run your Jupyter Notebook training code first.")
    st.stop()

# --- 3. TEXT CLEANING FUNCTION ---
# This must be identical to the one used during training
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)      # Remove URLs
    text = re.sub(r"@\w+|#\w+", "", text)            # Remove Mentions/Hashtags
    text = re.sub(r"[^a-z\s]", " ", text)            # Remove Special Chars/Numbers
    text = re.sub(r"\s+", " ", text).strip()         # Remove extra whitespace
    return text

# --- 4. USER INTERFACE DESIGN ---
st.title("🛡️ CyberGuard AI")
st.markdown("### Automated Cyberbullying Detection Engine")
st.write("This system analyzes social media text to identify and classify potential cyberbullying, helping create a safer online environment.")

st.divider()

# Input section
user_input = st.text_area(
    "Enter the message to analyze:",
    placeholder="Type a tweet or message here...",
    height=150
)

if st.button("Run Security Analysis"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # Step 1: Clean the input
        cleaned_msg = clean_text(user_input)
        
        # Step 2: Prediction using the Pipeline
        # (The pipeline handles TF-IDF transformation automatically)
        prediction_id = model.predict([cleaned_msg])[0]
        prediction_label = le.inverse_transform([prediction_id])[0]
        
        # Step 3: Get Confidence (Decision Function)
        # LinearSVC uses decision_function to show how far a point is from the boundary
        scores = model.decision_function([cleaned_msg])
        confidence = np.max(scores)

        # --- 5. DISPLAY RESULTS ---
        st.subheader("Analysis Results:")
        
        # Format the label for display (e.g., 'age_bullying' -> 'Age Bullying')
        display_label = prediction_label.replace("_", " ").title()

        if prediction_label == "not_cyberbullying":
            st.success(f"✅ **Verdict: SAFE CONTENT**")
            st.write(f"This message does not appear to contain targeted cyberbullying.")
        else:
            st.error(f"🚨 **Verdict: FLAGGED CONTENT**")
            st.write(f"**Detected Category:** {display_label}")
          

