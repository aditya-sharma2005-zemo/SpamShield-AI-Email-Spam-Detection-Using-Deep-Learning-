import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit as st
import tensorflow as tf
import pickle
import pandas as pd
import plotly.express as px
import re
import string
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="SpamShield AI",
    page_icon="🛡️",
    layout="wide"
)

# ======================================================
# CUSTOM CSS & SIDEBAR STYLING
# ======================================================
st.markdown("""
<style>
.main {
    background-color: #0f172a;
}
.title {
    font-size: 60px;
    font-weight: bold;
    text-align: center;
    color: #38bdf8;
}
.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 20px;
    margin-bottom: 20px;
}

/* Sidebar Custom Styling */
[data-testid="stSidebar"] {
    background-color: #0b0f19 !important;
    border-right: 1px solid #1e293b;
}
.sidebar-header {
    font-size: 22px;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 15px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.sidebar-card {
    background-color: #1e293b;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #334155;
    margin-bottom: 20px;
}
.tech-tag {
    display: inline-block;
    background: rgba(56, 189, 248, 0.1);
    color: #38bdf8;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    margin: 4px 2px;
    border: 1px solid rgba(56, 189, 248, 0.2);
}

/* Output components */
.result-box {
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:25px;
    font-weight:bold;
}
.safe {
    background:#14532d;
    color:white;
}
.spam {
    background:#7f1d1d;
    color:white;
}
mark {
    background-color: rgba(239, 68, 68, 0.4);
    color: white;
    padding: 0 4px;
    border-radius: 4px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ======================================================
# LOAD MODEL & ASSETS
# ======================================================
@st.cache_resource
def load_assets():
    try:
        # Load the updated artifacts (_2 versions)
        model = tf.keras.models.load_model("spamshield_model_2.keras")
        with open("tokenizer_2.pkl", "rb") as f:
            tokenizer = pickle.load(f)
        with open("config_2.pkl", "rb") as f:
            config = pickle.load(f)
            
        try:
            with open("label_mapping.pkl", "rb") as f:
                label_mapping = pickle.load(f)
        except FileNotFoundError:
            label_mapping = {0: "Ham", 1: "Spam"}

        return model, tokenizer, label_mapping, config
    except Exception as e:
        st.error(f"Error loading assets: {e}. Ensure the .keras and .pkl files are in the directory.")
        return None, None, None, None

model, tokenizer, label_mapping, config = load_assets()

if config:
    MAX_LEN = config.get("max_length", 150)

# ======================================================
# EXPLAINABLE AI (XAI) ENGINE
# ======================================================
def compute_local_xai_attribution(raw_text, base_prob):
    """
    Ablates (removes) one word at a time to see how much the spam probability drops.
    """
    words = raw_text.split()
    if not words:
        return []
    
    variants = [raw_text]
    for i in range(len(words)):
        ablated_words = words[:i] + words[i+1:]
        variants.append(" ".join(ablated_words))
        
    seqs = tokenizer.texts_to_sequences(variants)
    # UPDATED: padding='pre' to match training pipeline
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding='pre', truncating='post')
    probs = model.predict(padded, verbose=0).flatten()
    
    base_p = probs[0]
    attributions = []
    
    for i, word in enumerate(words):
        ablated_p = probs[i+1]
        impact = base_p - ablated_p
        # Flag words that actively contribute to the spam score
        if impact > 0.01: 
            attributions.append((word, float(impact)))
            
    return sorted(attributions, key=lambda x: x[1], reverse=True)

def highlight_text(text, reasons):
    """Highlights only the dynamically identified spam words."""
    highlighted = text
    spam_words = [r[0] for r in reasons]
    
    for word in set(spam_words):
        clean_word = re.escape(word.strip(string.punctuation))
        if clean_word:
            pattern = re.compile(rf'\b{clean_word}\b', re.IGNORECASE)
            highlighted = pattern.sub(f"<mark>{word}</mark>", highlighted)
            
    return highlighted

# ======================================================
# HEADER
# ======================================================
st.markdown("<div class='title'>🛡️ SpamShield AI</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Explainable Email & SMS Spam Detection using LSTM</div>", unsafe_allow_html=True)

# ======================================================
# BEAUTIFIED SIDEBAR
# ======================================================
with st.sidebar:
    st.markdown("<div class='sidebar-header'>🤖 Model Analytics</div>", unsafe_allow_html=True)
    
    # Model Specs Card
    st.markdown(
        """
        <div class='sidebar-card'>
            <small style='color: #94a3b8;'>ARCHITECTURE</small>
            <div style='font-weight: 600; color: #f8fafc; font-size: 16px; margin-bottom: 12px;'>Recurrent LSTM Network</div>
            <small style='color: #94a3b8;'>CORE ENGINE</small>
            <div>
                <span class='tech-tag'>TensorFlow</span>
                <span class='tech-tag'>Keras</span>
                <span class='tech-tag'>NLP</span>
                <span class='tech-tag'>Streamlit</span>
            </div>
        </div>
        """, 
        unsafe_allow_html=True
    )
    
    st.markdown("<div style='font-size: 14px; font-weight:600; color: #94a3b8; margin-bottom: 10px;'>QUICK TESTING BENCH</div>", unsafe_allow_html=True)
    
    # Elegant grid layout for preset prompts
    col_ex1, col_ex2 = st.columns(2)
    with col_ex1:
        if st.button("🚨 Spam Preset", use_container_width=True):
            st.session_state.text = (
                "URGENT: Your account has been selected for a $1000 cash bonus! "
                "Click the link below to claim your guaranteed prize immediately. Limited time offer."
            )
            st.rerun()
            
    with col_ex2:
        if st.button("✅ Safe Preset", use_container_width=True):
            st.session_state.text = (
                "Hi Team,\n\nPlease attend the design review meeting tomorrow at 10 AM.\n\nRegards"
            )
            st.rerun()
            
    st.markdown("<div style='margin-top: 30px;'></div>", unsafe_allow_html=True)
    st.divider()

# ======================================================
# INPUT
# ======================================================
email_text = st.text_area(
    "Paste Email / SMS",
    value=st.session_state.get("text", ""),
    height=250
)

# ======================================================
# TEXT STATISTICS
# ======================================================
if email_text:
    col1, col2, col3 = st.columns(3)
    col1.metric("Words", len(email_text.split()))
    col2.metric("Characters", len(email_text))
    col3.metric("Lines", len(email_text.splitlines()))

# ======================================================
# PREDICTION
# ======================================================
if st.button("🔍 Analyze Message", use_container_width=True) and model is not None:
    if email_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Standardize Input
        clean_text = email_text.lower()
        sequence = tokenizer.texts_to_sequences([clean_text])
        # UPDATED: padding="pre" to match training pipeline
        padded = pad_sequences(sequence, maxlen=MAX_LEN, padding="pre", truncating="post")
        
        prediction = model.predict(padded, verbose=0)
        spam_prob = float(prediction[0][0])
        ham_prob = 1.0 - spam_prob
        
        st.divider()

        # ==================================================
        # RESULT
        # ==================================================
        if spam_prob > 0.5:
            st.markdown(
                f"""
                <div class='result-box spam'>
                🚨 SPAM DETECTED<br>
                Confidence: {spam_prob*100:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class='result-box safe'>
                ✅ NOT SPAM<br>
                Confidence: {ham_prob*100:.2f}%
                </div>
                """,
                unsafe_allow_html=True
            )

        # ==================================================
        # METRICS & CHARTS
        # ==================================================
        col_m1, col_m2 = st.columns(2)
        
        with col_m1:
            st.subheader("🎯 Confidence Meter")
            confidence = max(spam_prob, ham_prob)
            st.progress(float(confidence))
            st.metric("Model Certainty", f"{confidence*100:.2f}%")

        with col_m2:
            st.subheader("📊 Probability Distribution")
            df = pd.DataFrame({
                "Class": ["Spam", "Not Spam"],
                "Probability": [spam_prob, ham_prob]
            })
            fig = px.pie(
                df, values="Probability", names="Class", 
                hole=0.6, color="Class",
                color_discrete_map={"Spam":"#ef4444", "Not Spam":"#10b981"}
            )
            fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        # ==================================================
        # WHY THIS PREDICTION 
        # ==================================================
        st.subheader("🧠 Why This Prediction?")
        
        with st.spinner("Calculating semantic feature importance..."):
            reasons = compute_local_xai_attribution(clean_text, spam_prob)

        if reasons and spam_prob > 0.5:
            for word, score in reasons[:10]: 
                st.write(f"🔴 **{word}** (Relative risk impact: {score:.3f})")
        else:
            if spam_prob > 0.5:
                st.warning("Spam pattern detected in sequence structure, but no single high-impact trigger word isolated.")
            else:
                st.success("No critical malicious keywords mapped heavily to the spam tensor.")


        # ==================================================
        # FEATURE IMPORTANCE
        # ==================================================
        if reasons and spam_prob > 0.5:
            st.subheader("📈 Top Contributing Words")
            feature_df = pd.DataFrame(reasons[:10], columns=["Word", "Impact"])
            st.bar_chart(feature_df.set_index("Word"), color="#ef4444")

        # ==================================================
        # RISK ASSESSMENT
        # ==================================================
        st.subheader("⚠️ Spam Risk Assessment")
        risk = spam_prob * 100

        if risk >= 90:
            st.error("Critical Risk: Highly likely spam/phishing.")
        elif risk >= 70:
            st.warning("High Risk: Be cautious.")
        elif risk >= 40:
            st.info("Moderate Risk.")
        else:
            st.success("Low Risk.")

        # ==================================================
        # SECURITY RECOMMENDATION
        # ==================================================
        st.subheader("🛡️ Security Recommendation")
        
        if spam_prob > 0.8:
            st.error("""
            • Do NOT click links
            • Do NOT share personal information
            • Verify sender identity
            • Ignore suspicious attachments
            """)
        elif spam_prob > 0.5:
            st.warning("""
            • Verify sender
            • Check links carefully
            • Proceed with caution
            """)
        else:
            st.success("""
            • Message appears safe
            • No major spam indicators
            • Safe to proceed
            """)

st.markdown("---")
st.caption("Built with TensorFlow • LSTM • NLP • Streamlit • Explainable AI")