# ============================================
# FILE: app.py
# PURPOSE: Streamlit Web Interface
# RUN: streamlit run app.py
# ============================================

import streamlit as st
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Add src to path
sys.path.append('src')

from src.predict import predict_email

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Phishing Email Classifier",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# CUSTOM CSS STYLING
# ============================================
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        padding: 20px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .phishing-box {
        background-color: #ffe0e0;
        border: 3px solid #ff4444;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .spam-box {
        background-color: #fff3e0;
        border: 3px solid #ff9800;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .safe-box {
        background-color: #e0ffe0;
        border: 3px solid #44bb44;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .info-card {
        background-color: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    .warning-text {
        color: #ff4444;
        font-size: 1.2rem;
        font-weight: bold;
    }
    .safe-text {
        color: #44bb44;
        font-size: 1.2rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================
# MAIN TITLE
# ============================================
st.markdown("""
    <div class="main-title">
        Phishing Email Classifier
        <br>
        <small style="font-size: 1rem;">
            Powered by NLP and Machine Learning
        </small>
    </div>
""", unsafe_allow_html=True)

# ============================================
# SIDEBAR
# ============================================
with st.sidebar:

    st.markdown("## Settings")

    # Model selection
    model_choice = st.selectbox(
        "Select ML Model",
        options=['Logistic Regression', 'Naive Bayes'],
        help="Choose which model to use for prediction"
    )

    model_code = 'lr' if model_choice == 'Logistic Regression' else 'nb'

    st.markdown("---")
    st.markdown("## About")
    st.info(
        "This tool uses NLP and Machine Learning "
        "to detect Phishing, Spam, and Legitimate emails."
    )

    st.markdown("---")
    st.markdown("## MCA Final Year Project")
    st.markdown("**Technology Stack:**")
    st.markdown("- Python")
    st.markdown("- Scikit-learn")
    st.markdown("- NLTK")
    st.markdown("- Streamlit")
    st.markdown("- TF-IDF")

# ============================================
# MAIN CONTENT - TWO COLUMNS
# ============================================
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("## Enter Email Content")

    # Email text input
    email_text = st.text_area(
        "Paste the email text below:",
        height=200,
        placeholder="Example: Congratulations! You have been selected as a winner! Click here to claim your prize...",
        help="Paste the full email content including subject and body"
    )

    # Sample emails for testing
    st.markdown("### Quick Test Examples")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        if st.button("Test Phishing", use_container_width=True):
            st.session_state['email_text'] = (
                "Congratulations! Your account has been selected for a special reward! "
                "Click here immediately to claim your $5000 prize: http://fake-bank-login.xyz "
                "Enter your credit card details to verify your identity. "
                "URGENT: This offer expires in 1 hour!"
            )

    with col_b:
        if st.button("Test Spam", use_container_width=True):
            st.session_state['email_text'] = (
                "AMAZING OFFER! Make $10000 per week working from home! "
                "No experience needed! Limited time offer! "
                "Buy our miracle weight loss pill and lose 50 pounds in 7 days! "
                "Click here to get rich quick!"
            )

    with col_c:
        if st.button("Test Legitimate", use_container_width=True):
            st.session_state['email_text'] = (
                "Hi Team, please find attached the minutes of the meeting held on Monday. "
                "Kindly review and share your feedback. "
                "The next meeting is scheduled for Friday at 10 AM in Conference Room 2. "
                "Best regards, Manager"
            )

    # Update text area with button selection
    if 'email_text' in st.session_state:
        email_text = st.session_state['email_text']
        st.text_area(
            "Selected Test Email:",
            value=email_text,
            height=100,
            disabled=True
        )

    st.markdown("---")

    # Analyze button
    analyze_button = st.button(
        "ANALYZE EMAIL",
        use_container_width=True,
        type="primary"
    )

# ============================================
# RESULTS COLUMN
# ============================================
with col2:
    st.markdown("## Analysis Results")

    if analyze_button and email_text:

        # Show loading spinner
        with st.spinner("Analyzing email..."):

            # Get prediction
            prediction, confidence, probabilities = predict_email(
                email_text, model_code
            )

        if prediction:

            # --------------------------------
            # RESULT DISPLAY
            # --------------------------------
            if prediction == 'phishing':
                st.markdown("""
                    <div class="phishing-box">
                        <h1>PHISHING DETECTED!</h1>
                        <h3 class="warning-text">WARNING: Do NOT click any links!</h3>
                    </div>
                """, unsafe_allow_html=True)

                st.error(
                    "WARNING - PHISHING EMAIL DETECTED!\n\n"
                    "Do NOT click any links.\n"
                    "Do NOT provide personal information.\n"
                    "Do NOT download attachments.\n"
                    "Delete this email immediately."
                )

            elif prediction == 'spam':
                st.markdown("""
                    <div class="spam-box">
                        <h1>SPAM DETECTED!</h1>
                        <h3 style="color:#ff9800;">This is an unwanted email</h3>
                    </div>
                """, unsafe_allow_html=True)

                st.warning(
                    "SPAM EMAIL DETECTED!\n\n"
                    "Move to spam folder.\n"
                    "Unsubscribe from sender.\n"
                    "Block the sender."
                )

            else:
                st.markdown("""
                    <div class="safe-box">
                        <h1>EMAIL IS SAFE!</h1>
                        <h3 class="safe-text">This email appears legitimate</h3>
                    </div>
                """, unsafe_allow_html=True)

                st.success(
                    "LEGITIMATE EMAIL!\n\n"
                    "This email appears to be safe.\n"
                    "However, always verify the sender's identity."
                )

            # --------------------------------
            # CONFIDENCE SCORE
            # --------------------------------
            st.markdown("---")
            st.markdown("### Confidence Score")

            st.metric(
                label="Model Confidence (" + model_choice + ")",
                value=str(round(confidence, 1)) + "%"
            )
            st.progress(confidence / 100)

            # --------------------------------
            # PROBABILITY CHART
            # --------------------------------
            st.markdown("### Probability Breakdown")

            # Create bar chart
            fig, ax = plt.subplots(figsize=(5, 3))

            labels = list(probabilities.keys())
            values = list(probabilities.values())

            colors_map = {
                'phishing': '#FF6B6B',
                'spam': '#FFD93D',
                'legitimate': '#6BCB77'
            }
            bar_colors = [colors_map.get(l, '#888888') for l in labels]

            bars = ax.barh(labels, values, color=bar_colors)
            ax.set_xlabel('Probability (%)')
            ax.set_title('Classification Probabilities')
            ax.set_xlim(0, 100)

            for bar, val in zip(bars, values):
                ax.text(
                    val + 1,
                    bar.get_y() + bar.get_height() / 2,
                    str(round(val, 1)) + "%",
                    va='center',
                    fontweight='bold'
                )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    elif analyze_button and not email_text:
        st.warning("Please enter email text first!")

    else:
        st.info("Enter email text and click ANALYZE EMAIL to get results")

        st.markdown("### Tips to Identify Phishing:")
        st.markdown("- Suspicious or unusual URLs")
        st.markdown("- Urgency or threatening language")
        st.markdown("- Too good to be true offers")
        st.markdown("- Unknown or suspicious sender")
        st.markdown("- Asking for personal information")

# ============================================
# BOTTOM SECTION - HOW IT WORKS
# ============================================
st.markdown("---")
st.markdown("## How This System Works")

col_how1, col_how2, col_how3, col_how4 = st.columns(4)

with col_how1:
    st.markdown("""
    <div class="info-card">
        <h3>Step 1</h3>
        <h4>Input</h4>
        <p>User pastes email text into the system</p>
    </div>
    """, unsafe_allow_html=True)

with col_how2:
    st.markdown("""
    <div class="info-card">
        <h3>Step 2</h3>
        <h4>Preprocess</h4>
        <p>Text is cleaned, tokenized and stopwords removed</p>
    </div>
    """, unsafe_allow_html=True)

with col_how3:
    st.markdown("""
    <div class="info-card">
        <h3>Step 3</h3>
        <h4>TF-IDF</h4>
        <p>Text converted to numerical feature vectors</p>
    </div>
    """, unsafe_allow_html=True)

with col_how4:
    st.markdown("""
    <div class="info-card">
        <h3>Step 4</h3>
        <h4>Predict</h4>
        <p>ML model classifies as Phishing, Spam, or Legitimate</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray; padding: 10px;'>
        MCA Final Year Project | Phishing Email Classifier using NLP and ML
        <br>
        Built with Python, Scikit-learn, NLTK and Streamlit
    </div>
""", unsafe_allow_html=True)