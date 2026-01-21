"""
Phishing Email Detection System - Streamlit Web Application
=============================================================
PhD Dissertation Implementation

This is the main application entry point. It provides a web-based interface
for connecting to email accounts via IMAP, fetching emails, and analyzing
them for phishing indicators using machine learning.

SECURITY NOTICE:
----------------
- This application is for LOCAL EXECUTION ONLY
- Email credentials are NOT stored on disk
- All connections use SSL/TLS encryption
- For Gmail, use App Passwords (requires 2FA)
- This is for ACADEMIC RESEARCH purposes only

Usage:
------
    streamlit run app.py

Author: PhD Research Project
Purpose: Academic research - Phishing email detection
"""

import os
import sys
from datetime import datetime
from typing import List, Dict, Any

import streamlit as st
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from email_handler.imap_connector import IMAPConnector, EmailMessage
from models.preprocessor import TextPreprocessor
from models.classifiers import (
    SVMClassifier,
    LogisticRegressionClassifier,
    GradientBoostingClassifier_
)
from models.ensemble import EnsembleVoter, PredictionResult
from utils.export import export_results_to_csv, get_results_summary
import config


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# CUSTOM CSS STYLING
# =============================================================================
def apply_custom_css():
    """Apply custom CSS for inbox-style table appearance."""
    st.markdown("""
    <style>
    /* Main container styling */
    .main {
        padding: 1rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.8;
    }
    
    /* Email table styling (inbox-like) */
    .email-table {
        width: 100%;
        border-collapse: collapse;
        background: white;
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .email-table th {
        background: #f8f9fa;
        padding: 12px 15px;
        text-align: left;
        font-weight: 600;
        color: #333;
        border-bottom: 2px solid #e9ecef;
    }
    
    .email-table td {
        padding: 12px 15px;
        border-bottom: 1px solid #e9ecef;
        vertical-align: middle;
    }
    
    .email-table tr:hover {
        background-color: #f8f9fa;
    }
    
    /* Phishing risk badges */
    .badge-phishing {
        background: #dc3545;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .badge-safe {
        background: #28a745;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    /* Confidence meter */
    .confidence-bar {
        height: 8px;
        border-radius: 4px;
        background: #e9ecef;
        overflow: hidden;
    }
    
    .confidence-fill {
        height: 100%;
        border-radius: 4px;
    }
    
    /* Stats cards */
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    .stat-card h3 {
        margin: 0;
        font-size: 2rem;
        color: #333;
    }
    
    .stat-card p {
        margin: 0.5rem 0 0 0;
        color: #666;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: #f8f9fa;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Login form styling */
    .login-container {
        background: white;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        max-width: 500px;
        margin: 2rem auto;
    }
    
    /* Security notice */
    .security-notice {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================
def init_session_state():
    """Initialize Streamlit session state variables."""
    if 'connected' not in st.session_state:
        st.session_state.connected = False
    if 'emails' not in st.session_state:
        st.session_state.emails = []
    if 'results' not in st.session_state:
        st.session_state.results = []
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    if 'classifiers' not in st.session_state:
        st.session_state.classifiers = None
    if 'preprocessor' not in st.session_state:
        st.session_state.preprocessor = None


# =============================================================================
# MODEL LOADING
# =============================================================================
@st.cache_resource
def load_models():
    """
    Load trained ML models and preprocessor.
    
    Returns:
        Tuple: (classifiers dict, preprocessor, success flag)
    """
    try:
        # Check if models exist
        if not all([
            os.path.exists(config.SVM_MODEL_PATH),
            os.path.exists(config.LOGREG_MODEL_PATH),
            os.path.exists(config.GRADBOOST_MODEL_PATH),
            os.path.exists(config.TFIDF_VECTORIZER_PATH)
        ]):
            return None, None, False
        
        classifiers = {}
        
        # Load SVM
        svm = SVMClassifier()
        svm.load(config.SVM_MODEL_PATH)
        classifiers['SVM'] = svm
        
        # Load Logistic Regression
        logreg = LogisticRegressionClassifier()
        logreg.load(config.LOGREG_MODEL_PATH)
        classifiers['LogReg'] = logreg
        
        # Load Gradient Boosting
        gradboost = GradientBoostingClassifier_()
        gradboost.load(config.GRADBOOST_MODEL_PATH)
        classifiers['GradBoost'] = gradboost
        
        # Load preprocessor
        preprocessor = TextPreprocessor()
        preprocessor.load(config.TFIDF_VECTORIZER_PATH)
        
        return classifiers, preprocessor, True
        
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, False


# =============================================================================
# EMAIL ANALYSIS
# =============================================================================
def analyze_email(
    email: EmailMessage,
    classifiers: Dict[str, Any],
    preprocessor: TextPreprocessor
) -> Dict[str, Any]:
    """
    Analyze a single email for phishing indicators.
    
    Parameters:
        email: EmailMessage object
        classifiers: Dictionary of trained classifiers
        preprocessor: Fitted text preprocessor
        
    Returns:
        Dict with analysis results
    """
    # Get combined text for analysis
    text = email.get_combined_text()
    
    # Preprocess and vectorize
    features = preprocessor.transform([text])
    
    # Get predictions from each classifier
    svm_prob = classifiers['SVM'].predict_proba(features)[0, 1]
    logreg_prob = classifiers['LogReg'].predict_proba(features)[0, 1]
    gradboost_prob = classifiers['GradBoost'].predict_proba(features)[0, 1]
    
    # Ensemble voting (average probabilities)
    ensemble_prob = (svm_prob + logreg_prob + gradboost_prob) / 3
    
    # Final prediction
    is_phishing = ensemble_prob >= config.PHISHING_THRESHOLD
    prediction = "Phishing" if is_phishing else "Legitimate"
    
    # Confidence score (distance from decision boundary)
    confidence = abs(ensemble_prob - 0.5) * 2
    
    return {
        'message_id': email.message_id,
        'date': email.date.strftime("%Y-%m-%d %H:%M"),
        'sender': email.sender,
        'sender_name': email.sender_name,
        'subject': email.subject,
        'preview': email.preview,
        'prediction': prediction,
        'confidence': confidence,
        'phishing_probability': ensemble_prob,
        'svm_score': svm_prob,
        'logreg_score': logreg_prob,
        'gradboost_score': gradboost_prob
    }


def analyze_all_emails(
    emails: List[EmailMessage],
    classifiers: Dict[str, Any],
    preprocessor: TextPreprocessor
) -> List[Dict[str, Any]]:
    """Analyze all fetched emails."""
    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, email in enumerate(emails):
        status_text.text(f"Analyzing email {i+1} of {len(emails)}...")
        result = analyze_email(email, classifiers, preprocessor)
        results.append(result)
        progress_bar.progress((i + 1) / len(emails))
    
    status_text.text("Analysis complete!")
    return results


# =============================================================================
# UI COMPONENTS
# =============================================================================
def render_header():
    """Render the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>🛡️ Phishing Email Detection System</h1>
        <p>PhD Dissertation Implementation - Machine Learning Based Email Analysis</p>
    </div>
    """, unsafe_allow_html=True)


def render_login_form():
    """Render the email login form."""
    st.markdown("### 📧 Connect to Your Email")
    
    # Security notice
    st.warning("""
    **Security Notice:**
    - This application runs locally only
    - Credentials are not stored on disk
    - For Gmail, use an App Password (requires 2FA enabled)
    - All connections use SSL/TLS encryption
    """)
    
    with st.form("login_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            email_address = st.text_input(
                "Email Address",
                placeholder="your.email@gmail.com"
            )
        
        with col2:
            password = st.text_input(
                "Password / App Password",
                type="password",
                placeholder="App password for Gmail"
            )
        
        col3, col4 = st.columns(2)
        
        with col3:
            imap_server = st.text_input(
                "IMAP Server (optional)",
                placeholder="Auto-detected from email"
            )
        
        with col4:
            max_emails = st.number_input(
                "Max Emails to Fetch",
                min_value=5,
                max_value=100,
                value=20
            )
        
        submitted = st.form_submit_button("🔗 Connect & Fetch Emails")
        
        if submitted:
            if not email_address or not password:
                st.error("Please enter your email address and password.")
            else:
                return email_address, password, imap_server or None, max_emails
    
    return None, None, None, None


def render_email_table(results: List[Dict[str, Any]]):
    """Render the inbox-style email table."""
    if not results:
        st.info("No emails to display. Connect to your email and fetch messages.")
        return
    
    st.markdown("### 📬 Email Inbox Analysis")
    
    # Create DataFrame for display
    display_data = []
    for r in results:
        is_phishing = r['prediction'] == 'Phishing'
        
        # Format confidence
        conf_pct = r['confidence'] * 100
        
        # Risk indicator
        if is_phishing:
            risk = "🔴 Phishing"
        else:
            risk = "🟢 Safe"
        
        display_data.append({
            'Date': r['date'],
            'From': r['sender_name'] if r['sender_name'] else r['sender'],
            'Subject': r['subject'][:60] + ('...' if len(r['subject']) > 60 else ''),
            'Preview': r['preview'][:80] + ('...' if len(r['preview']) > 80 else ''),
            'Risk': risk,
            'Confidence': f"{conf_pct:.0f}%",
            'phishing_prob': r['phishing_probability']  # Hidden, for sorting
        })
    
    df = pd.DataFrame(display_data)
    
    # Sort options
    col1, col2 = st.columns([3, 1])
    with col2:
        sort_by = st.selectbox(
            "Sort by",
            ["Date (Newest)", "Date (Oldest)", "Risk (High)", "Risk (Low)"]
        )
    
    # Apply sorting
    if sort_by == "Date (Newest)":
        df = df.sort_values('Date', ascending=False)
    elif sort_by == "Date (Oldest)":
        df = df.sort_values('Date', ascending=True)
    elif sort_by == "Risk (High)":
        df = df.sort_values('phishing_prob', ascending=False)
    elif sort_by == "Risk (Low)":
        df = df.sort_values('phishing_prob', ascending=True)
    
    # Display table (without hidden column)
    st.dataframe(
        df[['Date', 'From', 'Subject', 'Preview', 'Risk', 'Confidence']],
        use_container_width=True,
        height=400
    )


def render_statistics(results: List[Dict[str, Any]]):
    """Render analysis statistics."""
    if not results:
        return
    
    summary = get_results_summary(results)
    
    st.markdown("### 📊 Analysis Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Emails", summary['total_emails'])
    
    with col2:
        st.metric(
            "Phishing Detected",
            summary['phishing_count'],
            delta=f"{summary['phishing_percentage']:.1f}%",
            delta_color="inverse"
        )
    
    with col3:
        st.metric("Legitimate", summary['legitimate_count'])
    
    with col4:
        st.metric(
            "Avg. Confidence",
            f"{summary['avg_confidence']*100:.1f}%"
        )


def render_detailed_results(results: List[Dict[str, Any]]):
    """Render detailed results with model scores."""
    if not results:
        return
    
    st.markdown("### 🔬 Detailed Model Analysis")
    
    # Create detailed view
    detailed_data = []
    for r in results:
        detailed_data.append({
            'Subject': r['subject'][:40] + ('...' if len(r['subject']) > 40 else ''),
            'Final': r['prediction'],
            'SVM': f"{r['svm_score']*100:.1f}%",
            'LogReg': f"{r['logreg_score']*100:.1f}%",
            'GradBoost': f"{r['gradboost_score']*100:.1f}%",
            'Ensemble': f"{r['phishing_probability']*100:.1f}%"
        })
    
    df = pd.DataFrame(detailed_data)
    st.dataframe(df, use_container_width=True)
    
    st.caption("""
    **Model Legend:**
    - **SVM**: Support Vector Machine (Cortes & Vapnik, 1995)
    - **LogReg**: Logistic Regression (Cox, 1958)
    - **GradBoost**: Gradient Boosting (Friedman, 2001)
    - **Ensemble**: Weighted average of all three models
    """)


def render_export_section(results: List[Dict[str, Any]]):
    """Render the CSV export section."""
    if not results:
        return
    
    st.markdown("### 💾 Export Results")
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        if st.button("📥 Export to CSV"):
            try:
                filepath = export_results_to_csv(results)
                st.success(f"Results saved to: {filepath}")
            except Exception as e:
                st.error(f"Export error: {e}")


def render_sidebar():
    """Render the sidebar with information."""
    with st.sidebar:
        st.markdown("## 🛡️ About")
        st.markdown("""
        This system uses machine learning to detect phishing emails.
        
        **Algorithms Used:**
        - Support Vector Machine
        - Logistic Regression
        - Gradient Boosting
        
        **Features Analyzed:**
        - TF-IDF text vectors
        - URL patterns
        - Phishing keywords
        """)
        
        st.markdown("---")
        
        st.markdown("## 📋 Instructions")
        st.markdown("""
        1. Enter your email credentials
        2. Click "Connect & Fetch Emails"
        3. Review the analysis results
        4. Export results to CSV
        """)
        
        st.markdown("---")
        
        st.markdown("## ⚠️ Gmail Users")
        st.markdown("""
        For Gmail, you need an **App Password**:
        1. Enable 2FA on your Google account
        2. Go to Google Account → Security
        3. Generate an App Password for "Mail"
        4. Use that 16-character password here
        """)
        
        st.markdown("---")
        
        st.markdown("## 📚 Academic Citation")
        st.markdown("""
        This system is part of a PhD dissertation on phishing email detection using machine learning.
        
        **For academic use only.**
        """)


# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main():
    """Main application entry point."""
    # Apply custom styling
    apply_custom_css()
    
    # Initialize session state
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Render header
    render_header()
    
    # Load models
    classifiers, preprocessor, models_loaded = load_models()
    
    if not models_loaded:
        st.error("""
        ⚠️ **Models not found!**
        
        Please train the models first by running:
        ```
        python -m models.trainer
        ```
        
        Make sure you have placed a phishing dataset in:
        `data/phishing_dataset.csv`
        """)
        st.stop()
    
    st.success("✅ Models loaded successfully")
    
    # Show connection form if not connected
    if not st.session_state.connected:
        email, password, server, max_emails = render_login_form()
        
        if email and password:
            with st.spinner("Connecting to email server..."):
                connector = IMAPConnector()
                success, message = connector.connect(email, password, server)
                
                if success:
                    st.success(message)
                    
                    with st.spinner(f"Fetching up to {max_emails} emails..."):
                        emails = connector.fetch_emails(limit=max_emails)
                        connector.disconnect()
                        
                        if emails:
                            st.session_state.emails = emails
                            st.session_state.connected = True
                            
                            # Analyze emails
                            with st.spinner("Analyzing emails for phishing..."):
                                results = analyze_all_emails(
                                    emails, classifiers, preprocessor
                                )
                                st.session_state.results = results
                            
                            st.rerun()
                        else:
                            st.warning("No emails found in inbox.")
                else:
                    st.error(message)
    
    # Show results if connected
    if st.session_state.connected and st.session_state.results:
        # Disconnect button
        if st.button("🔌 Disconnect & Clear"):
            st.session_state.connected = False
            st.session_state.emails = []
            st.session_state.results = []
            st.rerun()
        
        # Render results
        render_statistics(st.session_state.results)
        st.markdown("---")
        render_email_table(st.session_state.results)
        st.markdown("---")
        render_detailed_results(st.session_state.results)
        st.markdown("---")
        render_export_section(st.session_state.results)


if __name__ == "__main__":
    main()
