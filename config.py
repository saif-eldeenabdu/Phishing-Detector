"""
Phishing Email Detection System - Configuration
================================================
PhD Dissertation Implementation

This module contains configuration constants used throughout the system.
All paths, model parameters, and feature engineering settings are centralized here.

Author: PhD Research Project
Purpose: Academic research - Phishing email detection using ML
"""

import os

# =============================================================================
# PROJECT PATHS
# =============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Dataset path
DATASET_PATH = os.path.join(DATA_DIR, "phishing_dataset.csv")

# Saved model paths
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "svm_model.pkl")
LOGREG_MODEL_PATH = os.path.join(MODELS_DIR, "logreg_model.pkl")
GRADBOOST_MODEL_PATH = os.path.join(MODELS_DIR, "gradboost_model.pkl")
TFIDF_VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

# =============================================================================
# MODEL PARAMETERS
# =============================================================================
# Support Vector Machine (SVM) - Cortes & Vapnik, 1995
SVM_PARAMS = {
    "kernel": "linear",      # Linear kernel for text classification
    "C": 1.0,                # Regularization parameter
    "probability": True,     # Enable probability estimates for confidence scores
    "random_state": 42       # Reproducibility
}

# Logistic Regression - Cox, 1958; Hosmer & Lemeshow, 2000
LOGREG_PARAMS = {
    "max_iter": 1000,        # Maximum iterations for convergence
    "C": 1.0,                # Inverse regularization strength
    "solver": "lbfgs",       # Optimization algorithm
    "random_state": 42       # Reproducibility
}

# Gradient Boosting Decision Tree - Friedman, 2001
GRADBOOST_PARAMS = {
    "n_estimators": 100,     # Number of boosting stages
    "learning_rate": 0.1,    # Shrinks contribution of each tree
    "max_depth": 3,          # Maximum depth of individual trees
    "random_state": 42       # Reproducibility
}

# =============================================================================
# TF-IDF VECTORIZER PARAMETERS
# =============================================================================
TFIDF_PARAMS = {
    "max_features": 5000,    # Maximum vocabulary size
    "min_df": 2,             # Minimum document frequency
    "max_df": 0.95,          # Maximum document frequency (remove very common words)
    "ngram_range": (1, 2),   # Unigrams and bigrams
    "sublinear_tf": True     # Apply sublinear TF scaling (1 + log(tf))
}

# =============================================================================
# EMAIL CONFIGURATION
# =============================================================================
# Default IMAP servers for common email providers
IMAP_SERVERS = {
    "gmail.com": "imap.gmail.com",
    "outlook.com": "imap-mail.outlook.com",
    "hotmail.com": "imap-mail.outlook.com",
    "yahoo.com": "imap.mail.yahoo.com",
    "icloud.com": "imap.mail.me.com"
}

DEFAULT_IMAP_PORT = 993  # SSL/TLS port
MAX_EMAILS_FETCH = 50    # Maximum emails to fetch per session

# =============================================================================
# CLASSIFICATION THRESHOLDS
# =============================================================================
PHISHING_THRESHOLD = 0.5  # Probability threshold for phishing classification
CONFIDENCE_LEVELS = {
    "high": 0.8,          # High confidence if probability > 0.8
    "medium": 0.6,        # Medium confidence if probability > 0.6
    "low": 0.5            # Low confidence otherwise
}

# =============================================================================
# CSV EXPORT COLUMNS
# =============================================================================
CSV_COLUMNS = [
    "Date",
    "Sender",
    "Subject",
    "Prediction",
    "Confidence",
    "SVM_Score",
    "LogReg_Score",
    "GradBoost_Score"
]
