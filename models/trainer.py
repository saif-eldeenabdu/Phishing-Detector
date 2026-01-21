"""
Model Training and Evaluation Module
=====================================
PhD Dissertation Implementation

This module handles training the machine learning classifiers on a
phishing email dataset and evaluating their performance using standard
classification metrics.

Evaluation Metrics:
------------------
1. Accuracy - Overall correctness: (TP + TN) / (TP + TN + FP + FN)
2. Precision - Phishing detection accuracy: TP / (TP + FP)
3. Recall - Phishing capture rate: TP / (TP + FN)
4. F1-Score - Harmonic mean of precision and recall
5. Confusion Matrix - Visual breakdown of predictions

Author: PhD Research Project
Purpose: Academic research - Training and evaluating phishing classifiers
"""

import os
import sys
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import joblib

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.preprocessor import TextPreprocessor
from models.classifiers import (
    SVMClassifier,
    LogisticRegressionClassifier,
    GradientBoostingClassifier_
)
from models.ensemble import EnsembleVoter
import config


def load_dataset(path: str) -> Tuple[pd.Series, pd.Series]:
    """
    Load and prepare the phishing email dataset.
    
    Expected CSV format:
        - Column 'Email Text' or 'text': Email content
        - Column 'Email Type' or 'label': Classification label
    
    Parameters:
        path (str): Path to the dataset CSV file
        
    Returns:
        Tuple[pd.Series, pd.Series]: (texts, labels)
    """
    print(f"Loading dataset from: {path}")
    df = pd.read_csv(path)
    
    # Handle different column naming conventions
    text_col = None
    label_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'text' in col_lower or 'body' in col_lower or 'content' in col_lower or 'email' in col_lower:
            if text_col is None:
                text_col = col
        if 'type' in col_lower or 'label' in col_lower or 'class' in col_lower:
            label_col = col
    
    if text_col is None or label_col is None:
        raise ValueError(f"Could not find required columns. Found: {df.columns.tolist()}")
    
    print(f"Using text column: '{text_col}', label column: '{label_col}'")
    
    texts = df[text_col].fillna('')
    labels = df[label_col]
    
    # Convert labels to binary (0: legitimate, 1: phishing)
    unique_labels = labels.unique()
    print(f"Unique labels found: {unique_labels}")
    
    # Handle various label formats
    if labels.dtype == 'object':
        label_mapping = {}
        for label in unique_labels:
            label_lower = str(label).lower()
            if 'phish' in label_lower or 'spam' in label_lower or 'malicious' in label_lower:
                label_mapping[label] = 1
            else:
                label_mapping[label] = 0
        labels = labels.map(label_mapping)
    
    print(f"Dataset loaded: {len(texts)} samples")
    print(f"Class distribution: {labels.value_counts().to_dict()}")
    
    return texts, labels


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray
) -> Dict[str, Any]:
    """
    Train all three classifiers on the training data.
    
    Classifiers trained:
        1. Support Vector Machine (SVM)
        2. Logistic Regression
        3. Gradient Boosting Decision Tree
    
    Parameters:
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training labels
        
    Returns:
        Dict[str, Any]: Dictionary of trained classifiers
    """
    classifiers = {}
    
    # Train SVM
    print("\n" + "="*50)
    print("Training Support Vector Machine (SVM)...")
    print("Reference: Cortes & Vapnik, 1995")
    print("="*50)
    svm = SVMClassifier(**config.SVM_PARAMS)
    svm.fit(X_train, y_train)
    classifiers['SVM'] = svm
    print("SVM training complete.")
    
    # Train Logistic Regression
    print("\n" + "="*50)
    print("Training Logistic Regression...")
    print("Reference: Cox, 1958; Hosmer & Lemeshow, 2000")
    print("="*50)
    logreg = LogisticRegressionClassifier(**config.LOGREG_PARAMS)
    logreg.fit(X_train, y_train)
    classifiers['LogReg'] = logreg
    print("Logistic Regression training complete.")
    
    # Train Gradient Boosting
    print("\n" + "="*50)
    print("Training Gradient Boosting Decision Tree...")
    print("Reference: Friedman, 2001")
    print("="*50)
    gradboost = GradientBoostingClassifier_(**config.GRADBOOST_PARAMS)
    gradboost.fit(X_train, y_train)
    classifiers['GradBoost'] = gradboost
    print("Gradient Boosting training complete.")
    
    return classifiers


def evaluate_model(
    classifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    name: str
) -> Dict[str, float]:
    """
    Evaluate a single classifier on test data.
    
    Parameters:
        classifier: Trained classifier with predict method
        X_test (np.ndarray): Test features
        y_test (np.ndarray): True labels
        name (str): Classifier name for display
        
    Returns:
        Dict[str, float]: Dictionary of evaluation metrics
    """
    y_pred = classifier.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0)
    }
    
    # Print evaluation results
    print(f"\n{'='*50}")
    print(f"Evaluation Results: {name}")
    print('='*50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"              Legit  Phish")
    print(f"Actual Legit   {cm[0][0]:5d}  {cm[0][1]:5d}")
    print(f"Actual Phish   {cm[1][0]:5d}  {cm[1][1]:5d}")
    
    return metrics


def save_models(
    classifiers: Dict[str, Any],
    preprocessor: TextPreprocessor
) -> None:
    """
    Save trained models and preprocessor to disk.
    
    Parameters:
        classifiers (dict): Trained classifiers
        preprocessor (TextPreprocessor): Fitted preprocessor
    """
    # Create models directory if needed
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    
    # Save each classifier
    print("\nSaving models...")
    classifiers['SVM'].save(config.SVM_MODEL_PATH)
    print(f"  Saved SVM to: {config.SVM_MODEL_PATH}")
    
    classifiers['LogReg'].save(config.LOGREG_MODEL_PATH)
    print(f"  Saved LogReg to: {config.LOGREG_MODEL_PATH}")
    
    classifiers['GradBoost'].save(config.GRADBOOST_MODEL_PATH)
    print(f"  Saved GradBoost to: {config.GRADBOOST_MODEL_PATH}")
    
    # Save TF-IDF vectorizer
    preprocessor.save(config.TFIDF_VECTORIZER_PATH)
    print(f"  Saved TF-IDF vectorizer to: {config.TFIDF_VECTORIZER_PATH}")
    
    print("All models saved successfully!")


def load_trained_models() -> Tuple[Dict[str, Any], TextPreprocessor]:
    """
    Load trained models and preprocessor from disk.
    
    Returns:
        Tuple[Dict[str, Any], TextPreprocessor]: Classifiers and preprocessor
    """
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
    
    return classifiers, preprocessor


def main():
    """
    Main training pipeline.
    
    Steps:
    1. Load phishing email dataset
    2. Preprocess text data
    3. Split into training and test sets
    4. Train all three classifiers
    5. Evaluate each classifier
    6. Save trained models
    """
    print("="*60)
    print("Phishing Email Detection - Model Training Pipeline")
    print("PhD Dissertation Implementation")
    print("="*60)
    
    # Check if dataset exists
    if not os.path.exists(config.DATASET_PATH):
        print(f"\nError: Dataset not found at {config.DATASET_PATH}")
        print("Please download a phishing email dataset and place it in the data folder.")
        print("Recommended: Kaggle Phishing Email Detection dataset")
        return
    
    # Load dataset
    texts, labels = load_dataset(config.DATASET_PATH)
    
    # Initialize preprocessor
    print("\nInitializing text preprocessor...")
    preprocessor = TextPreprocessor(config.TFIDF_PARAMS)
    
    # Preprocess and vectorize text
    print("Preprocessing text and creating TF-IDF features...")
    X = preprocessor.fit_transform(texts)
    y = labels.values
    
    print(f"Feature matrix shape: {X.shape}")
    
    # Split data
    print("\nSplitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y  # Maintain class distribution
    )
    print(f"Training samples: {len(y_train)}")
    print(f"Test samples: {len(y_test)}")
    
    # Train models
    classifiers = train_models(X_train, y_train)
    
    # Evaluate each model
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    all_metrics = {}
    for name, classifier in classifiers.items():
        metrics = evaluate_model(classifier, X_test, y_test, name)
        all_metrics[name] = metrics
    
    # Evaluate ensemble
    print("\n" + "="*60)
    print("ENSEMBLE (Combined) EVALUATION")
    print("="*60)
    
    ensemble = EnsembleVoter(classifiers)
    ensemble_preds = []
    for i in range(X_test.shape[0]):
        result = ensemble.predict_single(X_test[i])
        ensemble_preds.append(1 if result.prediction == "Phishing" else 0)
    
    ensemble_preds = np.array(ensemble_preds)
    ensemble_metrics = {
        'accuracy': accuracy_score(y_test, ensemble_preds),
        'precision': precision_score(y_test, ensemble_preds, zero_division=0),
        'recall': recall_score(y_test, ensemble_preds, zero_division=0),
        'f1': f1_score(y_test, ensemble_preds, zero_division=0)
    }
    
    print(f"Accuracy:  {ensemble_metrics['accuracy']:.4f}")
    print(f"Precision: {ensemble_metrics['precision']:.4f}")
    print(f"Recall:    {ensemble_metrics['recall']:.4f}")
    print(f"F1-Score:  {ensemble_metrics['f1']:.4f}")
    
    # Save models
    save_models(classifiers, preprocessor)
    
    # Summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*60)
    print("\nModel Performance Comparison:")
    print("-" * 45)
    print(f"{'Model':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12}")
    print("-" * 45)
    for name, metrics in all_metrics.items():
        print(f"{name:<15} {metrics['accuracy']:<12.4f} "
              f"{metrics['precision']:<12.4f} {metrics['recall']:<12.4f}")
    print(f"{'Ensemble':<15} {ensemble_metrics['accuracy']:<12.4f} "
          f"{ensemble_metrics['precision']:<12.4f} {ensemble_metrics['recall']:<12.4f}")
    print("-" * 45)


if __name__ == "__main__":
    main()
