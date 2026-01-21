"""
Machine Learning Classifiers for Phishing Email Detection
==========================================================
PhD Dissertation Implementation

This module implements three supervised learning algorithms for phishing
email classification. Each classifier is explicitly implemented with
parameters suitable for text classification tasks.

Algorithms Implemented:
-----------------------
1. Support Vector Machine (SVM)
   Reference: Cortes, C., & Vapnik, V. (1995). Support-vector networks.
   Machine Learning, 20(3), 273-297.
   
2. Logistic Regression
   Reference: Cox, D. R. (1958). The regression analysis of binary sequences.
   Journal of the Royal Statistical Society: Series B, 20(2), 215-232.
   
3. Gradient Boosting Decision Tree
   Reference: Friedman, J. H. (2001). Greedy function approximation:
   A gradient boosting machine. Annals of Statistics, 29(5), 1189-1232.

Author: PhD Research Project
Purpose: Academic research - Phishing email classification
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.base import BaseEstimator
import joblib


class SVMClassifier:
    """
    Support Vector Machine (SVM) Classifier for Phishing Detection
    
    SVM finds the optimal hyperplane that maximally separates phishing
    and legitimate emails in the feature space. It is particularly
    effective for high-dimensional text data.
    
    Mathematical Foundation:
    ------------------------
    SVM solves the optimization problem:
        minimize: (1/2)||w||² + C Σξᵢ
        subject to: yᵢ(w·xᵢ + b) ≥ 1 - ξᵢ, ξᵢ ≥ 0
    
    Where:
        - w: weight vector (defines the hyperplane)
        - b: bias term
        - C: regularization parameter (controls margin width vs. errors)
        - ξᵢ: slack variables (allow misclassification)
    
    Reference:
        Cortes, C., & Vapnik, V. (1995). Support-vector networks.
        Machine Learning, 20(3), 273-297.
    
    Attributes:
        model (SVC): Scikit-learn SVM classifier
        params (dict): Model hyperparameters
    """
    
    def __init__(self, **kwargs):
        """
        Initialize SVM classifier with specified parameters.
        
        Parameters:
            kernel (str): Kernel type ('linear', 'rbf', 'poly'). Default: 'linear'
            C (float): Regularization parameter. Default: 1.0
            probability (bool): Enable probability estimates. Default: True
            random_state (int): Random seed for reproducibility. Default: 42
        """
        # Default parameters optimized for text classification
        self.params = {
            'kernel': 'linear',      # Linear kernel works well for text
            'C': 1.0,                # Default regularization
            'probability': True,      # Required for confidence scores
            'random_state': 42,       # Reproducibility
            'class_weight': 'balanced'  # Handle imbalanced datasets
        }
        self.params.update(kwargs)
        
        # Initialize the SVM model
        # sklearn.svm.SVC implements C-Support Vector Classification
        self.model = SVC(**self.params)
        self._is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SVMClassifier':
        """
        Train the SVM classifier on labeled data.
        
        Parameters:
            X (np.ndarray): Feature matrix of shape (n_samples, n_features)
            y (np.ndarray): Target labels (0: legitimate, 1: phishing)
            
        Returns:
            self: Fitted classifier
        """
        self.model.fit(X, y)
        self._is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples.
        
        Parameters:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Predicted labels (0 or 1)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples.
        
        Uses Platt scaling to estimate probabilities from SVM scores.
        
        Parameters:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Probability matrix of shape (n_samples, 2)
                       Column 0: P(legitimate), Column 1: P(phishing)
        """
        return self.model.predict_proba(X)
    
    def save(self, path: str) -> None:
        """Save trained model to disk."""
        joblib.dump(self.model, path)
    
    def load(self, path: str) -> None:
        """Load trained model from disk."""
        self.model = joblib.load(path)
        self._is_fitted = True


class LogisticRegressionClassifier:
    """
    Logistic Regression Classifier for Phishing Detection
    
    Logistic Regression models the probability that an email is phishing
    using the logistic (sigmoid) function. It is interpretable and
    provides well-calibrated probability estimates.
    
    Mathematical Foundation:
    ------------------------
    Logistic Regression models:
        P(y=1|x) = σ(w·x + b) = 1 / (1 + e^(-(w·x + b)))
    
    The model is trained by minimizing the log-loss:
        L(w) = -Σ[yᵢ log(p̂ᵢ) + (1-yᵢ) log(1-p̂ᵢ)] + λ||w||²
    
    Where:
        - σ: sigmoid function
        - w: weight vector
        - b: bias term
        - λ: L2 regularization strength (λ = 1/C)
    
    Reference:
        Cox, D. R. (1958). The regression analysis of binary sequences.
        Journal of the Royal Statistical Society: Series B, 20(2), 215-232.
        
        Hosmer, D. W., & Lemeshow, S. (2000). Applied Logistic Regression.
        Wiley Series in Probability and Statistics.
    
    Attributes:
        model (LogisticRegression): Scikit-learn logistic regression classifier
        params (dict): Model hyperparameters
    """
    
    def __init__(self, **kwargs):
        """
        Initialize Logistic Regression classifier with specified parameters.
        
        Parameters:
            max_iter (int): Maximum iterations for solver. Default: 1000
            C (float): Inverse regularization strength. Default: 1.0
            solver (str): Optimization algorithm. Default: 'lbfgs'
            random_state (int): Random seed. Default: 42
        """
        # Default parameters for text classification
        self.params = {
            'max_iter': 1000,         # Ensure convergence
            'C': 1.0,                 # Default regularization
            'solver': 'lbfgs',        # L-BFGS optimization
            'random_state': 42,       # Reproducibility
            'class_weight': 'balanced'  # Handle imbalanced datasets
        }
        self.params.update(kwargs)
        
        # Initialize Logistic Regression model
        # sklearn.linear_model.LogisticRegression implements L2-regularized
        # logistic regression with various optimization solvers
        self.model = LogisticRegression(**self.params)
        self._is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionClassifier':
        """
        Train the Logistic Regression classifier on labeled data.
        
        Parameters:
            X (np.ndarray): Feature matrix of shape (n_samples, n_features)
            y (np.ndarray): Target labels (0: legitimate, 1: phishing)
            
        Returns:
            self: Fitted classifier
        """
        self.model.fit(X, y)
        self._is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples.
        
        Parameters:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Predicted labels (0 or 1)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples.
        
        Parameters:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Probability matrix of shape (n_samples, 2)
                       Column 0: P(legitimate), Column 1: P(phishing)
        """
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance from model coefficients.
        
        In Logistic Regression, the magnitude of coefficients indicates
        the importance of each feature for classification.
        
        Returns:
            np.ndarray: Absolute coefficient values
        """
        return np.abs(self.model.coef_[0])
    
    def save(self, path: str) -> None:
        """Save trained model to disk."""
        joblib.dump(self.model, path)
    
    def load(self, path: str) -> None:
        """Load trained model from disk."""
        self.model = joblib.load(path)
        self._is_fitted = True


class GradientBoostingClassifier_:
    """
    Gradient Boosting Decision Tree Classifier for Phishing Detection
    
    Gradient Boosting builds an ensemble of weak decision trees sequentially,
    where each tree corrects the errors of the previous ones. It is highly
    effective for complex classification tasks.
    
    Mathematical Foundation:
    ------------------------
    Gradient Boosting optimizes:
        F_m(x) = F_{m-1}(x) + γ_m h_m(x)
    
    Where:
        - F_m: ensemble model at stage m
        - h_m: weak learner (decision tree) fitted to pseudo-residuals
        - γ_m: step size (learning rate × tree prediction)
    
    The pseudo-residuals are the negative gradient of the loss function:
        r_im = -[∂L(yᵢ, F(xᵢ)) / ∂F(xᵢ)]_{F=F_{m-1}}
    
    Reference:
        Friedman, J. H. (2001). Greedy function approximation:
        A gradient boosting machine. Annals of Statistics, 29(5), 1189-1232.
    
    Attributes:
        model (GradientBoostingClassifier): Scikit-learn gradient boosting
        params (dict): Model hyperparameters
    """
    
    def __init__(self, **kwargs):
        """
        Initialize Gradient Boosting classifier with specified parameters.
        
        Parameters:
            n_estimators (int): Number of boosting stages. Default: 100
            learning_rate (float): Shrinkage parameter. Default: 0.1
            max_depth (int): Maximum tree depth. Default: 3
            random_state (int): Random seed. Default: 42
        """
        # Default parameters for gradient boosting
        self.params = {
            'n_estimators': 100,      # Number of trees
            'learning_rate': 0.1,     # Learning rate (shrinkage)
            'max_depth': 3,           # Tree depth (prevent overfitting)
            'random_state': 42,       # Reproducibility
            'min_samples_split': 5,   # Minimum samples to split a node
            'min_samples_leaf': 2     # Minimum samples in leaf nodes
        }
        self.params.update(kwargs)
        
        # Initialize Gradient Boosting model
        # sklearn.ensemble.GradientBoostingClassifier implements
        # Friedman's gradient boosting for classification
        self.model = GradientBoostingClassifier(**self.params)
        self._is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'GradientBoostingClassifier_':
        """
        Train the Gradient Boosting classifier on labeled data.
        
        Parameters:
            X (np.ndarray): Feature matrix of shape (n_samples, n_features)
            y (np.ndarray): Target labels (0: legitimate, 1: phishing)
            
        Returns:
            self: Fitted classifier
        """
        self.model.fit(X, y)
        self._is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples.
        
        Parameters:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Predicted labels (0 or 1)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples.
        
        Parameters:
            X (np.ndarray): Feature matrix
            
        Returns:
            np.ndarray: Probability matrix of shape (n_samples, 2)
                       Column 0: P(legitimate), Column 1: P(phishing)
        """
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance based on impurity decrease.
        
        In Gradient Boosting, feature importance is computed as the
        total decrease in node impurity weighted by the probability
        of reaching that node.
        
        Returns:
            np.ndarray: Feature importance values
        """
        return self.model.feature_importances_
    
    def save(self, path: str) -> None:
        """Save trained model to disk."""
        joblib.dump(self.model, path)
    
    def load(self, path: str) -> None:
        """Load trained model from disk."""
        self.model = joblib.load(path)
        self._is_fitted = True


def get_classifier(name: str, **kwargs) -> BaseEstimator:
    """
    Factory function to get a classifier by name.
    
    Parameters:
        name (str): Classifier name ('svm', 'logreg', 'gradboost')
        **kwargs: Additional parameters for the classifier
        
    Returns:
        Classifier instance
        
    Raises:
        ValueError: If unknown classifier name
    """
    classifiers = {
        'svm': SVMClassifier,
        'logreg': LogisticRegressionClassifier,
        'gradboost': GradientBoostingClassifier_
    }
    
    if name.lower() not in classifiers:
        raise ValueError(f"Unknown classifier: {name}. "
                        f"Available: {list(classifiers.keys())}")
    
    return classifiers[name.lower()](**kwargs)
