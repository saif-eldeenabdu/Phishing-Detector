"""
Ensemble Voting Mechanism for Phishing Email Detection
=======================================================
PhD Dissertation Implementation

This module implements an ensemble voting mechanism that combines
predictions from multiple classifiers (SVM, Logistic Regression,
and Gradient Boosting) to produce a final phishing classification.

Ensemble Methods Reference:
---------------------------
Dietterich, T. G. (2000). Ensemble methods in machine learning.
International Workshop on Multiple Classifier Systems, 1-15.

Author: PhD Research Project
Purpose: Academic research - Ensemble classification for phishing detection
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class PredictionResult:
    """
    Data class to hold prediction results from the ensemble.
    
    Attributes:
        prediction (str): Final classification ('Phishing' or 'Legitimate')
        confidence (float): Confidence score (0.0 to 1.0)
        phishing_probability (float): Probability of being phishing
        individual_scores (dict): Scores from each classifier
    """
    prediction: str
    confidence: float
    phishing_probability: float
    individual_scores: Dict[str, float]


class EnsembleVoter:
    """
    Ensemble Voting Mechanism for Combining Multiple Classifiers
    
    This class implements a soft voting ensemble that combines probability
    predictions from multiple classifiers. The final prediction is based
    on the weighted average of predicted probabilities.
    
    Voting Strategies:
    ------------------
    1. Hard Voting: Majority vote based on predicted labels
       - Final = mode(predictions)
       
    2. Soft Voting (default): Average of probability predictions
       - Final = mean(probabilities) > threshold
       
    3. Weighted Voting: Weighted average based on classifier confidence
       - Final = weighted_mean(probabilities) > threshold
    
    Reference:
        Kuncheva, L. I. (2004). Combining Pattern Classifiers:
        Methods and Algorithms. Wiley-Interscience.
    
    Attributes:
        classifiers (dict): Dictionary of fitted classifiers
        weights (dict): Optional weights for each classifier
        threshold (float): Classification threshold (default: 0.5)
    """
    
    def __init__(
        self,
        classifiers: Dict[str, object],
        weights: Optional[Dict[str, float]] = None,
        threshold: float = 0.5
    ):
        """
        Initialize the ensemble voter.
        
        Parameters:
            classifiers (dict): Dictionary mapping names to classifier objects
            weights (dict, optional): Weights for each classifier. If None,
                                     equal weights are used.
            threshold (float): Probability threshold for phishing classification
        """
        self.classifiers = classifiers
        self.threshold = threshold
        
        # Initialize weights
        if weights is None:
            # Equal weights for all classifiers
            n_classifiers = len(classifiers)
            self.weights = {name: 1.0 / n_classifiers 
                          for name in classifiers.keys()}
        else:
            # Normalize provided weights
            total = sum(weights.values())
            self.weights = {name: w / total for name, w in weights.items()}
    
    def predict_single(self, features: np.ndarray) -> PredictionResult:
        """
        Get ensemble prediction for a single sample.
        
        Parameters:
            features (np.ndarray): Feature vector of shape (1, n_features)
            
        Returns:
            PredictionResult: Prediction with confidence and individual scores
        """
        # Ensure features is 2D
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        individual_scores = {}
        weighted_prob = 0.0
        
        # Get predictions from each classifier
        for name, classifier in self.classifiers.items():
            # Get probability of phishing (class 1)
            proba = classifier.predict_proba(features)[0, 1]
            individual_scores[name] = proba
            weighted_prob += self.weights[name] * proba
        
        # Determine final prediction
        is_phishing = weighted_prob >= self.threshold
        prediction = "Phishing" if is_phishing else "Legitimate"
        
        # Calculate confidence based on distance from threshold
        # Higher distance from 0.5 means higher confidence
        confidence = abs(weighted_prob - 0.5) * 2  # Scale to 0-1
        
        return PredictionResult(
            prediction=prediction,
            confidence=confidence,
            phishing_probability=weighted_prob,
            individual_scores=individual_scores
        )
    
    def predict_batch(
        self, 
        features: np.ndarray
    ) -> List[PredictionResult]:
        """
        Get ensemble predictions for multiple samples.
        
        Parameters:
            features (np.ndarray): Feature matrix of shape (n_samples, n_features)
            
        Returns:
            List[PredictionResult]: Predictions for each sample
        """
        results = []
        for i in range(features.shape[0]):
            result = self.predict_single(features[i])
            results.append(result)
        return results
    
    def hard_vote(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Perform hard voting (majority vote) for a single sample.
        
        Parameters:
            features (np.ndarray): Feature vector
            
        Returns:
            Tuple[str, float]: (prediction, agreement_ratio)
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        votes = []
        for name, classifier in self.classifiers.items():
            pred = classifier.predict(features)[0]
            votes.append(pred)
        
        # Count votes
        phishing_votes = sum(votes)
        total_votes = len(votes)
        
        # Majority decision
        is_phishing = phishing_votes > total_votes / 2
        prediction = "Phishing" if is_phishing else "Legitimate"
        
        # Agreement ratio as confidence
        agreement = max(phishing_votes, total_votes - phishing_votes) / total_votes
        
        return prediction, agreement
    
    def get_classifier_agreement(self, features: np.ndarray) -> Dict[str, str]:
        """
        Get individual predictions from each classifier for transparency.
        
        Parameters:
            features (np.ndarray): Feature vector
            
        Returns:
            Dict[str, str]: Mapping of classifier names to their predictions
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        predictions = {}
        for name, classifier in self.classifiers.items():
            pred = classifier.predict(features)[0]
            predictions[name] = "Phishing" if pred == 1 else "Legitimate"
        
        return predictions


def combine_predictions(
    svm_prob: float,
    logreg_prob: float,
    gradboost_prob: float,
    weights: Optional[Tuple[float, float, float]] = None,
    threshold: float = 0.5
) -> PredictionResult:
    """
    Convenience function to combine predictions from the three classifiers.
    
    This function provides a simple interface for combining probability
    predictions without needing to instantiate the EnsembleVoter class.
    
    Parameters:
        svm_prob (float): Phishing probability from SVM
        logreg_prob (float): Phishing probability from Logistic Regression
        gradboost_prob (float): Phishing probability from Gradient Boosting
        weights (tuple, optional): Weights for (SVM, LogReg, GradBoost)
        threshold (float): Classification threshold
        
    Returns:
        PredictionResult: Combined prediction
    """
    if weights is None:
        weights = (1/3, 1/3, 1/3)
    
    # Normalize weights
    total = sum(weights)
    weights = tuple(w / total for w in weights)
    
    # Calculate weighted average
    weighted_prob = (
        weights[0] * svm_prob +
        weights[1] * logreg_prob +
        weights[2] * gradboost_prob
    )
    
    # Determine prediction
    is_phishing = weighted_prob >= threshold
    prediction = "Phishing" if is_phishing else "Legitimate"
    
    # Calculate confidence
    confidence = abs(weighted_prob - 0.5) * 2
    
    return PredictionResult(
        prediction=prediction,
        confidence=confidence,
        phishing_probability=weighted_prob,
        individual_scores={
            'SVM': svm_prob,
            'LogReg': logreg_prob,
            'GradBoost': gradboost_prob
        }
    )
