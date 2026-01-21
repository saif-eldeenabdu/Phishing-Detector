"""
Text Preprocessing Module for Phishing Email Detection
=======================================================
PhD Dissertation Implementation

This module implements the feature engineering pipeline for email text processing.
The preprocessing steps follow standard NLP practices for text classification:

1. Lowercasing - Normalize all text to lowercase
2. Tokenization - Split text into individual words/tokens
3. Stopword Removal - Remove common English words that don't carry meaning
4. TF-IDF Vectorization - Convert text to numerical feature vectors

References:
-----------
- TF-IDF: Salton, G., & Buckley, C. (1988). Term-weighting approaches in 
  automatic text retrieval. Information Processing & Management, 24(5), 513-523.
- Stopword Removal: Wilbur, W. J., & Sirotkin, K. (1992). The automatic 
  identification of stop words. Journal of Information Science, 18(1), 45-55.

Author: PhD Research Project
Purpose: Academic research - Text preprocessing for phishing detection
"""

import re
import string
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Ensure NLTK data is downloaded
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


class TextPreprocessor:
    """
    Text Preprocessing Pipeline for Phishing Email Detection
    
    This class implements a complete text preprocessing pipeline suitable
    for machine learning classification of phishing emails. Each step is
    explicitly implemented for transparency and academic citation.
    
    Attributes:
        stop_words (set): Set of English stopwords to remove
        tfidf_vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer
    
    Example:
        >>> preprocessor = TextPreprocessor()
        >>> texts = ["Click here to claim your prize!", "Meeting at 3pm tomorrow"]
        >>> features = preprocessor.fit_transform(texts)
    """
    
    def __init__(self, tfidf_params: Optional[dict] = None):
        """
        Initialize the TextPreprocessor with TF-IDF parameters.
        
        Parameters:
            tfidf_params (dict, optional): Parameters for TfidfVectorizer.
                Defaults to standard configuration if not provided.
        """
        # Load English stopwords from NLTK
        # Stopwords are common words (the, is, at, etc.) that typically
        # don't contribute to classification tasks
        self.stop_words = set(stopwords.words('english'))
        
        # Default TF-IDF parameters optimized for email classification
        default_params = {
            "max_features": 5000,    # Vocabulary size limit
            "min_df": 2,             # Minimum document frequency
            "max_df": 0.95,          # Maximum document frequency
            "ngram_range": (1, 2),   # Unigrams and bigrams
            "sublinear_tf": True     # Logarithmic TF scaling
        }
        
        # Merge custom parameters with defaults
        params = {**default_params, **(tfidf_params or {})}
        
        # Initialize TF-IDF Vectorizer
        # TF-IDF (Term Frequency-Inverse Document Frequency) converts text
        # to numerical vectors based on word importance
        self.tfidf_vectorizer = TfidfVectorizer(**params)
        self._is_fitted = False
    
    def _lowercase(self, text: str) -> str:
        """
        Step 1: Lowercasing
        
        Convert all characters to lowercase to ensure consistency.
        This prevents the model from treating "URGENT" and "urgent" as
        different words.
        
        Parameters:
            text (str): Input text
            
        Returns:
            str: Lowercased text
        """
        return text.lower()
    
    def _remove_html_tags(self, text: str) -> str:
        """
        Remove HTML tags from email body.
        
        Many phishing emails contain HTML formatting that should be
        stripped for pure text analysis.
        
        Parameters:
            text (str): Input text possibly containing HTML
            
        Returns:
            str: Text with HTML tags removed
        """
        # Regex pattern to match HTML tags
        html_pattern = re.compile(r'<[^>]+>')
        return html_pattern.sub(' ', text)
    
    def _remove_urls(self, text: str) -> str:
        """
        Remove URLs from text while counting them as a feature.
        
        URLs are common in phishing emails. We remove them from text
        but the count is used as a separate feature.
        
        Parameters:
            text (str): Input text
            
        Returns:
            str: Text with URLs removed
        """
        url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|'
            r'(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        return url_pattern.sub(' ', text)
    
    def _remove_special_characters(self, text: str) -> str:
        """
        Remove special characters and punctuation.
        
        Keeps only alphanumeric characters and spaces for cleaner
        tokenization.
        
        Parameters:
            text (str): Input text
            
        Returns:
            str: Text with special characters removed
        """
        # Keep only letters, numbers, and spaces
        return re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Step 2: Tokenization
        
        Split text into individual word tokens using NLTK's word_tokenize.
        This is more sophisticated than simple whitespace splitting as it
        handles contractions and punctuation properly.
        
        Parameters:
            text (str): Input text
            
        Returns:
            List[str]: List of tokens
        """
        return word_tokenize(text)
    
    def _remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Step 3: Stopword Removal
        
        Remove common English words that don't contribute to classification.
        Examples: 'the', 'is', 'at', 'which', 'on', etc.
        
        Parameters:
            tokens (List[str]): List of word tokens
            
        Returns:
            List[str]: Filtered tokens without stopwords
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def _preprocess_single(self, text: str) -> str:
        """
        Apply all preprocessing steps to a single text.
        
        Pipeline:
        1. Remove HTML tags
        2. Remove URLs
        3. Lowercase
        4. Remove special characters
        5. Tokenize
        6. Remove stopwords
        7. Rejoin tokens
        
        Parameters:
            text (str): Raw email text
            
        Returns:
            str: Preprocessed text ready for TF-IDF
        """
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        
        # Step-by-step preprocessing
        text = self._remove_html_tags(text)
        text = self._remove_urls(text)
        text = self._lowercase(text)
        text = self._remove_special_characters(text)
        tokens = self._tokenize(text)
        tokens = self._remove_stopwords(tokens)
        
        # Rejoin tokens for TF-IDF vectorization
        return ' '.join(tokens)
    
    def preprocess(self, texts: Union[List[str], pd.Series]) -> List[str]:
        """
        Preprocess a collection of texts.
        
        Parameters:
            texts: List or Series of raw text strings
            
        Returns:
            List[str]: Preprocessed texts
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        
        return [self._preprocess_single(text) for text in texts]
    
    def fit(self, texts: Union[List[str], pd.Series]) -> 'TextPreprocessor':
        """
        Fit the TF-IDF vectorizer on training texts.
        
        Step 4: TF-IDF Vectorization (fitting phase)
        
        TF-IDF calculates:
        - TF (Term Frequency): How often a word appears in a document
        - IDF (Inverse Document Frequency): How rare a word is across all documents
        - TF-IDF = TF * IDF (words that are frequent in one doc but rare overall
          get higher weights)
        
        Parameters:
            texts: Training texts to fit the vectorizer
            
        Returns:
            self: Fitted preprocessor
        """
        preprocessed = self.preprocess(texts)
        self.tfidf_vectorizer.fit(preprocessed)
        self._is_fitted = True
        return self
    
    def transform(self, texts: Union[List[str], pd.Series]) -> np.ndarray:
        """
        Transform texts to TF-IDF feature vectors.
        
        Step 4: TF-IDF Vectorization (transform phase)
        
        Parameters:
            texts: Texts to transform
            
        Returns:
            np.ndarray: TF-IDF feature matrix (n_samples, n_features)
        """
        if not self._is_fitted:
            raise ValueError("TextPreprocessor must be fitted before transform. "
                           "Call fit() or fit_transform() first.")
        
        preprocessed = self.preprocess(texts)
        return self.tfidf_vectorizer.transform(preprocessed).toarray()
    
    def fit_transform(self, texts: Union[List[str], pd.Series]) -> np.ndarray:
        """
        Fit vectorizer and transform texts in one step.
        
        Parameters:
            texts: Training texts
            
        Returns:
            np.ndarray: TF-IDF feature matrix
        """
        preprocessed = self.preprocess(texts)
        self._is_fitted = True
        return self.tfidf_vectorizer.fit_transform(preprocessed).toarray()
    
    def save(self, path: str) -> None:
        """
        Save the fitted TF-IDF vectorizer to disk.
        
        Parameters:
            path (str): File path for saving
        """
        joblib.dump(self.tfidf_vectorizer, path)
    
    def load(self, path: str) -> None:
        """
        Load a fitted TF-IDF vectorizer from disk.
        
        Parameters:
            path (str): File path to load from
        """
        self.tfidf_vectorizer = joblib.load(path)
        self._is_fitted = True


def extract_email_features(text: str) -> dict:
    """
    Extract additional phishing indicator features from email text.
    
    These features supplement TF-IDF with domain-specific indicators
    commonly associated with phishing emails.
    
    Parameters:
        text (str): Raw email text
        
    Returns:
        dict: Dictionary of extracted features
    """
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    
    text_lower = text.lower()
    
    # Count URLs (phishing emails often contain multiple links)
    url_pattern = re.compile(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|'
        r'(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    )
    url_count = len(url_pattern.findall(text))
    
    # Common phishing keywords
    phishing_keywords = [
        'urgent', 'verify', 'account', 'suspended', 'confirm',
        'password', 'click', 'immediately', 'expire', 'limited',
        'winner', 'congratulations', 'prize', 'claim', 'bank',
        'security', 'update', 'login', 'credentials', 'ssn'
    ]
    keyword_count = sum(1 for kw in phishing_keywords if kw in text_lower)
    
    # Presence of money-related patterns
    money_pattern = re.compile(r'\$[\d,]+|\d+\s*(?:dollars?|usd)', re.IGNORECASE)
    has_money_reference = len(money_pattern.findall(text)) > 0
    
    # Exclamation marks (urgency indicator)
    exclamation_count = text.count('!')
    
    # ALL CAPS words (shouting, urgency)
    words = text.split()
    caps_words = sum(1 for w in words if w.isupper() and len(w) > 2)
    
    return {
        'url_count': url_count,
        'phishing_keyword_count': keyword_count,
        'has_money_reference': int(has_money_reference),
        'exclamation_count': min(exclamation_count, 10),  # Cap at 10
        'caps_word_count': min(caps_words, 10)  # Cap at 10
    }
