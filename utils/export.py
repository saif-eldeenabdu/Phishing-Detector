"""
CSV Export Utility for Phishing Detection Results
===================================================
PhD Dissertation Implementation

This module handles exporting phishing detection results to CSV format
for data analysis and academic reporting.

Author: PhD Research Project
Purpose: Academic research - Result storage and export
"""

import os
import csv
from datetime import datetime
from typing import List, Dict, Any, Optional
import pandas as pd

# Add project root to path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


def export_results_to_csv(
    results: List[Dict[str, Any]],
    output_path: Optional[str] = None,
    append: bool = False
) -> str:
    """
    Export phishing detection results to a CSV file.
    
    Exported fields:
    - Date: When the email was received
    - Sender: Email sender address
    - Subject: Email subject line
    - Prediction: "Phishing" or "Legitimate"
    - Confidence: Confidence score (0.0 to 1.0)
    - SVM_Score: SVM classifier probability
    - LogReg_Score: Logistic Regression probability
    - GradBoost_Score: Gradient Boosting probability
    
    Parameters:
        results (List[Dict]): List of result dictionaries
        output_path (str, optional): Output file path. If None, uses timestamp.
        append (bool): If True, append to existing file
        
    Returns:
        str: Path to the saved CSV file
    """
    # Create results directory if needed
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    # Generate filename with timestamp if not provided
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(
            config.RESULTS_DIR,
            f"phishing_analysis_{timestamp}.csv"
        )
    
    # Prepare data for export
    export_data = []
    for result in results:
        row = {
            'Date': result.get('date', ''),
            'Sender': result.get('sender', ''),
            'Subject': result.get('subject', ''),
            'Prediction': result.get('prediction', ''),
            'Confidence': round(result.get('confidence', 0), 4),
            'SVM_Score': round(result.get('svm_score', 0), 4),
            'LogReg_Score': round(result.get('logreg_score', 0), 4),
            'GradBoost_Score': round(result.get('gradboost_score', 0), 4)
        }
        export_data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(export_data)
    
    # Export to CSV
    mode = 'a' if append else 'w'
    header = not append or not os.path.exists(output_path)
    
    df.to_csv(output_path, mode=mode, header=header, index=False)
    
    return output_path


def load_results_from_csv(path: str) -> List[Dict[str, Any]]:
    """
    Load previously saved results from CSV.
    
    Parameters:
        path (str): Path to CSV file
        
    Returns:
        List[Dict]: List of result dictionaries
    """
    if not os.path.exists(path):
        return []
    
    df = pd.read_csv(path)
    return df.to_dict('records')


def get_results_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate a summary of analysis results.
    
    Parameters:
        results (List[Dict]): Analysis results
        
    Returns:
        Dict: Summary statistics
    """
    if not results:
        return {
            'total_emails': 0,
            'phishing_count': 0,
            'legitimate_count': 0,
            'phishing_percentage': 0,
            'avg_confidence': 0
        }
    
    phishing_count = sum(
        1 for r in results 
        if r.get('prediction', '').lower() == 'phishing'
    )
    
    total = len(results)
    
    confidences = [r.get('confidence', 0) for r in results]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
    
    return {
        'total_emails': total,
        'phishing_count': phishing_count,
        'legitimate_count': total - phishing_count,
        'phishing_percentage': round(phishing_count / total * 100, 2),
        'avg_confidence': round(avg_confidence, 4)
    }


def format_result_for_display(result: Dict[str, Any]) -> Dict[str, str]:
    """
    Format a result dictionary for UI display.
    
    Parameters:
        result (Dict): Raw result dictionary
        
    Returns:
        Dict[str, str]: Formatted for display
    """
    confidence = result.get('confidence', 0)
    
    # Confidence level label
    if confidence >= 0.8:
        confidence_label = "High"
    elif confidence >= 0.6:
        confidence_label = "Medium"
    else:
        confidence_label = "Low"
    
    return {
        'Date': str(result.get('date', '')),
        'From': result.get('sender', 'Unknown'),
        'Subject': result.get('subject', '(No Subject)'),
        'Preview': result.get('preview', '')[:100],
        'Prediction': result.get('prediction', 'Unknown'),
        'Confidence': f"{confidence:.1%} ({confidence_label})",
        'Risk': "🔴 High" if result.get('prediction') == 'Phishing' else "🟢 Safe"
    }
