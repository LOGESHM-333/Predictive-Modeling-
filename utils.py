"""
Utility functions and configurations for predictive modeling
"""

import os
import json
from datetime import datetime


class ProjectConfig:
    """Configuration settings for the project"""
    
    # Dataset settings
    DATASET_RANDOM_STATE = 42
    DATASET_TEST_SIZE = 0.2
    
    # Model parameters
    MODEL_PARAMS = {
        'LogisticRegression': {
            'max_iter': 1000,
            'random_state': 42,
        },
        'DecisionTree': {
            'max_depth': 10,
            'min_samples_split': 5,
            'random_state': 42,
        },
        'RandomForest': {
            'n_estimators': 100,
            'max_depth': 15,
            'random_state': 42,
            'n_jobs': -1,
        }
    }
    
    # Output settings
    OUTPUT_DIR = 'outputs'
    VISUALIZATION_FORMAT = 'png'
    VISUALIZATION_DPI = 300
    
    # Cross-validation
    CV_FOLDS = 5


def ensure_output_directory():
    """Create output directory if it doesn't exist"""
    if not os.path.exists(ProjectConfig.OUTPUT_DIR):
        os.makedirs(ProjectConfig.OUTPUT_DIR)
        print(f"✓ Created output directory: {ProjectConfig.OUTPUT_DIR}")


def save_results_json(results, filename='results.json'):
    """Save results to JSON file"""
    ensure_output_directory()
    
    # Convert numpy types to Python types for JSON serialization
    results_serializable = {}
    for model_name, metrics in results.items():
        results_serializable[model_name] = {
            k: float(v) if hasattr(v, 'item') else v 
            for k, v in metrics.items()
        }
    
    filepath = os.path.join(ProjectConfig.OUTPUT_DIR, filename)
    with open(filepath, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"✓ Results saved to: {filepath}")
    return filepath


def generate_report_summary(results):
    """Generate text summary of results"""
    summary = "\n" + "="*70 + "\n"
    summary += "PREDICTIVE MODELING RESULTS SUMMARY\n"
    summary += "="*70 + "\n"
    summary += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    
    # Best model
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    summary += f"Best Model: {best_model[0]}\n"
    summary += f"  Accuracy: {best_model[1]['accuracy']:.4f}\n"
    summary += f"  F1-Score: {best_model[1]['f1']:.4f}\n\n"
    
    # All models
    summary += "All Models Performance:\n"
    summary += "-"*70 + "\n"
    for model_name, metrics in sorted(results.items(), 
                                     key=lambda x: x[1]['accuracy'], 
                                     reverse=True):
        summary += f"\n{model_name}:\n"
        summary += f"  Accuracy:  {metrics['accuracy']:.4f}\n"
        summary += f"  Precision: {metrics['precision']:.4f}\n"
        summary += f"  Recall:    {metrics['recall']:.4f}\n"
        summary += f"  F1-Score:  {metrics['f1']:.4f}\n"
    
    summary += "\n" + "="*70 + "\n"
    
    return summary


def save_report(results, filename='results_summary.txt'):
    """Save report to text file"""
    ensure_output_directory()
    
    report = generate_report_summary(results)
    filepath = os.path.join(ProjectConfig.OUTPUT_DIR, filename)
    
    with open(filepath, 'w') as f:
        f.write(report)
    
    print(f"✓ Report saved to: {filepath}")
    return filepath


# Utility functions for model evaluation
def get_metrics_dataframe(results):
    """Convert results dict to pandas DataFrame"""
    import pandas as pd
    return pd.DataFrame(results).T[['accuracy', 'precision', 'recall', 'f1']]


def get_best_model(results):
    """Get best performing model"""
    return max(results.items(), key=lambda x: x[1]['accuracy'])[0]


def get_model_ranking(results):
    """Get models ranked by accuracy"""
    return sorted(results.items(), 
                 key=lambda x: x[1]['accuracy'], 
                 reverse=True)


# Data utilities
def get_class_distribution(y):
    """Get distribution of classes in target variable"""
    import numpy as np
    unique, counts = np.unique(y, return_counts=True)
    distribution = dict(zip(unique, counts))
    return distribution


def get_feature_statistics(X, feature_names=None):
    """Get statistics for each feature"""
    import numpy as np
    import pandas as pd
    
    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(X.shape[1])]
    
    stats = pd.DataFrame({
        'Feature': feature_names,
        'Mean': np.mean(X, axis=0),
        'Std': np.std(X, axis=0),
        'Min': np.min(X, axis=0),
        'Max': np.max(X, axis=0),
    })
    
    return stats


# Constants for output
COLORS = {
    'Logistic Regression': 'steelblue',
    'Decision Tree': 'forestgreen',
    'Random Forest': 'purple',
}

MARKERS = {
    'Logistic Regression': 'o',
    'Decision Tree': 's',
    'Random Forest': '^',
}
