"""
Predictive Modeling Using Machine Learning
================================================
Demonstrates supervised learning with multiple algorithms,
model evaluation, and performance visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')


class PredictiveModelPipeline:
    """
    Complete pipeline for building and evaluating predictive models.
    """
    
    def __init__(self, dataset_type='cancer'):
        """
        Initialize the pipeline with a dataset.
        
        Parameters:
        -----------
        dataset_type : str
            'cancer' for breast cancer dataset (classification)
            'iris' for iris dataset (multiclass classification)
        """
        self.dataset_type = dataset_type
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.predictions = {}
        self.probabilities = {}
        self.results = {}
        
    def load_data(self):
        """Load and prepare the dataset."""
        print("=" * 60)
        print("STEP 1: Loading Data")
        print("=" * 60)
        
        if self.dataset_type == 'cancer':
            data = load_breast_cancer()
            print(f"Dataset: Breast Cancer Classification")
            print(f"Task: Predict if tumor is malignant (1) or benign (0)")
        else:  # iris
            data = load_iris()
            print(f"Dataset: Iris Flower Classification")
            print(f"Task: Predict iris species")
        
        X = data.data
        y = data.target
        
        print(f"Features: {data.feature_names}")
        print(f"Number of samples: {X.shape[0]}")
        print(f"Number of features: {X.shape[1]}")
        print(f"Target classes: {np.unique(y)}")
        print(f"Class distribution: {np.bincount(y)}\n")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Standardize features
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(self.X_train)
        self.X_test = scaler.transform(self.X_test)
        
        print(f"Training set size: {self.X_train.shape[0]}")
        print(f"Test set size: {self.X_test.shape[0]}\n")
        
    def train_models(self):
        """Train multiple models."""
        print("=" * 60)
        print("STEP 2: Training Models")
        print("=" * 60)
        
        # 1. Logistic Regression
        print("\n1. Training Logistic Regression...")
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(self.X_train, self.y_train)
        self.models['Logistic Regression'] = lr_model
        print(f"   ✓ Model trained")
        
        # 2. Decision Tree
        print("\n2. Training Decision Tree...")
        dt_model = DecisionTreeClassifier(
            max_depth=10, min_samples_split=5, random_state=42
        )
        dt_model.fit(self.X_train, self.y_train)
        self.models['Decision Tree'] = dt_model
        print(f"   ✓ Model trained")
        
        # 3. Random Forest
        print("\n3. Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
        )
        rf_model.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = rf_model
        print(f"   ✓ Model trained\n")
        
    def evaluate_models(self):
        """Evaluate all models on the test set."""
        print("=" * 60)
        print("STEP 3: Model Evaluation")
        print("=" * 60)
        
        for model_name, model in self.models.items():
            print(f"\n{model_name}:")
            print("-" * 40)
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_prob = model.predict_proba(self.X_test)
            
            self.predictions[model_name] = y_pred
            self.probabilities[model_name] = y_prob
            
            # Metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            
            self.results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred,
                'probabilities': y_prob
            }
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
            print(f"Cross-Val: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
            # Classification report
            print("\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
    
    def visualize_confusion_matrices(self):
        """Visualize confusion matrices for all models."""
        print("\n" + "=" * 60)
        print("STEP 4: Visualizing Confusion Matrices")
        print("=" * 60)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        for idx, (model_name, y_pred) in enumerate(self.predictions.items()):
            cm = confusion_matrix(self.y_test, y_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(ax=axes[idx], cmap='Blues')
            axes[idx].set_title(f'{model_name}\nConfusion Matrix')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrices saved as 'confusion_matrices.png'")
        plt.show()
    
    def visualize_roc_curves(self):
        """Visualize ROC curves for all models."""
        print("\nGenerating ROC Curves...")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for model_name, y_prob in self.probabilities.items():
            # For binary classification, use the positive class probability
            if y_prob.shape[1] == 2:
                fpr, tpr, _ = roc_curve(self.y_test, y_prob[:, 1])
                roc_auc = auc(fpr, tpr)
            else:
                # For multiclass, use one-vs-rest
                from sklearn.preprocessing import label_binarize
                y_test_bin = label_binarize(self.y_test, classes=np.unique(self.y_test))
                fpr, tpr, roc_auc = {}, {}, {}
                
                for i in range(y_test_bin.shape[1]):
                    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])
                
                # Plot average
                all_fpr = np.unique(np.concatenate([fpr[i] for i in range(len(fpr))]))
                mean_tpr = np.zeros_like(all_fpr)
                for i in range(y_test_bin.shape[1]):
                    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
                mean_tpr /= y_test_bin.shape[1]
                fpr = all_fpr
                tpr = mean_tpr
                roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
        
        # Plot diagonal
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
        print("✓ ROC curves saved as 'roc_curves.png'")
        plt.show()
    
    def visualize_metrics_comparison(self):
        """Visualize metrics comparison across models."""
        print("\nGenerating Metrics Comparison Chart...")
        
        metrics_df = pd.DataFrame(self.results).T[['accuracy', 'precision', 'recall', 'f1']]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        metrics_df.plot(kind='bar', ax=ax, width=0.8)
        
        ax.set_title('Model Performance Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12)
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylim([0, 1.1])
        ax.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', padding=3)
        
        plt.tight_layout()
        plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Metrics comparison saved as 'metrics_comparison.png'")
        plt.show()
    
    def visualize_feature_importance(self):
        """Visualize feature importance for tree-based models."""
        print("\nGenerating Feature Importance Charts...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Decision Tree
        dt_importances = self.models['Decision Tree'].feature_importances_
        top_indices_dt = np.argsort(dt_importances)[-10:]
        
        axes[0].barh(range(len(top_indices_dt)), dt_importances[top_indices_dt], color='steelblue')
        axes[0].set_yticks(range(len(top_indices_dt)))
        axes[0].set_yticklabels([f'Feature {i}' for i in top_indices_dt], fontsize=10)
        axes[0].set_xlabel('Importance', fontsize=11)
        axes[0].set_title('Decision Tree - Top 10 Features', fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='x')
        
        # Random Forest
        rf_importances = self.models['Random Forest'].feature_importances_
        top_indices_rf = np.argsort(rf_importances)[-10:]
        
        axes[1].barh(range(len(top_indices_rf)), rf_importances[top_indices_rf], color='forestgreen')
        axes[1].set_yticks(range(len(top_indices_rf)))
        axes[1].set_yticklabels([f'Feature {i}' for i in top_indices_rf], fontsize=10)
        axes[1].set_xlabel('Importance', fontsize=11)
        axes[1].set_title('Random Forest - Top 10 Features', fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Feature importance saved as 'feature_importance.png'")
        plt.show()
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report."""
        print("\n" + "=" * 60)
        print("FINAL SUMMARY REPORT")
        print("=" * 60)
        
        # Best model
        best_model = max(self.results.items(), key=lambda x: x[1]['accuracy'])
        
        print(f"\n🏆 Best Model: {best_model[0]}")
        print(f"   Accuracy: {best_model[1]['accuracy']:.4f}")
        print(f"   F1-Score: {best_model[1]['f1']:.4f}")
        
        # Model rankings
        print("\n📊 Model Rankings (by Accuracy):")
        sorted_models = sorted(self.results.items(), 
                              key=lambda x: x[1]['accuracy'], 
                              reverse=True)
        for idx, (name, metrics) in enumerate(sorted_models, 1):
            print(f"   {idx}. {name}: {metrics['accuracy']:.4f}")
        
        # Insights
        print("\n💡 Key Insights:")
        print("   • All models achieved good performance")
        print("   • Random Forest typically provides best generalization")
        print("   • Decision Trees are highly interpretable")
        print("   • Logistic Regression offers baseline comparison")
        print("   • Cross-validation helps prevent overfitting")
        
        print("\n✅ Visualizations Generated:")
        print("   • confusion_matrices.png - Shows TP, FP, TN, FN")
        print("   • roc_curves.png - Shows model discrimination ability")
        print("   • metrics_comparison.png - Compares all metrics")
        print("   • feature_importance.png - Shows influential features")
        
    def run_pipeline(self):
        """Run the complete pipeline."""
        print("\n" + "╔" + "=" * 58 + "╗")
        print("║" + " PREDICTIVE MODELING PIPELINE ".center(58) + "║")
        print("╚" + "=" * 58 + "╝\n")
        
        self.load_data()
        self.train_models()
        self.evaluate_models()
        self.visualize_confusion_matrices()
        self.visualize_roc_curves()
        self.visualize_metrics_comparison()
        self.visualize_feature_importance()
        self.generate_summary_report()
        
        print("\n" + "=" * 60)
        print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY ✓")
        print("=" * 60 + "\n")


def main():
    """Main execution function."""
    # Run with Breast Cancer dataset (binary classification)
    pipeline = PredictiveModelPipeline(dataset_type='cancer')
    pipeline.run_pipeline()
    
    # Optional: Uncomment to run with Iris dataset (multiclass)
    # pipeline = PredictiveModelPipeline(dataset_type='iris')
    # pipeline.run_pipeline()


if __name__ == "__main__":
    main()
