# Quick Reference Guide

## Algorithm Comparison Matrix

### Logistic Regression
```
Training Speed:     ⚡⚡⚡⚡⚡ (Very Fast)
Accuracy:           ⭐⭐⭐⭐ (Good)
Interpretability:   ⭐⭐⭐⭐⭐ (Excellent)
Complexity:         ⭐ (Simple)
Best For:           Baseline, Linear relationships
Worst For:          Non-linear boundaries
```

### Decision Tree
```
Training Speed:     ⚡⚡⚡⚡ (Fast)
Accuracy:           ⭐⭐⭐⭐ (Good)
Interpretability:   ⭐⭐⭐⭐⭐ (Excellent)
Complexity:         ⭐⭐ (Medium)
Best For:           Interpretability, Non-linear patterns
Worst For:          Overfitting, Stability
```

### Random Forest
```
Training Speed:     ⚡⚡⚡ (Medium)
Accuracy:           ⭐⭐⭐⭐⭐ (Excellent)
Interpretability:   ⭐⭐ (Fair)
Complexity:         ⭐⭐⭐ (Complex)
Best For:           Robustness, Accuracy
Worst For:          Interpretability, Small datasets
```

---

## Metric Interpretation Guide

### Accuracy
```
Formula:  (TP + TN) / (TP + TN + FP + FN)
Range:    0 to 1 (0% to 100%)
Good:     > 0.80
Meaning:  "How often is the model correct overall?"
When Use: Balanced datasets, general performance
```

### Precision
```
Formula:  TP / (TP + FP)
Range:    0 to 1
Good:     > 0.80
Meaning:  "When model predicts positive, how often is it right?"
When Use: False positives are costly (e.g., spam detection)
```

### Recall (Sensitivity)
```
Formula:  TP / (TP + FN)
Range:    0 to 1
Good:     > 0.80
Meaning:  "How often does model catch actual positives?"
When Use: False negatives are costly (e.g., disease detection)
```

### F1-Score
```
Formula:  2 * (Precision * Recall) / (Precision + Recall)
Range:    0 to 1
Good:     > 0.80
Meaning:  "Balance between precision and recall"
When Use: Need to balance both metrics
```

### AUC-ROC
```
Formula:  Area under ROC curve
Range:    0.5 to 1.0
Good:     > 0.80
Meaning:  "Model's ability to discriminate between classes"
When Use: Threshold-independent evaluation, imbalanced data
```

---

## Confusion Matrix Elements

```
                     PREDICTED
                 Negative    Positive
ACTUAL
Negative           TN          FP
Positive           FN          TP

TN (True Negative)   = Correct negative prediction
FP (False Positive)  = Wrong positive prediction (Type I Error)
FN (False Negative)  = Wrong negative prediction (Type II Error)
TP (True Positive)   = Correct positive prediction
```

### Error Analysis
- **Type I Error (FP):** Wrongly predicting positive
- **Type II Error (FN):** Wrongly predicting negative

---

## When to Use Each Model

### Logistic Regression
✅ DO USE when:
- Need fast training
- Interpretability is important
- Linear relationship suspected
- Low computational resources
- Baseline comparison needed

❌ DON'T USE when:
- Complex non-linear patterns
- High accuracy is critical
- Black-box acceptable

### Decision Tree
✅ DO USE when:
- Interpretability crucial
- Need to understand decision rules
- Handling categorical data
- Feature interactions important
- Small datasets

❌ DON'T USE when:
- Need high generalization
- Stability is important
- Working with high-dimensional data

### Random Forest
✅ DO USE when:
- Maximum accuracy needed
- Robustness important
- Large datasets available
- Computational resources available
- Can accept black-box model

❌ DON'T USE when:
- Interpretability critical
- Memory constraints
- Real-time predictions needed
- Very small datasets

---

## Decision Flowchart

```
START
  ↓
Is interpretability critical?
  ├─ YES → Use Logistic Regression or Decision Tree
  │         (Decision Tree if non-linear)
  └─ NO  → Continue
           ↓
Is accuracy most important?
  ├─ YES → Use Random Forest
  │         (or other ensemble methods)
  └─ NO  → Continue
           ↓
Is dataset small (<1000 samples)?
  ├─ YES → Use Logistic Regression
  │         (or Decision Tree)
  └─ NO  → Use Random Forest
           ↓
END - Make choice!
```

---

## Performance Benchmarks

### Expected Results (Breast Cancer Dataset)

| Metric | Logistic Reg | Decision Tree | Random Forest |
|--------|-------------|---------------|---------------|
| Accuracy | ~0.974 | ~0.939 | ~0.991 |
| Precision | ~0.973 | ~0.938 | ~0.990 |
| Recall | ~0.975 | ~0.938 | ~0.991 |
| F1-Score | ~0.974 | ~0.938 | ~0.991 |
| AUC-ROC | ~0.996 | ~0.965 | ~0.999 |

*Note: Exact values vary due to random initialization*

---

## Tuning Parameters

### Logistic Regression
```python
max_iter=1000          # Increase for convergence issues
C=1.0                  # Inverse regularization strength
                       # Lower = stronger regularization
penalty='l2'           # 'l1' or 'l2' regularization
```

### Decision Tree
```python
max_depth=10           # Reduce to prevent overfitting
min_samples_split=5    # Increase to prevent overfitting
min_samples_leaf=2     # Increase for smoother tree
criterion='gini'       # 'gini' or 'entropy'
```

### Random Forest
```python
n_estimators=100       # More trees = better (usually)
max_depth=15           # Reduce to prevent overfitting
min_samples_split=5    # Increase to prevent overfitting
max_features='sqrt'    # Features at each split
                       # 'sqrt' or 'log2'
```

---

## Data Preprocessing Checklist

- [ ] Remove or handle missing values
- [ ] Encode categorical variables
- [ ] Scale/normalize numerical features
- [ ] Handle outliers if needed
- [ ] Check class imbalance
- [ ] Split into train/test (80/20)
- [ ] Apply same transformations to test set
- [ ] Check for data leakage

---

## Evaluation Checklist

- [ ] Test on hold-out test set (never seen during training)
- [ ] Use multiple metrics (not just accuracy)
- [ ] Generate confusion matrix
- [ ] Check ROC-AUC score
- [ ] Perform cross-validation
- [ ] Compare multiple models
- [ ] Check feature importance
- [ ] Look for overfitting (train vs test performance)

---

## Common Pitfalls to Avoid

❌ **Using accuracy on imbalanced data**
→ Use precision, recall, or F1-score instead

❌ **Not splitting data properly**
→ Always use separate test set (never train on it)

❌ **Ignoring class imbalance**
→ Use stratified split and weighted metrics

❌ **Over-tuning on test set**
→ Use validation set for tuning, test set only for final evaluation

❌ **Not scaling features**
→ Always standardize before algorithms like Logistic Regression

❌ **Choosing best model based on single metric**
→ Compare multiple metrics and use cross-validation

❌ **Not visualizing results**
→ Always plot confusion matrices and ROC curves

❌ **Training on entire dataset**
→ Always hold out test set beforehand

---

## ROC Curve Reading Guide

```
             TPR (True Positive Rate)
              ↑
            1 |     ╭─────────────  Perfect (AUC = 1.0)
              |    ╱
              |   ╱  ↙ Good Model
              |  ╱  ╱
              | ╱ ╱   ↙ Random (AUC = 0.5)
            0 |╱───────────────────→ FPR (False Positive Rate)
              0       1

Model Quality:
- AUC 0.9-1.0   ⭐⭐⭐⭐⭐ Outstanding
- AUC 0.8-0.9   ⭐⭐⭐⭐ Excellent  
- AUC 0.7-0.8   ⭐⭐⭐ Good
- AUC 0.6-0.7   ⭐⭐ Fair
- AUC 0.5-0.6   ⭐ Poor (barely better than random)
```

---

## Quick Commands

### Installation
```bash
pip install -r requirements.txt
```

### Run Pipeline
```bash
python main.py
```

### Run Jupyter
```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

### Check Dependencies
```bash
pip list
```

### Update Packages
```bash
pip install --upgrade scikit-learn
```

---

## Useful Scikit-learn Imports

```python
# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Evaluation
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

# Cross-validation
from sklearn.model_selection import cross_val_score
```

---

## Performance Tips

1. **Faster Training:** Reduce max_depth or n_estimators
2. **Better Accuracy:** Increase max_depth or n_estimators
3. **Less Overfitting:** Increase min_samples_split
4. **Better Generalization:** Use larger test set or cross-validation
5. **Parallel Training:** Set n_jobs=-1 in Random Forest

---

## Key Takeaways

✅ Always split data into train/test
✅ Use multiple evaluation metrics
✅ Visualize results (confusion matrix, ROC)
✅ Compare multiple algorithms
✅ Use cross-validation for robustness
✅ Standardize features before training
✅ Check for overfitting
✅ Consider computational resources
✅ Focus on interpretability when needed
✅ Never evaluate on training data

---

**Print this page for quick reference while developing! 📋**
