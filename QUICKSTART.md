# Quick Start Guide

## Installation (First Time Only)

### 1. Create Python Virtual Environment
```bash
cd predictive_modeling
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

## Running the Project

### Option 1: Run Main Script (Fastest)
```bash
python main.py
```

**This will:**
- Load the breast cancer dataset
- Train 3 models (Logistic Regression, Decision Tree, Random Forest)
- Evaluate models with multiple metrics
- Display results in console
- Generate 4 visualization PNG files

**Expected runtime:** 30-60 seconds

### Option 2: Interactive Jupyter Notebook
```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

**This allows:**
- Step-by-step execution
- Interactive exploration
- Code modification and experimentation
- Immediate visualization feedback

## Expected Output Files

After running `main.py`, you'll get:

1. **confusion_matrices.png** - Visual comparison of prediction errors
2. **roc_curves.png** - Model discrimination ability comparison
3. **metrics_comparison.png** - Performance metrics bar chart
4. **feature_importance.png** - Most influential features

## Key Files Explained

| File | Purpose |
|------|---------|
| `main.py` | Complete pipeline - run this first! |
| `requirements.txt` | All Python dependencies |
| `notebooks/exploratory_analysis.ipynb` | Interactive learning notebook |
| `README.md` | Comprehensive documentation |

## Quick Concepts

### Algorithms Used
- **Logistic Regression**: Linear classification, fast, interpretable
- **Decision Tree**: Splits data hierarchically, easy to understand
- **Random Forest**: Multiple decision trees, very robust

### Evaluation Metrics
- **Accuracy**: % of correct predictions
- **Precision**: % of positive predictions that are correct
- **Recall**: % of actual positives that are detected
- **F1-Score**: Balance between precision and recall
- **AUC-ROC**: Overall discrimination ability (0.5 to 1.0)

### Data Split
- **80% Training**: Used to teach the model
- **20% Testing**: Used to evaluate the model (never seen before)

## Troubleshooting

**Problem:** `ModuleNotFoundError: No module named 'sklearn'`
**Solution:** Run `pip install -r requirements.txt` again

**Problem:** Virtual environment not activating
**Solution:** Make sure you're in the `predictive_modeling` directory

**Problem:** Plots not displaying
**Solution:** On some systems, matplotlib shows them automatically. Try saving PNGs instead.

## Next Steps to Explore

1. **Change the dataset** - Try Iris instead of breast cancer
2. **Adjust hyperparameters** - Modify tree depth, forest size
3. **Use your own data** - Load CSV files instead
4. **Add more algorithms** - SVM, Gradient Boosting
5. **Handle imbalanced data** - Use class weights or SMOTE

## Learning Resources

- Scikit-learn docs: https://scikit-learn.org/
- Confused about ROC curves? https://en.wikipedia.org/wiki/Receiver_operating_characteristic
- Understanding confusion matrix: https://en.wikipedia.org/wiki/Confusion_matrix

---

**Happy Learning! 🚀**

Run `python main.py` now to get started!
