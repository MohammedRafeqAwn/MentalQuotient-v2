# MentalQuotient v2

This is a machine learning web application that estimates teen depression risk (ages 13 to 19) using 12 behavioral, sleep, and psychological features, and displays simple rule-based feedback.

Note: This is an educational university project, not a medical or clinical diagnostic tool, and it should not replace professional psychological help.

## Dataset

- Source file: `data/teen_mental_health.csv`, downloaded from Kaggle (the original data collection method is not documented by the publisher).
- Total records: 2,400 balanced rows (1,200 Safe / class 0, and 1,200 Depressed / class 1).
- Input features (12 total):
  - 9 numerical features: `age`, `daily_social_media_hours`, `sleep_hours`, `screen_time_before_sleep`, `academic_performance`, `physical_activity`, `stress_level`, `anxiety_level`, `addiction_level`.
  - 3 categorical features: `gender`, `platform_usage`, `social_interaction_level` (`low`, `medium`, `high`).
- Data split: 80% training (1,920 rows) and 20% testing (480 rows) using stratified sampling with `random_state=42`.

## Model Results

### Test Set Results (480 Samples)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 94.37% | 93.47% | 95.42% | 94.43% | 0.9823 |
| Logistic Regression (Tuned, C=0.1) | 94.17% | 92.06% | 96.67% | 94.31% | 0.9830 |
| Decision Tree (Baseline) | 97.08% | 96.69% | 97.50% | 97.10% | 0.9708 |
| Decision Tree (Tuned - Deployed) | 97.29% | 96.33% | 98.33% | 97.32% | 0.9766 |
| Decision Tree (Top 4 Features) | 97.29% | 96.71% | 97.92% | 97.31% | 0.9789 |

The saved model in `artifacts/best_model.joblib` uses `DecisionTreeClassifier(criterion="entropy", max_depth=6, min_samples_split=10, random_state=42)`.

### Cross-Validation and Train vs Test Accuracy

| Model | 5-Fold CV Accuracy (Train Set) | Train Accuracy | Test Accuracy | Gap |
| :--- | :---: | :---: | :---: | :---: |
| Decision Tree (Tuned) | 98.18% ± 1.19% | 98.80% | 97.29% | 1.51% |
| Logistic Regression (Tuned) | 94.48% ± 1.01% | 95.00% | 94.17% | 0.83% |

### Decision Tree Feature Importances

| Feature | Importance |
| :--- | :---: |
| `sleep_hours` | 0.3827 |
| `stress_level` | 0.2804 |
| `anxiety_level` | 0.2021 |
| `daily_social_media_hours` | 0.1235 |
| `academic_performance` | 0.0072 |
| `physical_activity` | 0.0041 |
| Remaining 6 features | 0.0000 |

## Project Structure

```text
MentalQuotient-v2/
├── api/
│   └── main.py                     # FastAPI endpoints (/, /health, /predict) and CORS settings
├── artifacts/
│   ├── 1_class_distribution.png
│   ├── 2_key_features_boxplot.png
│   ├── 3_correlation_heatmap.png
│   ├── 4_confusion_matrices.png
│   ├── 5_roc_curves.png
│   ├── 6_feature_importance.png
│   ├── best_model.joblib           # Saved preprocessing + Decision Tree pipeline
│   ├── best_params.json
│   ├── cv_scores.csv
│   ├── descriptive_stats.csv
│   ├── model_comparison.csv
│   └── train_vs_test.csv
├── data/
│   └── teen_mental_health.csv
├── frontend/
│   ├── index.html                  # Screening form and evaluation charts page
│   ├── style.css
│   └── app.js                      # API requests and safe textContent rendering
├── src/
│   ├── eda.py                      # Exploratory data analysis and charts
│   ├── train.py                    # Model training, GridSearchCV tuning, and evaluation
│   ├── extra_eval.py               # 5-fold CV, train/test gap, and feature importance
│   └── predictor.py                # Prediction wrapper and behavioral feedback rules
├── .gitignore
├── README.md
└── requirements.txt