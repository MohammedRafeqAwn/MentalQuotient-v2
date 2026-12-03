# MentalQuotient v2 — AI Teen Depression Screening & Decision Support System

**MentalQuotient v2** is an end-to-end Machine Learning and Clinical Decision Support platform designed to evaluate teen depression risk (`13–19` years) across **12 behavioral, academic, digital, and psychological indicators**. It combines a tuned **Entropy Decision Tree** classifier (`97.29%` test accuracy) with a **FastAPI** REST backend and a bilingual (**EN / AR**) clinical web interface.

---

## Key Highlights & Model Performance

Trained and evaluated on a balanced dataset of **2,400 adolescent records** (`1,200` Safe / `1,200` Depressed) using stratified train-test splitting and hyperparameter tuning (`GridSearchCV`):

| Model | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Decision Tree (Entropy, Max Depth 6)** | **97.29%** | **96.32%** | **98.33%** | **97.31%** | **0.9766** | **Deployed (`best_model.joblib`)** |
| Logistic Regression (Baseline) | 93.33% | 93.70% | 92.92% | 93.31% | 0.9830 | Benchmark Comparison |

---

## System Architecture

The project follows a decoupled **3-Tier Architecture** built with Clean Code and Security-by-Design principles:

1. **Machine Learning & Analytics Layer (`src/`):**
   * `eda.py`: Exploratory Data Analysis generating class distribution, feature boxplots, and Pearson correlation heatmaps.
   * `train.py`: Scikit-learn preprocessing pipeline (`StandardScaler` + `OneHotEncoder`), model benchmarking, hyperparameter tuning, and artifact serialization.
   * `predictor.py`: Inference engine synthesizing compound behavioral patterns (circadian rhythm disruption, digital dopamine overload, psychosocial isolation) into conversational clinical feedback.
2. **REST API Layer (`api/main.py`):**
   * Built with **FastAPI** and **Pydantic v2** strict input validation (enforcing domain boundaries such as age `13–19`, GPA `2.0–4.0`, and psychological scales `1–10`).
   * Exposes `/health` and `/predict` endpoints with interactive Swagger documentation at `/docs`.
3. **Frontend Clinical Interface (`frontend/`):**
   * Lightweight, dependency-free **HTML5 / CSS3 / Vanilla JavaScript** single-page interface with instant **English (LTR) / Arabic (RTL)** switching, integrated model evaluation charts (`artifacts/`), printable diagnostic reports, and ephemeral session history.

---

## Project Structure

```text
MentalQuotient-v2/
├── api/
│   └── main.py                 # FastAPI server & Pydantic input/output schemas
├── artifacts/
│   ├── best_model.joblib       # Serialized winning Decision Tree pipeline
│   ├── 1_class_distribution.png
│   ├── 2_key_features_boxplot.png
│   ├── 3_correlation_heatmap.png
│   ├── 4_confusion_matrices.png
│   └── 5_roc_curves.png
├── data/
│   └── teen_mental_health.csv  # Balanced 2,400-record dataset
├── frontend/
│   ├── index.html              # Semantic UI structure (Screening + Model Analytics)
│   ├── style.css               # Responsive dark/light clinical theme & print rules
│   └── app.js                  # API client, bilingual i18n dictionary, XSS-safe DOM rendering
├── src/
│   ├── eda.py                  # Exploratory data analysis & visualization generator
│   ├── train.py                # Model training, tuning & evaluation script
│   └── predictor.py            # Inference & behavioral pattern synthesis engine
├── requirements.txt            # Pinned Python dependencies
└── README.md                   # Project documentation