import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = "data/teen_mental_health.csv"
ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.joblib")
RANDOM_STATE = 42

NUM_COLS = [
    "age",
    "daily_social_media_hours",
    "sleep_hours",
    "screen_time_before_sleep",
    "academic_performance",
    "physical_activity",
    "stress_level",
    "anxiety_level",
    "addiction_level",
]
NOMINAL_COLS = ["gender", "platform_usage"]
ORDINAL_COLS = ["social_interaction_level"]
TOP_FOUR_COLS = [
    "sleep_hours",
    "anxiety_level",
    "stress_level",
    "daily_social_media_hours",
]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("nom", OneHotEncoder(drop="first", handle_unknown="ignore"), NOMINAL_COLS),
            (
                "ord",
                OrdinalEncoder(categories=[["low", "medium", "high"]]),
                ORDINAL_COLS,
            ),
        ]
    )


def evaluate_model(
    name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1_Score": round(f1_score(y_test, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
    }


def save_confusion_matrices(
    models: dict, X_test: pd.DataFrame, y_test: pd.Series
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, (title, model) in zip(axes, models.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=["Safe (0)", "Depressed (1)"]
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(title, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "4_confusion_matrices.png"), dpi=300)
    plt.close()


def save_roc_curves(models: dict, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    plt.figure(figsize=(7, 5.5))

    for title, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, linewidth=2, label=f"{title} (AUC = {auc_val:.4f})")

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Chance (AUC = 0.5000)",
    )
    plt.title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "5_roc_curves.png"), dpi=300)
    plt.close()


def main() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    X = df.drop("depression_label", axis=1)
    y = df["depression_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    lr_base = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )
    lr_base.fit(X_train, y_train)

    lr_grid = GridSearchCV(
        Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
            ]
        ),
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)

    dt_base = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]
    )
    dt_base.fit(X_train, y_train)

    dt_grid = GridSearchCV(
        Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        param_grid={
            "clf__criterion": ["gini", "entropy"],
            "clf__max_depth": [3, 4, 5, 6, None],
            "clf__min_samples_split": [2, 5, 10],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    dt_grid.fit(X_train, y_train)

    best_dt_params = {
        k.replace("clf__", ""): v for k, v in dt_grid.best_params_.items()
    }
    top4_model = Pipeline(
        [
            ("prep", StandardScaler()),
            (
                "clf",
                DecisionTreeClassifier(**best_dt_params, random_state=RANDOM_STATE),
            ),
        ]
    )
    top4_model.fit(X_train[TOP_FOUR_COLS], y_train)

    results = [
        evaluate_model("Logistic Regression (Baseline)", lr_base, X_test, y_test),
        evaluate_model(
            "Logistic Regression (Tuned)", lr_grid.best_estimator_, X_test, y_test
        ),
        evaluate_model("Decision Tree (Baseline)", dt_base, X_test, y_test),
        evaluate_model(
            "Decision Tree (Tuned)", dt_grid.best_estimator_, X_test, y_test
        ),
        evaluate_model(
            "Decision Tree (Top 4 Features)", top4_model, X_test[TOP_FOUR_COLS], y_test
        ),
    ]

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(ARTIFACTS_DIR, "model_comparison.csv"), index=False)
    print("\n=== Model Comparison Results ===")
    print(results_df.to_string(index=False))
    print("\nBest LR Params:", lr_grid.best_params_)
    print("Best DT Params:", dt_grid.best_params_)

    tuned_models = {
        "Logistic Regression (Tuned)": lr_grid.best_estimator_,
        "Decision Tree (Tuned)": dt_grid.best_estimator_,
    }
    save_confusion_matrices(tuned_models, X_test, y_test)
    save_roc_curves(tuned_models, X_test, y_test)

    joblib.dump(dt_grid.best_estimator_, MODEL_PATH)
    print(f"\nSaved best model pipeline to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
