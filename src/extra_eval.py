import json
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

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


def main() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    X = df.drop("depression_label", axis=1)
    y = df["depression_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Load saved Decision Tree model without modifying it
    dt_tuned: Pipeline = joblib.load(MODEL_PATH)
    dt_clf = dt_tuned.named_steps["clf"]
    dt_params_all = dt_clf.get_params()
    dt_selected_params = {
        "criterion": dt_params_all["criterion"],
        "max_depth": dt_params_all["max_depth"],
        "min_samples_split": dt_params_all["min_samples_split"],
        "random_state": dt_params_all["random_state"],
    }

    # 2. Fit Tuned Logistic Regression using identical GridSearchCV on X_train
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
    lr_tuned: Pipeline = lr_grid.best_estimator_
    lr_selected_params = {
        "C": lr_grid.best_params_["clf__C"],
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
    }

    # Save best_params.json
    best_params_payload = {
        "Decision Tree (Tuned)": dt_selected_params,
        "Logistic Regression (Tuned)": lr_selected_params,
    }
    with open(
        os.path.join(ARTIFACTS_DIR, "best_params.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(best_params_payload, f, indent=2)

    # 3. 5-Fold Cross-Validation strictly on training set (X_train, y_train)
    dt_cv_scores = cross_val_score(
        clone(dt_tuned), X_train, y_train, cv=cv, scoring="accuracy"
    )
    lr_cv_scores = cross_val_score(
        clone(lr_tuned), X_train, y_train, cv=cv, scoring="accuracy"
    )

    cv_df = pd.DataFrame(
        [
            {
                "Model": "Decision Tree (Tuned)",
                "CV_Mean_Accuracy": round(float(dt_cv_scores.mean()), 4),
                "CV_Std": round(float(dt_cv_scores.std()), 4),
            },
            {
                "Model": "Logistic Regression (Tuned)",
                "CV_Mean_Accuracy": round(float(lr_cv_scores.mean()), 4),
                "CV_Std": round(float(lr_cv_scores.std()), 4),
            },
        ]
    )
    cv_df.to_csv(os.path.join(ARTIFACTS_DIR, "cv_scores.csv"), index=False)

    # 4. Train vs Test Accuracy
    train_test_rows = []
    for model_name, model in [
        ("Decision Tree (Tuned)", dt_tuned),
        ("Logistic Regression (Tuned)", lr_tuned),
    ]:
        train_acc = round(float(accuracy_score(y_train, model.predict(X_train))), 4)
        test_acc = round(float(accuracy_score(y_test, model.predict(X_test))), 4)
        train_test_rows.append(
            {
                "Model": model_name,
                "Train_Accuracy": train_acc,
                "Test_Accuracy": test_acc,
                "Gap": round(train_acc - test_acc, 4),
            }
        )
    train_test_df = pd.DataFrame(train_test_rows)
    train_test_df.to_csv(os.path.join(ARTIFACTS_DIR, "train_vs_test.csv"), index=False)

    # 5. Decision Tree Feature Importance Plot
    preprocessor = dt_tuned.named_steps["prep"]
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("nom__", "").replace("ord__", "")
        for name in raw_names
    ]
    fi_df = (
        pd.DataFrame(
            {"Feature": clean_names, "Importance": dt_clf.feature_importances_}
        )
        .sort_values("Importance", ascending=True)
        .reset_index(drop=True)
    )

    plt.figure(figsize=(8, 5))
    plt.barh(fi_df["Feature"], fi_df["Importance"], color="#2563eb")
    plt.title("Decision Tree Feature Importances", fontsize=12, fontweight="bold")
    plt.xlabel("Importance Score (Entropy Reduction)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, "6_feature_importance.png"), dpi=300)
    plt.close()

    print("\n=== Best Hyperparameters ===")
    print(json.dumps(best_params_payload, indent=2))
    print("\n=== 5-Fold Cross-Validation (Training Set Only) ===")
    print(cv_df.to_string(index=False))
    print("\n=== Train vs Test Accuracy ===")
    print(train_test_df.to_string(index=False))
    print("\n=== Feature Importances (Descending) ===")
    print(fi_df.sort_values("Importance", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
