"""
Entry-point script.  Run:
    python -m src.train

Downloads nothing; expects the raw CSV at data/mental_health_2016.csv.
Prints evaluation metrics for each candidate model and saves the best
Pipeline + feature-column list to model/.
"""

import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import (
    HIGH_CARDINALITY_CATS,
    LOW_CARDINALITY_CATS,
    MODEL_ARTIFACT_PATH,
    FEATURE_COLS_PATH,
    NUMERIC_COLS,
    TARGET_COL,
)
from src.cleaning import clean, split_data
from src.data_loader import load_raw_csv


# ---------------------------------------------------------------------------
# Preprocessing sub-pipelines
# ---------------------------------------------------------------------------
_numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

_low_card_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

_high_card_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Other")),
    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", _numeric_transformer, NUMERIC_COLS),
        ("cat_low", _low_card_transformer, LOW_CARDINALITY_CATS),
        ("cat_high", _high_card_transformer, HIGH_CARDINALITY_CATS),
    ],
    remainder="drop",
)


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------
CANDIDATES = {
    "LogisticRegression": {
        "model": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "use_sample_weight": False,
    },
    "RandomForest": {
        "model": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42
        ),
        "use_sample_weight": False,
    },
    "GradientBoosting": {
        "model": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, random_state=42
        ),
        "use_sample_weight": True,  # GB does not accept class_weight
    },
}


# ---------------------------------------------------------------------------
# Training & evaluation loop
# ---------------------------------------------------------------------------
def _build_pipeline(classifier):
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def _evaluate(y_true, y_pred, name: str) -> dict:
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n{'=' * 50}")
    print(f"  {name}")
    print(f"{'=' * 50}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1 (pos) : {f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=["No treatment", "Treatment"]))
    print("  Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))
    return {"name": name, "f1": f1, "accuracy": acc}


def main():
    # ------------------------------------------------------------------
    # Load + clean
    # ------------------------------------------------------------------
    print("Loading raw data …")
    df = load_raw_csv()
    print(f"  Raw shape: {df.shape}")

    print("Cleaning …")
    df = clean(df)
    # Drop rows where target is NaN (should not happen but safety net)
    df = df.dropna(subset=[TARGET_COL])
    print(f"  Cleaned shape: {df.shape}")
    print(f"  Target distribution:\n{df[TARGET_COL].value_counts()}")

    # ------------------------------------------------------------------
    # Split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(df)
    feature_columns = list(X_train.columns)

    # Target-leakage guard
    assert TARGET_COL not in feature_columns, "TARGET LEAKAGE: treatment in features!"

    print(f"\n  Train: {X_train.shape}  |  Test: {X_test.shape}")

    # ------------------------------------------------------------------
    # Train each candidate, evaluate, track best
    # ------------------------------------------------------------------
    results = []
    trained_pipelines = {}

    for name, cfg in CANDIDATES.items():
        print(f"\nTraining {name} …")
        pipe = _build_pipeline(cfg["model"])

        if cfg["use_sample_weight"]:
            sw = compute_sample_weight("balanced", y_train)
            pipe.fit(X_train, y_train, classifier__sample_weight=sw)
        else:
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        metrics = _evaluate(y_test, y_pred, name)
        results.append(metrics)
        trained_pipelines[name] = pipe

    # ------------------------------------------------------------------
    # Select best by F1
    # ------------------------------------------------------------------
    best = max(results, key=lambda r: r["f1"])
    best_name = best["name"]
    print(f"\n{'*' * 50}")
    print(f"  BEST MODEL: {best_name}  (F1={best['f1']:.4f})")
    print(f"{'*' * 50}")

    # ------------------------------------------------------------------
    # Save artifacts
    # ------------------------------------------------------------------
    MODEL_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_pipelines[best_name], MODEL_ARTIFACT_PATH)
    joblib.dump(feature_columns, FEATURE_COLS_PATH)
    print(f"\n  Saved pipeline  → {MODEL_ARTIFACT_PATH}")
    print(f"  Saved columns   → {FEATURE_COLS_PATH}")


if __name__ == "__main__":
    main()
