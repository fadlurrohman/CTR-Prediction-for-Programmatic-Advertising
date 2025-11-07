import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from utils import save_json


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def build_pipeline(categorical_features, numeric_features):
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, categorical_features),
            ("num", numeric_transformer, numeric_features),
        ]
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    return clf


def evaluate(y_true, y_proba):
    y_pred = (y_proba >= 0.5).astype(int)
    metrics = {}

    metrics["logloss"] = float(log_loss(y_true, y_proba))
    metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    metrics["brier"] = float(brier_score_loss(y_true, y_proba))
    metrics["accuracy"] = float((y_pred == y_true).mean())

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train CTR prediction model")
    parser.add_argument("--data", type=str, required=True, help="Path to CTR CSV data")
    parser.add_argument("--model_path", type=str, default="models/ctr_model.pkl")
    parser.add_argument("--metrics_path", type=str, default="outputs/metrics.json")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    df = load_data(args.data)

    target_col = "clicked"
    feature_cols = [c for c in df.columns if c not in [target_col, "click_proba_latent"]]

    X = df[feature_cols]
    y = df[target_col].values

    cat_features = ["device", "os", "country", "slot"]
    num_features = [c for c in feature_cols if c not in cat_features]

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    clf = build_pipeline(cat_features, num_features)
    clf.fit(X_train, y_train)

    y_valid_proba = clf.predict_proba(X_valid)[:, 1]
    metrics = evaluate(y_valid, y_valid_proba)

    print("Validation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    import joblib

    joblib.dump(clf, model_path)
    print(f"Saved model to {model_path}")

    save_json(metrics, args.metrics_path)
    print(f"Saved metrics to {args.metrics_path}")


if __name__ == "__main__":
    main()
