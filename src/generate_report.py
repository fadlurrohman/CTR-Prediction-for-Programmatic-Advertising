import argparse
from pathlib import Path
from utils import load_json


TEMPLATE = """
# CTR Prediction Model Report

This document summarizes the performance of a **click-through rate (CTR) prediction model**
trained on synthetic programmatic advertising logs.

## 1. Problem Overview

The goal is to estimate the probability that a user will click an impression shown
in a real-time bidding (RTB) environment. Each record represents an ad impression
with campaign, device, geo, and pricing information.

Business applications:

- Bid optimization in an Ad Cloud / DSP
- Audience targeting and budget allocation
- Campaign performance forecasting

## 2. Data & Features

Synthetic data was generated with the following feature groups:

- **Identity features**: `ad_id`, `campaign_id`, `user_id`
- **Context / user features**: `device`, `os`, `country`, `hour`
- **Inventory & price features**: `slot`, `position`, `bid_price`, `floor_price`
- **Target**: `clicked` (1 if clicked, 0 otherwise)

## 3. Model

We use a pipeline with:

- `OneHotEncoder` for categorical features
- `StandardScaler` for numeric features
- `XGBClassifier` as the main model

The model is evaluated on a held-out validation set.

## 4. Key Metrics (Validation Set)

- LogLoss: {logloss:.4f}
- ROC AUC: {roc_auc:.4f}
- Brier Score: {brier:.4f}
- Accuracy: {accuracy:.4f}

## 5. Interpretation & Next Steps

- **LogLoss** and **Brier Score** indicate how well-calibrated the probability
  outputs are. Lower is better.
- **ROC AUC** measures how well the model ranks clicked vs. non-clicked
  impressions independent of a threshold.

Potential improvements for production use:

1. Add time-series features (user frequency, recency, etc.).
2. Incorporate more detailed creative & context signals (page category, app id).
3. Use calibration (Platt scaling / isotonic regression).
4. Hyperparameter tuning (Optuna / Bayesian search).
5. Deploy the model as an online service and monitor real-time metrics.

This project can be used in interviews and portfolio presentations to demonstrate:

- Practical **Python & Pandas** skills
- Understanding of **ad tech / CTR prediction**
- Ability to produce **clean code, metrics and documentation**
- Capability to communicate insights to both technical and non-technical audiences
"""


def main():
    parser = argparse.ArgumentParser(description="Generate CTR report from metrics")
    parser.add_argument("--metrics_path", type=str, default="outputs/metrics.json")
    parser.add_argument("--out", type=str, default="reports/ctr_report.md")
    args = parser.parse_args()

    metrics = load_json(args.metrics_path)
    logloss = metrics.get("logloss", 0.0)
    roc_auc = metrics.get("roc_auc", 0.0)
    brier = metrics.get("brier", 0.0)
    accuracy = metrics.get("accuracy", 0.0)

    report = TEMPLATE.format(
        logloss=logloss, roc_auc=roc_auc, brier=brier, accuracy=accuracy
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")

    print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()
