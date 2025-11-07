# CTR Prediction for Programmatic Advertising

This project is a **Click-Through Rate (CTR) prediction pipeline** designed to mimic a real-world
RTB (real-time bidding) / Ad Cloud environment like Appier's products.

It includes:

- Synthetic ad log generator (campaigns, devices, geo, bids, clicks)
- Training pipeline (feature engineering + XGBoost model)
- Evaluation script (AUC, LogLoss, calibration overview)
- Simple auto-generated analysis report
- Streamlit dashboard for interactive exploration and prediction

## 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> If `xgboost` fails to install on your machine, you can temporarily replace
> the model in `src/train_model.py` with `sklearn.ensemble.GradientBoostingClassifier`.

## 2. Generate Synthetic CTR Dataset

```bash
python src/generate_synthetic_ctr.py --out data/ctr_logs.csv --rows 50000
```

This will create `data/ctr_logs.csv` with features such as device type, OS, country,
hour of day, bid price, etc., and a binary `clicked` label.

## 3. Train the CTR Model

```bash
python src/train_model.py   --data data/ctr_logs.csv   --model_path models/ctr_model.pkl   --metrics_path outputs/metrics.json
```

This will:

- Split data into train/validation set
- Fit preprocessing + XGBoost pipeline
- Save the model to `models/ctr_model.pkl`
- Save metrics to `outputs/metrics.json`

## 4. Generate a Simple Markdown Report

```bash
python src/generate_report.py   --metrics_path outputs/metrics.json   --out reports/ctr_report.md
```

You can open `reports/ctr_report.md` and use it as a template for interview
presentations or portfolio documentation.

## 5. Run the Streamlit Dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard shows:

- Summary of model performance
- Distribution of predicted click probabilities
- Interactive form to simulate a user impression and get CTR prediction

## 6. Project Structure

```text
ctr_prediction_appier/
├── app/
│   └── dashboard.py
├── data/
│   └── (generated) ctr_logs.csv
├── models/
│   └── ctr_model.pkl
├── outputs/
│   └── metrics.json
├── reports/
│   └── ctr_report.md
├── src/
│   ├── generate_synthetic_ctr.py
│   ├── train_model.py
│   ├── generate_report.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## 7. How This Relates to Appier

- Shows **Python + Pandas + (optionally) PySpark-like thinking** via data prep.
- Uses **SQL-like aggregations** (you can easily port logic to SQL).
- Demonstrates **ML for CTR prediction**, relevant to RTB and Ad Cloud optimization.
- Provides a **dashboard and report**, showing that you can communicate insights
  to different stakeholders (product, sales, customers).


## 8. PySpark Aggregation Demo

To showcase **PySpark** skills, the project includes a small ETL-style job that
reads the CTR logs with Spark and computes aggregated CTR metrics by campaign,
country, device, and slot.

### Run PySpark aggregation

```bash
spark-submit src/pyspark_ctr_agg.py \
  --input data/ctr_logs.csv \
  --output_parquet data/ctr_agg_campaign.parquet \
  --output_csv data/ctr_agg_campaign.csv
```

This will produce:

- `data/ctr_agg_campaign.parquet`: aggregated table for big-data style queries
- `data/ctr_agg_campaign.csv`: a small CSV that can be inspected or even reused
  as a feature table for further modeling.
