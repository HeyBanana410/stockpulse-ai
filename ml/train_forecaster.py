"""Train daily demand forecasts using past-only demand features."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = ["Product ID", "Category", "Weather Condition", "Seasonality"]
NUMERIC = ["Lag_1", "Lag_7", "rolling_mean_7", "rolling_std_7", "rolling_mean_14",
           "DayOfWeek", "Month", "Price", "Discount", "Holiday/Promotion"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Units Sold"


def engineer_features(data):
    data = data.sort_values(["Product ID", "Date"]).copy()
    demand = data.groupby("Product ID")[TARGET]
    data["Lag_1"] = demand.shift(1)
    data["Lag_7"] = demand.shift(7)
    for window in [7, 14]:
        data[f"rolling_mean_{window}"] = demand.transform(
            lambda s: s.shift(1).rolling(window).mean())
    data["rolling_std_7"] = demand.transform(lambda s: s.shift(1).rolling(7).std())
    data["DayOfWeek"] = data["Date"].dt.day_of_week
    data["Month"] = data["Date"].dt.month
    return data


def load_split():
    data = pd.read_csv(ROOT / "data/kaggle_store_s001.csv", parse_dates=["Date"])
    data["Demand Forecast"] = data["Demand Forecast"].clip(lower=0)
    data = engineer_features(data)
    test_mask = data.groupby("Product ID")["Date"].rank(method="first", ascending=False).le(90)
    return data.loc[~test_mask].dropna(subset=FEATURES).copy(), data.loc[test_mask].copy()


def encode(frame, encoder):
    result = frame[FEATURES].copy()
    result[CATEGORICAL] = encoder.transform(result[CATEGORICAL].astype(str))
    return result


def main():
    train, test = load_split()
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder.fit(train[CATEGORICAL].astype(str))
    x_train, x_test = encode(train, encoder), encode(test, encoder)
    models = {
        "LightGBM": LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=15,
                                  random_state=42, n_jobs=2, verbosity=-1),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                             random_state=42, n_jobs=2),
    }
    train_by_sku = train.groupby("Product ID")[TARGET]
    naive_scale = float(np.mean([
        np.abs(group.diff().dropna()).mean() for _, group in train_by_sku
        if len(group) > 1
    ]))
    report = {
        "target": TARGET, "train_rows": len(train), "test_rows": len(test),
        "holdout_days_per_sku": 90, "train_end": str(train["Date"].max().date()),
        "test_start": str(test["Date"].min().date()), "test_end": str(test["Date"].max().date()),
        "evaluation": "Rolling one-day-ahead; observed prior test days update lag features; no fitting on test rows. Calendar, price, promotion, weather and seasonality assumed available at prediction time.",
        "metric_definitions": {
            "WAPE_percent": "sum(abs(actual - prediction)) / sum(abs(actual)) * 100",
            "MASE": "MAE / mean per-SKU training 1-day lag MAE; lower is better and <1 beats this naive scale",
        },
        "mase_training_1_day_lag_mae": naive_scale,
        "zero_demand_test_rows": int(test[TARGET].eq(0).sum()), "models": {},
    }
    actual = test[TARGET].to_numpy(dtype=float)
    baseline_predictions = {
        "Naive Last-Day (Lag-1)": test["Lag_1"].to_numpy(dtype=float),
        "7-Day Rolling Average (MA-7)": test["rolling_mean_7"].to_numpy(dtype=float),
    }
    predictions = {}
    for name, model in models.items():
        model.fit(x_train, train[TARGET])
        predictions[name] = np.maximum(model.predict(x_test), 0)
    predictions.update({k: np.maximum(v, 0) for k, v in baseline_predictions.items()})
    denominator = float(np.abs(actual).sum())
    for name, prediction in predictions.items():
        mae = float(mean_absolute_error(actual, prediction))
        report["models"][name] = {
            "RMSE": float(np.sqrt(mean_squared_error(actual, prediction))),
            "MAE": mae,
            "WAPE_percent": float(np.abs(actual - prediction).sum() / denominator * 100) if denominator else None,
            "MASE": mae / naive_scale if naive_scale else None,
        }
    lightgbm_metrics = report["models"]["LightGBM"]
    report["baseline_comparison"] = {}
    for name in ("Naive Last-Day (Lag-1)", "7-Day Rolling Average (MA-7)"):
        baseline_metrics = report["models"][name]
        report["baseline_comparison"][name] = {
            "LightGBM_MAE_reduction_percent": (baseline_metrics["MAE"] - lightgbm_metrics["MAE"]) / baseline_metrics["MAE"] * 100 if baseline_metrics["MAE"] else None,
            "LightGBM_RMSE_reduction_percent": (baseline_metrics["RMSE"] - lightgbm_metrics["RMSE"]) / baseline_metrics["RMSE"] * 100 if baseline_metrics["RMSE"] else None,
            "LightGBM_WAPE_reduction_percent": (baseline_metrics["WAPE_percent"] - lightgbm_metrics["WAPE_percent"]) / baseline_metrics["WAPE_percent"] * 100 if baseline_metrics["WAPE_percent"] else None,
        }
    pred = predictions["LightGBM"]
    sku_details = []
    temp = test[["Product ID", TARGET, "rolling_std_7"]].copy()
    temp["prediction"] = pred
    for sku, rows in temp.groupby("Product ID"):
        sku_actual = rows[TARGET].to_numpy(dtype=float)
        sku_pred = rows["prediction"].to_numpy(dtype=float)
        sku_wape = float(np.abs(sku_actual - sku_pred).sum() / np.abs(sku_actual).sum() * 100) if np.abs(sku_actual).sum() else None
        if (sku_wape is not None and sku_wape >= 50) or rows[TARGET].eq(0).mean() >= .10 or rows["rolling_std_7"].median() >= 100:
            sku_details.append({"sku_id": str(sku), "WAPE_percent": sku_wape,
                                "zero_demand_share_percent": float(rows[TARGET].eq(0).mean() * 100),
                                "median_7_day_demand_std": float(rows["rolling_std_7"].median()),
                                "note": "Elevated error or intermittent/high-variance demand; review forecast with caution."})
    report["high_variance_or_intermittent_skus"] = sku_details
    joblib.dump({"model": models["LightGBM"], "encoder": encoder, "features": FEATURES,
                 "categorical_features": CATEGORICAL, "numeric_features": NUMERIC,
                 "target": TARGET, "train_end": report["train_end"]}, ROOT / "ml/forecaster_model.pkl")
    (ROOT / "ml/metrics_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
