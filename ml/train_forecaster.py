"""Train daily demand forecasts using past-only demand features."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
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
    test_mask = data.groupby("Product ID")["Date"].rank(method="first", ascending=False).le(30)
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
    report = {
        "target": TARGET, "train_rows": len(train), "test_rows": len(test),
        "holdout_days_per_sku": 30, "train_end": str(train["Date"].max().date()),
        "test_start": str(test["Date"].min().date()), "test_end": str(test["Date"].max().date()),
        "evaluation": "Rolling one-day-ahead; observed prior test days update lag features; no fitting on test rows. Calendar, price, promotion, weather and seasonality assumed available at prediction time.",
        "mape_definition": "Mean absolute percentage error times 100; zero actual demand excluded.",
        "zero_demand_test_rows": int(test[TARGET].eq(0).sum()), "models": {},
    }
    actual = test[TARGET].to_numpy()
    nonzero = actual != 0
    for name, model in models.items():
        model.fit(x_train, train[TARGET])
        prediction = np.maximum(model.predict(x_test), 0)
        report["models"][name] = {
            "RMSE": float(np.sqrt(mean_squared_error(actual, prediction))),
            "MAPE_percent": float(np.mean(np.abs((actual[nonzero] - prediction[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None,
        }
    joblib.dump({"model": models["LightGBM"], "encoder": encoder, "features": FEATURES,
                 "categorical_features": CATEGORICAL, "numeric_features": NUMERIC,
                 "target": TARGET, "train_end": report["train_end"]}, ROOT / "ml/forecaster_model.pkl")
    (ROOT / "ml/metrics_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
