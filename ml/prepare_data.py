"""Prepare one year of S001 history and a reproducible supplier catalog for 90-day replay."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = [f"P{i:04d}" for i in range(1, 21)]
REPLAY_DAYS = 90


def main():
    data = pd.read_csv(ROOT / "data/retail_store_inventory.csv", parse_dates=["Date"])
    data = data.loc[(data["Store ID"] == "S001") & data["Product ID"].isin(PRODUCTS)].copy()
    data["Demand Forecast"] = data["Demand Forecast"].clip(lower=0)
    data = data.sort_values(["Product ID", "Date"])
    if data.duplicated(["Product ID", "Date"]).any():
        raise ValueError("Duplicate SKU dates in source data")
    data = data.groupby("Product ID", group_keys=False).tail(365).reset_index(drop=True)
    counts = data.groupby("Product ID").size()
    if set(counts.index) != set(PRODUCTS) or not counts.eq(365).all():
        raise ValueError("Expected 365 observations for each of 20 SKUs")
    for _, group in data.groupby("Product ID"):
        if not group["Date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
            raise ValueError("Expected contiguous daily history")
    data.to_csv(ROOT / "data/kaggle_store_s001.csv", index=False, date_format="%Y-%m-%d")
    rng = np.random.default_rng(42)
    catalog = []
    for product in PRODUCTS:
        category = data.loc[data["Product ID"] == product, "Category"].mode().iloc[0]
        catalog.append({
            "Product ID": product, "SKU Name": f"{category} Item {product}",
            "Category": category, "Primary Supplier": f"{category} Primary Supply",
            "Primary Lead Time": int(rng.integers(4, 8)),
            "Express Backup Supplier": f"{category} Express Supply",
            "Express Lead Time": int(rng.integers(1, 3)),
            "Unit Cost (RM)": round(float(rng.uniform(8, 65)), 2),
            "Express Surcharge (%)": 15.0, "MOQ": int(rng.choice([20, 30, 50])),
            "Shelf Life (Days)": int(rng.choice([14, 30, 90, 180])),
        })
    pd.DataFrame(catalog).to_csv(ROOT / "data/suppliers.csv", index=False)
    print(f"Prepared {len(data):,} rows and {len(catalog)} suppliers (seed 42).")


if __name__ == "__main__":
    main()
