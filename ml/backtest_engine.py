"""Compare inventory policies over the 90-day holdout."""
import json
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from train_forecaster import load_split, encode

REPLAY_DAYS = 90

ROOT = Path(__file__).resolve().parents[1]
WHOLESALE_COST_RATE = 0.60
EXPRESS_SURCHARGE_RATE = 0.15
ORDER_PROCESSING_FEE_RM = 15.0


def simulate(history, supplier, dynamic):
    on_hand = float(history.iloc[0]["Inventory Level"])
    pending = []
    stockout_days = switches = orders = 0
    lost_units = 0.0
    procurement_spend_rm = express_surcharge_rm = processing_fees_rm = 0.0
    for day, row in enumerate(history.to_dict("records")):
        on_hand += sum(qty for arrival, qty in pending if arrival <= day)
        pending = [(arrival, qty) for arrival, qty in pending if arrival > day]
        lead = int(supplier["Primary Lead Time"])
        prediction = max(float(row["prediction"]), 0.0)
        position = on_hand + sum(qty for _, qty in pending)
        threshold = prediction * lead + 1.65 * row["rolling_std_7"] * math.sqrt(lead) if dynamic else 80.0
        # Both policies count outstanding orders to avoid duplicate replenishment.
        if position < threshold:
            dos = on_hand / prediction if prediction > 0 else float("inf")
            express = dynamic and dos <= lead
            arrival_lead = int(supplier["Express Lead Time"]) if express else lead
            # Common order-up-to sizing isolates the reorder and supplier policy.
            target = row["rolling_mean_7"] * (lead + 7)
            quantity = max(int(supplier["MOQ"]), math.ceil(target - position))
            pending.append((day + arrival_lead, quantity))
            orders += 1
            switches += int(express)
            wholesale_unit_cost = float(row["Price"]) * WHOLESALE_COST_RATE
            procurement_spend_rm += quantity * wholesale_unit_cost
            express_surcharge_rm += quantity * wholesale_unit_cost * EXPRESS_SURCHARGE_RATE if express else 0.0
            processing_fees_rm += ORDER_PROCESSING_FEE_RM
        demand = max(float(row["Units Sold"]), 0.0)
        lost = max(demand - on_hand, 0.0)
        stockout_days += int(lost > 0)
        lost_units += lost
        on_hand = max(on_hand - demand, 0.0)
    return {"stockout_sku_days": stockout_days, "lost_units": lost_units,
            "express_switch_count": switches, "orders": orders,
            "regular_wholesale_spend_rm": procurement_spend_rm,
            "express_surcharge_rm": express_surcharge_rm,
            "order_processing_fees_rm": processing_fees_rm,
            "total_procurement_spend_rm": procurement_spend_rm + express_surcharge_rm + processing_fees_rm}


def main():
    bundle = joblib.load(ROOT / "ml/forecaster_model.pkl")
    _, test = load_split()
    test["prediction"] = np.maximum(bundle["model"].predict(encode(test, bundle["encoder"])), 0)
    suppliers = pd.read_csv(ROOT / "data/suppliers.csv").set_index("Product ID")
    totals = {strategy: dict(stockout_sku_days=0, lost_units=0.0, express_switch_count=0, orders=0,
                             regular_wholesale_spend_rm=0.0, express_surcharge_rm=0.0,
                             order_processing_fees_rm=0.0, total_procurement_spend_rm=0.0)
              for strategy in ["Strategy A", "Strategy B"]}
    per_sku = {}
    for product, history in test.groupby("Product ID"):
        if len(history) != REPLAY_DAYS:
            raise ValueError(f"Expected {REPLAY_DAYS} held-out days for {product}, got {len(history)}")
        per_sku[product] = {}
        for strategy in totals:
            result = simulate(history.sort_values("Date"), suppliers.loc[product], strategy == "Strategy B")
            per_sku[product][strategy] = result
            for key, value in result.items():
                totals[strategy][key] += value
    baseline = totals["Strategy A"]["stockout_sku_days"]
    incremental_cost = totals["Strategy B"]["total_procurement_spend_rm"] - totals["Strategy A"]["total_procurement_spend_rm"]
    price_by_sku = test.groupby("Product ID")["Price"].first().to_dict()
    preserved_gross_margin = 0.0
    for product in per_sku:
        avoided_lost_units = per_sku[product]["Strategy A"]["lost_units"] - per_sku[product]["Strategy B"]["lost_units"]
        preserved_gross_margin += avoided_lost_units * float(price_by_sku[product]) * (1 - WHOLESALE_COST_RATE)
    report = {
        "label": "90-Day Simulated Holdout Result (Single Store S001, 20 SKUs)",
        "window_start": str(test["Date"].min().date()), "window_end": str(test["Date"].max().date()),
        "sku_count": int(test["Product ID"].nunique()), "simulated_sku_days": len(test),
        "stockout_sku_days_reduction_percent": 100 * (baseline - totals["Strategy B"]["stockout_sku_days"]) / baseline if baseline else None,
        "express_switch_count": totals["Strategy B"]["express_switch_count"],
        "economics": {
            "wholesale_unit_cost_assumption": "0.60 * dataset Price",
            "express_surcharge_assumption": "+15% of wholesale unit cost on express orders",
            "order_processing_fee_rm": ORDER_PROCESSING_FEE_RM,
            "strategy_a_total_procurement_spend_rm": totals["Strategy A"]["total_procurement_spend_rm"],
            "strategy_b_total_procurement_spend_rm": totals["Strategy B"]["total_procurement_spend_rm"],
            "strategy_a_regular_wholesale_spend_rm": totals["Strategy A"]["regular_wholesale_spend_rm"],
            "strategy_b_regular_wholesale_spend_rm": totals["Strategy B"]["regular_wholesale_spend_rm"],
            "strategy_b_express_surcharge_rm": totals["Strategy B"]["express_surcharge_rm"],
            "incremental_procurement_cost_strategy_b_over_a_rm": incremental_cost,
            "estimated_gross_margin_preserved_from_prevented_lost_sales_rm": preserved_gross_margin,
            "net_simulated_economic_benefit_rm": preserved_gross_margin - incremental_cost,
            "gross_margin_assumption": "Prevented lost units * (dataset Price - 0.60 * Price); sales are valued at retail Price.",
        },
        "strategies": totals, "per_sku": per_sku,
        "assumptions": [
            "Start each SKU with its first held-out Inventory Level, identical for both policies; no opening inbound orders.",
            "Receive orders at day start, review inventory position before demand, then fulfill Units Sold; unmet demand is lost sales.",
            "One review per day. Static reorder: inventory position < 80. Dynamic reorder: position < predicted_daily * primary_lead + 1.65 * rolling_std_7 * sqrt(primary_lead).",
            "Dynamic orders use express when on-hand / predicted_daily <= primary_lead; zero prediction gives infinite DOS.",
            "Both policies order max(MOQ, ceil(prior 7-day mean * (primary_lead + 7) - inventory position)). Arrivals use supplier calendar-day lead times.",
            "Predictions are rolling one-day-ahead with observed prior-day demand; no retraining during holdout.",
            "Economics use dataset Price as retail price, wholesale cost at 60% of Price, +15% express surcharge on wholesale cost, and RM 15/order processing fee.",
            "Expiry, warehouse holding cost and shelf capacity are not modeled; simulated margin is not realized profit.",
            "Stockout SKU-day means strictly positive unmet demand; reduction is null when baseline stockouts are zero.",
            "Simulation only; no purchase orders or email alerts are generated.",
        ],
    }
    (ROOT / "ml/backtest_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_sku"}, indent=2))


if __name__ == "__main__":
    main()
