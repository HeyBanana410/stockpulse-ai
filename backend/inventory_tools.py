"""Typed inventory tools for the 30-day StockPulse AI simulation."""
import math
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from backend.email_alerts import dispatch_locked_email
from backend.po_generator import create_po_document
from ml.train_forecaster import engineer_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_BUNDLE = joblib.load(ROOT / "ml/forecaster_model.pkl")
SUPPLIERS = pd.read_csv(ROOT / "data/suppliers.csv").set_index("Product ID")
DATA = pd.read_csv(ROOT / "data/kaggle_store_s001.csv", parse_dates=["Date"])
DATA["Demand Forecast"] = DATA["Demand Forecast"].clip(lower=0)
ENGINEERED_DATA = engineer_features(DATA)
TEST_DATA = ENGINEERED_DATA.groupby("Product ID", group_keys=False).tail(30)
SIM_STATE = {"day_offset": 0, "po_queue": [], "anomaly_tickets": [], "forced_anomalies": set()}


def _context(sku_id):
    if sku_id not in SUPPLIERS.index:
        raise ValueError(f"Unknown SKU: {sku_id}")
    day = SIM_STATE["day_offset"]
    if type(day) is not int or not 0 <= day < 30:
        raise ValueError("day_offset must be an integer from 0 to 29")
    rows = TEST_DATA.loc[TEST_DATA["Product ID"] == sku_id].sort_values("Date")
    return rows.iloc[day], SUPPLIERS.loc[sku_id]


def forecast_sku_demand(sku_id: str, horizon_days: int = 7) -> dict:
    """Forecast a SKU recursively from the selected simulation day.

    Args:
        sku_id: Product ID P0001 through P0020.
        horizon_days: Forecast horizon from 1 to 30 days.

    Returns:
        Daily and total unit demand, supplier details and promotion adjustment.
        Future covariates are held at today's values; future actual sales are never used.
    """
    if type(horizon_days) is not int or not 1 <= horizon_days <= 30:
        raise ValueError("horizon_days must be an integer from 1 to 30")
    current, supplier = _context(sku_id)
    past = DATA.loc[(DATA["Product ID"] == sku_id) & (DATA["Date"] < current["Date"]), "Units Sold"].astype(float).tolist()
    daily = []
    for offset in range(horizon_days):
        date = current["Date"] + pd.Timedelta(days=offset)
        values = current.to_dict()
        values.update(Lag_1=past[-1], Lag_7=past[-7], rolling_mean_7=float(np.mean(past[-7:])),
                      rolling_std_7=float(np.std(past[-7:], ddof=1)), rolling_mean_14=float(np.mean(past[-14:])),
                      DayOfWeek=date.day_of_week, Month=date.month)
        frame = pd.DataFrame([values])[MODEL_BUNDLE["features"]].copy()
        categories = MODEL_BUNDLE["categorical_features"]
        frame[categories] = MODEL_BUNDLE["encoder"].transform(frame[categories].astype(str))
        base = max(float(MODEL_BUNDLE["model"].predict(frame)[0]), 0.0)
        uplift = 1.25 if int(current["Holiday/Promotion"]) == 1 and offset < 3 else 1.0
        predicted = base * uplift
        past.append(predicted)
        daily.append({"day": offset + 1, "date": str(date.date()), "base_prediction": base,
                      "uplift_multiplier": uplift, "predicted_units": predicted})
    return {"sku_id": sku_id, "horizon_days": horizon_days, "daily_forecast": daily,
            "predicted_daily": daily[0]["predicted_units"], "total_predicted_units": sum(x["predicted_units"] for x in daily),
            "primary_supplier": str(supplier["Primary Supplier"]), "primary_lead_time": int(supplier["Primary Lead Time"]),
            "express_backup_supplier": str(supplier["Express Backup Supplier"]), "express_lead_time": int(supplier["Express Lead Time"])}


def evaluate_stockout_risk(sku_id: str) -> dict:
    """Compute current stock, safety stock, dynamic ROP, DOS and risk status for a SKU."""
    row, supplier = _context(sku_id)
    predicted = forecast_sku_demand(sku_id, 1)["predicted_daily"]
    stock = max(float(row["Inventory Level"]), 0.0)
    lead = int(supplier["Primary Lead Time"])
    safety = 1.65 * float(row["rolling_std_7"]) * math.sqrt(lead)
    rop = predicted * lead + safety
    dos = stock / predicted if predicted > 0 else None
    risk = "CRITICAL" if dos is not None and dos <= lead else "WARNING" if stock <= rop else "HEALTHY"
    return {"sku_id": sku_id, "date": str(row["Date"].date()), "stock": stock,
            "predicted_daily": predicted, "safety_stock": safety, "dynamic_rop": rop,
            "days_until_stockout": dos, "risk_status": risk, "primary_lead_time": lead,
            "primary_supplier": str(supplier["Primary Supplier"]),
            "express_backup_supplier": str(supplier["Express Backup Supplier"]), "moq": int(supplier["MOQ"])}


def detect_shrinkage_anomaly(sku_id: str) -> dict:
    """Detect forced or unexplained prior-day shrinkage and open one audit ticket per SKU/day.

    Inventory is treated as opening stock; prior-day Units Ordered are assumed
    received before today's opening snapshot because arrival records are unavailable.
    """
    row, _ = _context(sku_id)
    previous = DATA.loc[(DATA["Product ID"] == sku_id) & (DATA["Date"] < row["Date"])].sort_values("Date").iloc[-1]
    expected = max(float(previous["Inventory Level"]) - float(previous["Units Sold"]), 0.0) + float(previous["Units Ordered"])
    drop = max(expected - float(row["Inventory Level"]), 0.0)
    threshold = 2.5 * float(row["rolling_std_7"])
    forced = sku_id in SIM_STATE["forced_anomalies"]
    existing = next((t for t in SIM_STATE["anomaly_tickets"] if t["sku_id"] == sku_id and t["day_offset"] == SIM_STATE["day_offset"]), None)
    detected = forced or (drop > threshold and drop > 15) or existing is not None
    if detected and existing is None:
        existing = {"ticket_id": f"AUDIT-{uuid4().hex[:12]}", "sku_id": sku_id,
                    "day_offset": SIM_STATE["day_offset"], "date": str(row["Date"].date()),
                    "status": "OPEN_AUDIT_REQUIRED", "unexplained_drop": drop, "forced": forced}
        SIM_STATE["anomaly_tickets"].append(existing)
    return {"sku_id": sku_id, "anomaly_detected": bool(detected), "unexplained_drop": drop,
            "std_threshold": threshold, "status": "OPEN_AUDIT_REQUIRED" if detected else "NORMAL", "ticket": existing}


def draft_purchase_order(sku_id: str, supplier_name: str, order_qty: int, reason: str, is_express: bool = False) -> dict:
    """Create an MOQ-compliant approval-only PO; block anomalies and validate the supplier.

    Args:
        sku_id: Product ID to replenish.
        supplier_name: Exact catalog primary or express supplier name.
        order_qty: Positive integer quantity; raised to the MOQ when necessary.
        reason: English justification for the draft order.
        is_express: Use catalog express supplier with a 15 percent cost surcharge.
    """
    row, supplier = _context(sku_id)
    if type(order_qty) is not int or order_qty <= 0 or type(is_express) is not bool or not reason.strip():
        raise ValueError("Positive integer quantity, Boolean delivery mode and reason are required")
    anomaly = detect_shrinkage_anomaly(sku_id)
    if anomaly["anomaly_detected"]:
        return {"status": "BLOCKED_ANOMALY", "sku_id": sku_id, "ticket": anomaly["ticket"]}
    risk = evaluate_stockout_risk(sku_id)
    if risk["risk_status"] == "CRITICAL" and not is_express:
        return {"status": "EXPRESS_REQUIRED", "sku_id": sku_id, "supplier_name": risk["express_backup_supplier"]}
    expected_supplier = str(supplier["Express Backup Supplier"] if is_express else supplier["Primary Supplier"])
    if supplier_name != expected_supplier:
        raise ValueError("Supplier must match the catalog and delivery mode")
    existing = next((p for p in SIM_STATE["po_queue"] if p["sku_id"] == sku_id and p["day_offset"] == SIM_STATE["day_offset"]), None)
    if existing:
        return dict(existing)
    qty = max(order_qty, int(supplier["MOQ"]))
    unit = (Decimal(str(supplier["Unit Cost (RM)"])) * (Decimal("1.15") if is_express else Decimal("1"))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    po = {"po_id": f"PO-{uuid4().hex}", "sku_id": sku_id, "sku_name": str(supplier["SKU Name"]),
          "supplier_name": expected_supplier, "order_qty": qty, "unit_cost_rm": float(unit),
          "total_cost_rm": float(unit * qty), "express_surcharge_percent": 15.0 if is_express else 0.0,
          "is_express": is_express, "delivery_mode": "EXPRESS" if is_express else "PRIMARY",
          "shipping_mode": "EXPRESS" if is_express else "STANDARD",
          "lead_time_days": int(supplier["Express Lead Time"] if is_express else supplier["Primary Lead Time"]),
          "reason": reason, "status": "PENDING_APPROVAL", "day_offset": SIM_STATE["day_offset"],
          "simulation_date": str(row["Date"].date()), "created_at": datetime.now(timezone.utc).isoformat()}
    po["pdf_path"] = create_po_document(po)
    SIM_STATE["po_queue"].append(po)
    return dict(po)


def send_stockout_email(sku_id: str, subject: str, summary_body: str) -> dict:
    """Send a recipient-locked, daily-deduplicated alert for a CRITICAL SKU only."""
    risk = evaluate_stockout_risk(sku_id)
    if risk["risk_status"] != "CRITICAL":
        return {"status": "SKIPPED_NOT_CRITICAL", "sku_id": sku_id}
    return dispatch_locked_email(subject, summary_body, dedup_key=f"{sku_id}_day_{SIM_STATE['day_offset']}")
