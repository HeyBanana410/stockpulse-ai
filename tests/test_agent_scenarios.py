"""Competition benchmarks using real inventory tools and mocked SMTP transport."""
import json
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from unittest.mock import MagicMock

import pytest
import pandas as pd

from backend import email_alerts
from backend import data_manager
from backend import inventory_tools as tools
from backend import po_generator
from backend.data_manager import AUDIT_COLUMNS, DataManager


@pytest.fixture(autouse=True)
def isolated_benchmark(monkeypatch, tmp_path):
    """Restore state automatically and keep generated documents in pytest storage."""
    monkeypatch.setattr(tools, "SIM_STATE", {"day_offset": 0, "po_queue": [],
                                            "anomaly_tickets": [], "forced_anomalies": set()})
    monkeypatch.setattr(tools, "DATA", tools.DATA.copy(deep=True))
    monkeypatch.setattr(tools, "TEST_DATA", tools.TEST_DATA.copy(deep=True))
    monkeypatch.setattr(email_alerts, "SENT_KEYS", set())
    monkeypatch.setattr(po_generator, "OUTPUT_DIR", tmp_path)
    smtp = MagicMock()
    smtp.return_value.__enter__.return_value.send_message.return_value = {}
    monkeypatch.setattr(email_alerts.smtplib, "SMTP_SSL", smtp)
    return smtp


def arrange_critical_snapshot(sku_id, promotion=False):
    """Create genuine depleted stock without an unexplained inventory loss."""
    current = tools.TEST_DATA.loc[tools.TEST_DATA["Product ID"] == sku_id].sort_values("Date").iloc[0]
    previous_index = tools.DATA.loc[(tools.DATA["Product ID"] == sku_id) &
                                    (tools.DATA["Date"] < current["Date"])].sort_values("Date").index[-1]
    tools.DATA.loc[previous_index, ["Inventory Level", "Units Ordered"]] = 0
    tools.TEST_DATA.loc[current.name, "Inventory Level"] = 0
    tools.TEST_DATA.loc[current.name, "Holiday/Promotion"] = int(promotion)


def test_1_normal_rop_and_risk_calculation():
    risk = tools.evaluate_stockout_risk("P0001")
    assert risk["dynamic_rop"] > 0
    assert risk["risk_status"] in {"CRITICAL", "WARNING", "HEALTHY"}
    assert risk["dynamic_rop"] == pytest.approx(
        risk["predicted_daily"] * risk["primary_lead_time"] + risk["safety_stock"])


def test_2_promotion_surge_moq_enforcement():
    arrange_critical_snapshot("P0001", promotion=True)
    forecast = tools.forecast_sku_demand("P0001", 4)
    assert [day["uplift_multiplier"] for day in forecast["daily_forecast"]] == [1.25, 1.25, 1.25, 1.0]
    supplier = tools.SUPPLIERS.loc["P0001"]
    moq = int(supplier["MOQ"])
    order = tools.draft_purchase_order("P0001", supplier["Express Backup Supplier"], moq - 1,
                                       "Promotion surge requires replenishment.", is_express=True)
    assert order["order_qty"] == moq
    assert order["status"] == "PENDING_APPROVAL"
    assert tools.SIM_STATE["po_queue"][0]["po_id"] == order["po_id"]


def test_3_tight_lead_time_express_supplier_switch():
    arrange_critical_snapshot("P0001")
    supplier = tools.SUPPLIERS.loc["P0001"]
    risk = tools.evaluate_stockout_risk("P0001")
    assert risk["days_until_stockout"] <= risk["primary_lead_time"]
    blocked = tools.draft_purchase_order("P0001", supplier["Primary Supplier"], 50, "Tight lead time")
    assert blocked["status"] == "EXPRESS_REQUIRED"
    order = tools.draft_purchase_order("P0001", supplier["Express Backup Supplier"], 50,
                                       "Use express to avoid a stockout.", is_express=True)
    assert order["shipping_mode"] == "EXPRESS"
    assert order["supplier_name"] == supplier["Express Backup Supplier"]
    expected = (Decimal(str(supplier["Unit Cost (RM)"])) * Decimal("1.15")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP)
    assert order["unit_cost_rm"] == float(expected)
    assert order["total_cost_rm"] == float(expected * order["order_qty"])
    assert order["express_surcharge_percent"] == 15.0
    assert order["status"] == "PENDING_APPROVAL"
    stored = json.loads((po_generator.OUTPUT_DIR / f"{order['po_id']}.json").read_text())
    assert stored["shipping_mode"] == "EXPRESS"


def test_4_shrinkage_anomaly_blocks_blind_po():
    tools.SIM_STATE["forced_anomalies"].add("P0004")
    try:
        anomaly = tools.detect_shrinkage_anomaly("P0004")
        assert anomaly["anomaly_detected"] is True
        assert anomaly["ticket"]["status"] == "OPEN_AUDIT_REQUIRED"
        supplier = tools.SUPPLIERS.loc["P0004"]
        order = tools.draft_purchase_order("P0004", supplier["Express Backup Supplier"], 50,
                                           "Attempt replenishment while audit is open.", is_express=True)
        assert order["status"] == "BLOCKED_ANOMALY"
        assert not tools.SIM_STATE["po_queue"]
        assert len(tools.SIM_STATE["anomaly_tickets"]) == 1
    finally:
        tools.SIM_STATE["forced_anomalies"].discard("P0004")
    assert "P0004" not in tools.SIM_STATE["forced_anomalies"]


def test_5_email_alert_deduplication_guardrail(monkeypatch, isolated_benchmark):
    arrange_critical_snapshot("P0001")
    monkeypatch.setenv("DEMO_RECIPIENT_EMAIL", "demo@example.com")
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "sender@example.com")
    monkeypatch.setenv("SMTP_APP_PASSWORD", "mock-smtp-password")
    first = tools.send_stockout_email("P0001", "Critical stockout risk", "Please review this SKU.")
    second = tools.send_stockout_email("P0001", "Critical stockout risk", "Please review this SKU.")
    assert first["status"] == "SENT"
    assert second["status"] == "SKIPPED_DUPLICATE"
    assert first["dedup_key"] == second["dedup_key"] == "P0001_day_0"
    connection = isolated_benchmark.return_value.__enter__.return_value
    connection.send_message.assert_called_once()
    assert connection.send_message.call_args.kwargs["to_addrs"] == ["demo@example.com"]


def test_6_bidirectional_dataset_edit_and_sync(monkeypatch):
    sheet = MagicMock()
    worksheet = sheet.sheet1
    worksheet.id = 7
    worksheet.get_all_values.return_value = [
        ["Date", "Product ID", "Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast"],
        ["2024-01-01", "P0001", "25", "2", "0", "3"],
        ["2024-01-02", "P0001", "40", "3", "0", "4"],
    ]
    audit = sheet.worksheet.return_value
    audit.id = 8
    audit.row_values.return_value = AUDIT_COLUMNS
    manager = DataManager()
    monkeypatch.setattr(manager, "_spreadsheet", lambda sheet_url: sheet)
    manager.sync_now(sheet_url="inventory-sheet")
    tools.SIM_STATE["data_manager"] = manager
    # Pretend a manager edited the sheet after the last pull.
    worksheet.get_all_values.return_value[-1][2] = "45"
    result = tools.update_inventory_record("P0001", "RESTOCK_RECEIVED", 50, "Received 50 units")
    assert manager.get_current_inventory("P0001").iloc[0]["Inventory Level"] == 95
    assert tools.evaluate_stockout_risk("P0001")["stock"] == 95
    assert result == manager.transaction_log.iloc[0].to_dict()
    assert result["Source"] == "AI_AGENT"
    assert result["Delta"] == 50
    sheet.batch_update.assert_called_once()
    update, append = sheet.batch_update.call_args.args[0]["requests"]
    assert update["updateCells"]["start"] == {"sheetId": 7, "rowIndex": 2, "columnIndex": 2}
    assert update["updateCells"]["rows"][0]["values"][0]["userEnteredValue"] == {"numberValue": 95}
    assert append["appendCells"]["sheetId"] == 8
    assert append["appendCells"]["rows"][0]["values"][6]["userEnteredValue"] == {"stringValue": "AI_AGENT"}

    tools.advance_simulation_days()
    tools.rewind_simulation_days()
    assert manager.replay_local
    tools.update_inventory_record("P0001", "SET_STOCK", 30, "Local replay adjustment")
    assert tools.current_inventory("P0001") == 30
    sheet.batch_update.assert_called_once()


def test_7_time_travel_rewind_and_reset():
    state = tools.SIM_STATE
    manager = tools.active_data_manager()
    sku = "P0001"
    day_one_stock = tools.current_inventory(sku)
    tools.update_inventory_record(sku, "SET_STOCK", 123, "Opening audit")
    state["po_queue"].append({"po_id": "REWIND-PO", "status": "APPROVED"})
    state["in_transit_pos"] = [
        {"po_id": "REWIND-PO", "sku_id": sku, "order_qty": 50, "arrival_day": 3, "received": False},
    ]
    state["anomaly_tickets"].append({"ticket_id": "OPEN-AUDIT"})
    audit = manager.transaction_log.copy()
    queue = deepcopy(state["po_queue"])
    transit = deepcopy(state["in_transit_pos"])
    tickets = deepcopy(state["anomaly_tickets"])

    assert tools.advance_simulation_days(5) == 5
    assert tools.current_inventory(sku) == 173
    assert len(manager.transaction_log) == 2
    state["po_queue"][0]["status"] = "CHANGED_AFTER_ADVANCE"
    state["anomaly_tickets"].clear()

    assert tools.rewind_simulation_days(3) == 2
    assert tools.current_inventory(sku) == 123
    assert state["in_transit_pos"] == transit
    assert tools.rewind_simulation_days(2) == 0
    assert tools.current_inventory(sku) == 123
    assert state["po_queue"] == queue
    assert state["in_transit_pos"] == transit
    assert state["anomaly_tickets"] == tickets
    assert manager.transaction_log.equals(audit)
    assert tools.rewind_simulation_days(7) == 0

    tools.advance_simulation_days(5)
    tools.reset_simulation_to_day_1()
    assert state["day_offset"] == 0
    assert tools.current_inventory(sku) == day_one_stock
    assert not state["history_stack"] and not state["po_queue"]
    assert not state["in_transit_pos"] and not state["anomaly_tickets"]
    assert manager.transaction_log.empty


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
def test_8_raw_multi_store_upload_cleans_inventory(extension):
    raw = pd.DataFrame([
        ("S002", "P0001", "2024-01-02", 42, 7, 12, -2, 8, 0),
        ("S001", "P0001", "2024-01-02", -4, "bad", None, -8, "unknown", None),
        ("S001", "P0001", "Jan 3, 2024", 17, 6, 2, 10, 9, 1),
        ("S001", "P0001", "bad date", 999, 0, 0, 0, 0, 0),
    ], columns=["Store ID", "Product ID", "Date", "Inventory Level", "Units Sold", "Units Ordered",
                "Demand Forecast", "Price", "Discount"])
    upload = BytesIO()
    upload.name = f"inventory.{extension}"
    if extension == "csv":
        upload.write(raw.to_csv(index=False).encode("utf-8"))
    else:
        raw.to_excel(upload, index=False)
    manager = DataManager.from_upload(upload)
    assert manager.store_ids == ("S001", "S002")
    assert manager.store_id == "S001"
    assert len(manager.dataframe) == 2
    assert manager.dataframe.iloc[0][["Inventory Level", "Units Sold", "Units Ordered",
                                     "Demand Forecast", "Price", "Discount"]].eq(0).all()
    assert manager.get_current_inventory("P0001").iloc[0]["Inventory Level"] == 17
    other = manager.for_store("S002")
    assert other.get_current_inventory("P0001").iloc[0]["Inventory Level"] == 42
    assert other.dataframe.iloc[0]["Demand Forecast"] == 0


@pytest.mark.parametrize("public_export", [False, True], ids=["worksheet", "public-csv"])
def test_9_multi_store_google_sheet_sync(public_export, monkeypatch):
    rows = [
        ["Date", "Store ID", "Product ID", "Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast"],
        ["2024-01-02", "S002", "P0001", "50", "2", "0", "5"],
        ["2024-01-02", "S001", "P0001", "20", "3", "0", "4"],
        ["2024-01-02", "S001", "P0001", "35", "3", "0", "4"],
        ["2024-01-02", "S003", "P0001", "25", "1", "0", "2"],
    ]
    manager = DataManager()
    sheet = MagicMock()
    if public_export:
        payload = pd.DataFrame(rows[1:], columns=rows[0]).to_csv(index=False).encode()
        monkeypatch.setattr(data_manager, "urlopen", lambda url, timeout: BytesIO(payload))
        frame = manager.sync_now(public_csv_url="https://docs.google.com/spreadsheets/d/test/export?format=csv")
    else:
        sheet.sheet1.id = 7
        sheet.sheet1.get_all_values.return_value = rows
        sheet.worksheet.return_value.id = 8
        sheet.worksheet.return_value.row_values.return_value = AUDIT_COLUMNS
        monkeypatch.setattr(manager, "_spreadsheet", lambda sheet_url: sheet)
        frame = manager.sync_now(sheet_url="inventory-sheet")

    assert manager.store_ids == ("S001", "S002", "S003")
    assert manager.store_id == "S001"
    assert frame["Store ID"].tolist() == ["S001"]
    assert frame["Inventory Level"].tolist() == [35]
    other = manager.for_store("S002")
    assert other.sync_now()["Inventory Level"].tolist() == [50]
    assert other.mode == manager.mode
    if public_export:
        with pytest.raises(ValueError, match="read-only"):
            other.apply_stock_change("P0001", 10)
    else:
        manager.apply_stock_change("P0001", 10)
        update = sheet.batch_update.call_args.args[0]["requests"][0]["updateCells"]
        assert update["start"] == {"sheetId": 7, "rowIndex": 3, "columnIndex": 3}
        assert manager.get_current_inventory("P0001").iloc[0]["Inventory Level"] == 45
        other.apply_stock_change("P0001", 5)
        update = sheet.batch_update.call_args.args[0]["requests"][0]["updateCells"]
        assert update["start"] == {"sheetId": 7, "rowIndex": 1, "columnIndex": 3}
