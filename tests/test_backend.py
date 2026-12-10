"""Offline backend checks: no live Gemini calls or email deliveries."""
import json
from decimal import Decimal, ROUND_HALF_UP
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from google.genai import types

from backend import agent_orchestrator as agent
from backend import email_alerts as email
from backend import inventory_tools as inventory
from backend import po_generator as po


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch):
    with patch.dict(inventory.SIM_STATE, {"day_offset": 0, "po_queue": [],
                    "anomaly_tickets": [], "forced_anomalies": set()}, clear=True):
        with patch.object(email, "SENT_KEYS", set()):
            for key in ["GEMINI_API_KEY", "DEMO_RECIPIENT_EMAIL", "SMTP_SENDER_EMAIL", "SMTP_APP_PASSWORD"]:
                monkeypatch.delenv(key, raising=False)
            yield


def test_import_and_tool_schemas():
    for tool in agent.TOOLS:
        declaration = types.FunctionDeclaration.from_callable(client=MagicMock(), callable=tool)
        assert declaration.name == tool.__name__
    assert len(agent.TOOLS) == 6
    assert inventory.update_inventory_record in agent.TOOLS


def test_forecast_promotion_and_no_future_sales(monkeypatch):
    current, _ = inventory._context("P0001")
    mask = inventory.TEST_DATA.index == current.name
    data = inventory.TEST_DATA.copy()
    data.loc[mask, "Holiday/Promotion"] = 1
    monkeypatch.setattr(inventory, "TEST_DATA", data)
    forecast = inventory.forecast_sku_demand("P0001", 7)
    assert [d["uplift_multiplier"] for d in forecast["daily_forecast"]] == [1.25] * 3 + [1.0] * 4
    changed = inventory.DATA.copy()
    changed.loc[changed["Date"] >= current["Date"], "Units Sold"] = 999999
    monkeypatch.setattr(inventory, "DATA", changed)
    assert forecast == inventory.forecast_sku_demand("P0001", 7)
    assert all(d["predicted_units"] >= 0 for d in forecast["daily_forecast"])


def test_risk_formula():
    row, supplier = inventory._context("P0001")
    risk = inventory.evaluate_stockout_risk("P0001")
    expected = 1.65 * row["rolling_std_7"] * np.sqrt(supplier["Primary Lead Time"])
    assert risk["safety_stock"] == pytest.approx(expected)
    assert risk["dynamic_rop"] == pytest.approx(risk["predicted_daily"] * risk["primary_lead_time"] + expected)


def test_anomaly_blocks_po_and_deduplicates_ticket():
    inventory.SIM_STATE["forced_anomalies"].add("P0001")
    assert inventory.detect_shrinkage_anomaly("P0001")["status"] == "OPEN_AUDIT_REQUIRED"
    result = inventory.draft_purchase_order("P0001", "unused", 20, "Replenishment")
    assert result["status"] == "BLOCKED_ANOMALY"
    assert len(inventory.SIM_STATE["anomaly_tickets"]) == 1
    assert not inventory.SIM_STATE["po_queue"]


def test_po_moq_surcharge_and_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(po, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(inventory, "detect_shrinkage_anomaly", lambda sku: {"anomaly_detected": False})
    supplier = inventory.SUPPLIERS.loc["P0001"]
    result = inventory.draft_purchase_order("P0001", supplier["Express Backup Supplier"], 1,
                                           "Prevent an imminent stockout.", True)
    assert result["status"] == "PENDING_APPROVAL"
    assert result["order_qty"] == int(supplier["MOQ"])
    unit = (Decimal(str(supplier["Unit Cost (RM)"])) * Decimal("1.15")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    assert result["unit_cost_rm"] == float(unit)
    record = json.loads((tmp_path / f"{result['po_id']}.json").read_text())
    assert record["status"] == "PENDING_APPROVAL"
    assert (tmp_path / f"{result['po_id']}.pdf").read_bytes().startswith(b"%PDF-")
    assert len(inventory.SIM_STATE["po_queue"]) == 1
    inventory.draft_purchase_order("P0001", supplier["Express Backup Supplier"], 1, "Retry", True)
    assert len(inventory.SIM_STATE["po_queue"]) == 1


def test_po_cannot_override_status_or_escape_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(po, "OUTPUT_DIR", tmp_path)
    fields = dict(po_id="sample", status="APPROVED", order_qty=20, unit_cost_rm=8.0, total_cost_rm=160.0)
    po.create_po_document(fields)
    assert json.loads((tmp_path / "sample.json").read_text())["status"] == "PENDING_APPROVAL"
    with pytest.raises(ValueError):
        po.create_po_document(dict(fields, po_id="../escape"))


def test_simulated_email_dedup():
    with patch.object(email.smtplib, "SMTP_SSL") as smtp:
        assert email.dispatch_locked_email("Alert", "Body", "same")["status"] == "SIMULATED_SENT"
        assert email.dispatch_locked_email("Alert", "Body", "same")["status"] == "SKIPPED_DUPLICATE"
        smtp.assert_not_called()


def test_locked_smtp_and_failed_send_retry(monkeypatch):
    monkeypatch.setenv("DEMO_RECIPIENT_EMAIL", "demo@example.com")
    monkeypatch.setenv("SMTP_SENDER_EMAIL", "sender@example.com")
    monkeypatch.setenv("SMTP_APP_PASSWORD", "test-only-placeholder")
    with patch.object(email.smtplib, "SMTP_SSL") as smtp:
        connection = smtp.return_value.__enter__.return_value
        connection.send_message.return_value = {}
        assert email.dispatch_locked_email("Alert", "Body", "key")["status"] == "SENT"
        assert connection.send_message.call_args.kwargs["to_addrs"] == ["demo@example.com"]
        smtp.assert_called_once()
    with patch.object(email.smtplib, "SMTP_SSL", side_effect=OSError("offline")):
        assert email.dispatch_locked_email("Alert", "Body", "retry")["status"] == "SEND_FAILED"
    assert "retry" not in email.SENT_KEYS


def test_email_critical_gate_and_day_key(monkeypatch):
    monkeypatch.setattr(inventory, "evaluate_stockout_risk", lambda sku: {"risk_status": "HEALTHY"})
    assert inventory.send_stockout_email("P0001", "Alert", "Body")["status"] == "SKIPPED_NOT_CRITICAL"
    monkeypatch.setattr(inventory, "evaluate_stockout_risk", lambda sku: {"risk_status": "CRITICAL"})
    assert inventory.send_stockout_email("P0001", "Alert", "Body")["dedup_key"] == "P0001_day_0"


def test_orchestrator_trace(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-placeholder")
    response = SimpleNamespace(text="Draft remains pending approval.", automatic_function_calling_history=[
        types.Content(parts=[types.Part(function_call=types.FunctionCall(name="evaluate_stockout_risk", args={"sku_id": "P0001"}))]),
        types.Content(parts=[types.Part(function_response=types.FunctionResponse(name="evaluate_stockout_risk", response={"risk_status": "CRITICAL"}))])])
    with patch.object(agent.genai, "Client") as client:
        generate = client.return_value.__enter__.return_value.models.generate_content
        generate.return_value = response
        result = agent.run_inventory_agent("Evaluate P0001")
        assert result["summary"] == response.text
        assert result["trace"][0].startswith("TOOL CALL ->")
        assert result["trace"][1].startswith("TOOL RESULT <-")
        assert generate.call_args.kwargs["model"] == "gemini-3.8-flash"


def test_invalid_inputs_and_missing_key():
    with pytest.raises(ValueError):
        inventory.forecast_sku_demand("UNKNOWN")
    with pytest.raises(ValueError):
        inventory.forecast_sku_demand("P0001", 0)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        agent.run_inventory_agent("Evaluate P0001")
