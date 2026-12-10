"""Exercise dashboard interactions without live Gemini or SMTP calls."""
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from backend.data_manager import DataManager

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["upload", "google_sheets", "public_csv"])
def test_store_switch_keeps_replays_separate(mode):
    frame = pd.DataFrame({
        "Date": ["2024-01-01", "2024-01-01"], "Store ID": ["S001", "S002"],
        "Product ID": ["P0001", "P0001"], "Inventory Level": [10, 70],
        "Units Sold": [5, 6], "Units Ordered": [0, 0], "Demand Forecast": [5, 6],
    })
    app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=120)
    app.session_state["data_manager"] = DataManager(mode, frame)
    app.run()
    app.button(key="advance_day").click().run()
    app.selectbox(key="active_store_id").select("S002").run()
    assert app.session_state["sim_state"]["day_offset"] == 0
    assert app.dataframe[0].value.loc[0, "Current Stock"] == 70
    app.selectbox(key="active_store_id").select("S001").run()
    assert app.session_state["sim_state"]["day_offset"] == 1
    assert app.dataframe[0].value.loc[0, "Current Stock"] == 10
    assert not app.exception


def test_dashboard_clock_and_session_isolation():
    app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=120).run()
    assert not app.exception
    assert len(app.tabs) == 4
    assert len(app.dataframe[0].value) == 20
    assert app.button(key="rewind_day").disabled
    assert app.button(key="rewind_week").disabled
    app.button(key="advance_day").click().run()
    assert app.session_state["sim_state"]["day_offset"] == 1
    app.button(key="fast_forward").click().run()
    assert app.session_state["sim_state"]["day_offset"] == 8
    app.session_state["sim_state"]["in_transit_pos"].append(
        {"po_id": "REPLAY-DELIVERY", "sku_id": "P0001", "order_qty": 50, "arrival_day": 20, "received": False}
    )
    app.run()
    app.selectbox(key="chart_sku").select("P0001")
    next(box for box in app.selectbox if box.label == "Forecast Horizon").select(90)
    app.slider[0].set_value(25).run()
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert {trace["name"] for trace in chart["data"] if "name" in trace} >= {
        "Estimated daily demand", "Illustrative Uncertainty Range (±1 RMSE)", "Projected inventory", "Scheduled PO arrivals",
    }
    app.button(key="fast_forward_30").click().run()
    assert app.session_state["sim_state"]["day_offset"] == 38
    assert app.session_state["sim_state"]["in_transit_pos"][0]["received"]
    assert any("REPLAY-DELIVERY" in toast.value for toast in app.get("toast"))
    app.button(key="rewind_week").click().run()
    assert app.session_state["sim_state"]["day_offset"] == 31
    app.button(key="rewind_day").click().run()
    assert app.session_state["sim_state"]["day_offset"] == 30
    app.session_state["sim_state"]["day_offset"] = 88
    app.run().button(key="fast_forward").click().run()
    assert app.session_state["sim_state"]["day_offset"] == 89
    assert app.button(key="advance_day").disabled
    assert app.button(key="fast_forward").disabled
    assert app.button(key="fast_forward_30").disabled
    app.button(key="reset_replay").click().run()
    assert app.session_state["sim_state"]["day_offset"] == 0
    assert not app.session_state["sim_state"]["history_stack"]
    other = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=120).run()
    assert other.session_state["sim_state"]["day_offset"] == 0
    assert not app.exception and not other.exception


def test_scan_chat_and_demo_alert():
    result = {"summary": "Inventory checked; all drafts require approval.",
              "trace": ["TOOL CALL -> evaluate_stockout_risk", "TOOL RESULT <- CRITICAL"]}
    with patch("backend.agent_orchestrator.run_stockpulse_agent", return_value=result) as agent:
        app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=120).run()
        app.button(key="store_scan").click().run()
        assert agent.call_args.args[0].startswith("Scan SKUs P0001 through P0006")
        assert app.session_state["latest_summary"] == result["summary"]
        assert len(app.session_state["latest_trace"]) == 2
        app.chat_input(key="copilot").set_value("Explain the current stock risk.").run()
        assert agent.call_args.args[0] == "Explain the current stock risk."
    with patch("backend.inventory_tools.send_stockout_email", return_value={"status": "SIMULATED_SENT"}) as send:
        app.button(key="test_alert").click().run()
        send.assert_called_once()
        assert app.session_state["alert_result"]["status"] == "SIMULATED_SENT"
    assert not app.exception


def test_human_approval_and_rejection(tmp_path):
    order = {"po_id": "TEST-FRONTEND", "sku_id": "P0001", "status": "PENDING_APPROVAL",
             "supplier_name": "Test supplier", "order_qty": 30, "total_cost_rm": 100.0,
             "is_express": True, "lead_time_days": 2, "reason": "Stockout prevention", "pdf_path": str(tmp_path / "missing.pdf")}
    app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=120).run()
    app.session_state["sim_state"]["po_queue"].append(order.copy())
    with patch("backend.inventory_tools.detect_shrinkage_anomaly", return_value={"anomaly_detected": True}):
        app.run().button(key="approve_TEST-FRONTEND").click().run()
        assert app.session_state["sim_state"]["po_queue"][0]["status"] == "PENDING_APPROVAL"
    with patch.object(Path, "write_text") as write:
        with patch("backend.inventory_tools.detect_shrinkage_anomaly", return_value={"anomaly_detected": False}):
            app.button(key="approve_TEST-FRONTEND").click().run()
        assert app.session_state["sim_state"]["po_queue"][0]["status"] == "APPROVED"
        assert app.session_state["sim_state"]["po_queue"][0]["dispatch_status"] == "SIMULATED_DISPATCHED"
        assert app.session_state["sim_state"]["in_transit_pos"][0]["arrival_day"] == 2
        log = app.session_state["data_manager"].transaction_log
        assert log.iloc[0]["Action"] == "APPROVED_PO_DISPATCHED"
        assert log.iloc[0]["Source"] == "HUMAN_MANAGER"
        write.assert_called_once()
        app.session_state["sim_state"]["po_queue"].append(dict(order, po_id="TEST-REJECT"))
        app.run().button(key="reject_TEST-REJECT").click().run()
        assert app.session_state["sim_state"]["po_queue"][1]["status"] == "REJECTED"
    assert not app.exception
