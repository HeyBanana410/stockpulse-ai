"""StockPulse AI competition dashboard with session-isolated replay state."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import RLock

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SECRET_ENV_KEYS = (
    "GEMINI_API_KEY",
    "DEMO_RECIPIENT_EMAIL",
    "SMTP_SENDER_EMAIL",
    "SMTP_APP_PASSWORD",
)


def load_streamlit_secrets():
    """Load configured Streamlit secrets when the project has no .env file."""
    if (PROJECT_ROOT / ".env").exists():
        return
    try:
        secrets = st.secrets
        for key in SECRET_ENV_KEYS:
            value = secrets.get(key)
            if value is not None:
                os.environ.setdefault(key, str(value))
    except Exception:
        # Streamlit raises when no secrets file or deployed secrets are configured.
        return


load_streamlit_secrets()

from backend import inventory_tools as inventory
from backend.agent_orchestrator import run_stockpulse_agent

ROOT = Path(__file__).resolve().parents[1]
SCAN_PROMPT = "Scan SKUs P0001 through P0006 for stockout risk and shrinkage anomalies. Draft POs for items below ROP or in CRITICAL status, and send email alerts for CRITICAL SKUs."
PAGE_TITLE = "StockPulse AI: Autonomous Inventory & Procurement Agent"
st.set_page_config(page_title=PAGE_TITLE, layout="wide")


@st.cache_resource
def simulation_lock():
    """Serialize access to the backend's process-global simulation binding."""
    return RLock()


@contextmanager
def bound_simulation():
    """Use this browser session's state for every backend tool invocation."""
    if "sim_state" not in st.session_state:
        st.session_state.sim_state = {"day_offset": 0, "po_queue": [],
                                      "anomaly_tickets": [], "forced_anomalies": set()}
    with simulation_lock():
        previous = inventory.SIM_STATE
        inventory.SIM_STATE = st.session_state.sim_state
        try:
            yield inventory.SIM_STATE
        finally:
            inventory.SIM_STATE = previous


def execute_agent(prompt):
    """Store the latest result and conversation with actionable error details."""
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    try:
        with st.spinner("The agent is checking inventory and procurement options..."):
            result = run_stockpulse_agent(prompt)
        st.session_state.latest_summary = result.get("summary", "")
        st.session_state.latest_trace = result.get("trace", [])
        st.session_state.agent_error = ""
        st.session_state.chat_history.append({"role": "assistant", "content": result.get("summary", "")})
    except Exception as exc:
        st.session_state.agent_error = (
            "The agent request could not complete. Check GEMINI_API_KEY in the root .env "
            "or Streamlit secrets and network access. Completed tool actions, if any, "
            f"remain in the queue. Error: {exc}"
        )
        st.session_state.latest_trace = []
    st.rerun()


def record_decision(po, approve):
    """Record a human decision; dispatch is simulated and never contacts a supplier."""
    if po["status"] != "PENDING_APPROVAL":
        return
    if approve:
        anomaly = inventory.detect_shrinkage_anomaly(po["sku_id"])
        open_audit = any(t["sku_id"] == po["sku_id"] and t["status"] == "OPEN_AUDIT_REQUIRED"
                         for t in inventory.SIM_STATE["anomaly_tickets"])
        if anomaly["anomaly_detected"] or open_audit:
            st.session_state.queue_notice = "Approval blocked: this SKU requires a shrinkage audit."
            return
    decision = {"po_id": po["po_id"], "status": "APPROVED" if approve else "REJECTED",
                "dispatch_status": "SIMULATED_DISPATCHED" if approve else "NOT_DISPATCHED",
                "decided_at": datetime.now(timezone.utc).isoformat(), "decision_source": "HUMAN_UI"}
    output = ROOT / "outputs/pos"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{po['po_id']}_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    po.update(decision)
    st.session_state.queue_notice = "Human approval recorded; dispatch simulated." if approve else "Purchase order rejected."


def report_metrics():
    try:
        metrics = json.loads((ROOT / "ml/metrics_report.json").read_text(encoding="utf-8"))
        backtest = json.loads((ROOT / "ml/backtest_summary.json").read_text(encoding="utf-8"))
        cards = st.columns(3)
        reduction = backtest["stockout_sku_days_reduction_percent"]
        cards[0].metric("Stockout SKU-days reduction", f"{reduction:.2f}%" if reduction is not None else "N/A")
        cards[1].metric("Express switches", backtest["express_switch_count"])
        cards[2].metric("Backtest SKU-days", backtest["simulated_sku_days"])
        columns = st.columns(4)
        for index, model in enumerate(["LightGBM", "RandomForest"]):
            values = metrics["models"][model]
            label = "LightGBM" if index == 0 else "Random Forest"
            columns[index * 2].metric(f"{label} RMSE", f"{values['RMSE']:.2f}")
            mape = values["MAPE_percent"]
            columns[index * 2 + 1].metric(f"{label} MAPE", f"{mape:.2f}%" if mape is not None else "N/A")
        st.caption(f"Held-out evaluation: {backtest['window_start']} to {backtest['window_end']}. MAPE excludes zero-demand observations. Backtest assumes calendar-day arrivals and does not model expiry or procurement costs.")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Benchmark reports are missing or invalid. Run the ML pipeline to refresh them.")


def main():
    with bound_simulation() as SIM_STATE:
        for key, default in {"latest_summary": "No agent scan has run yet.", "latest_trace": [],
                             "chat_history": [], "agent_error": "", "queue_notice": ""}.items():
            st.session_state.setdefault(key, default)
        st.title(PAGE_TITLE)
        st.caption("Store S001 | 20 SKUs | Kaggle replay | Human approval required for every purchase order")
        dates = sorted(inventory.TEST_DATA["Date"].unique())
        current_date = pd.Timestamp(dates[SIM_STATE["day_offset"]])

        with st.sidebar:
            st.header("Kaggle Replay Clock")
            clock = st.empty()
            actions = st.columns(2)
            if actions[0].button("Advance +1 Day", key="advance_day", disabled=SIM_STATE["day_offset"] >= 29):
                SIM_STATE["day_offset"] = min(SIM_STATE["day_offset"] + 1, 29)
                st.rerun()
            if actions[1].button("Fast-Forward +5d", key="fast_forward", disabled=SIM_STATE["day_offset"] >= 29):
                SIM_STATE["day_offset"] = min(SIM_STATE["day_offset"] + 5, 29)
                st.rerun()
            clock.metric("Replay progress", f"Day {SIM_STATE['day_offset'] + 1} / 30")
            st.caption(current_date.strftime("%d %B %Y"))
            if st.button("Run Autonomous Store Scan", type="primary", key="store_scan"):
                execute_agent(SCAN_PROMPT)
            st.divider()
            st.subheader("Live Agent Reasoning Trace")
            st.caption("Tool calls and results from the latest request.")
            if not st.session_state.latest_trace:
                st.info("Run a scan or ask the copilot to see tool activity.")
            for item in st.session_state.latest_trace:
                st.code(item, language="text")

        if st.session_state.agent_error:
            st.error(st.session_state.agent_error)
        risks = pd.DataFrame([inventory.evaluate_stockout_risk(sku) for sku in sorted(inventory.SUPPLIERS.index)])
        tabs = st.tabs(["1. Inventory Health Monitor", "2. Forecast & Backtest Studio",
                        "3. PO Approval Queue (HITL)", "4. Alert Center & AI Copilot"])

        with tabs[0]:
            counts = st.columns(3)
            for card, status in zip(counts, ["CRITICAL", "WARNING", "HEALTHY"]):
                card.metric(status, int(risks["risk_status"].eq(status).sum()))
            palette = {"CRITICAL": "background-color: #fee2e2; color: #991b1b; font-weight: bold",
                       "WARNING": "background-color: #fef3c7; color: #92400e; font-weight: bold",
                       "HEALTHY": "background-color: #dcfce7; color: #166534; font-weight: bold"}
            display = risks[["sku_id", "risk_status", "stock", "predicted_daily", "safety_stock", "dynamic_rop",
                             "days_until_stockout", "primary_lead_time"]]
            st.dataframe(display.style.map(lambda value: palette.get(value, ""), subset=["risk_status"]).format(
                {key: "{:.2f}" for key in ["stock", "predicted_daily", "safety_stock", "dynamic_rop", "days_until_stockout"]}, na_rep="No predicted depletion"), hide_index=True, width="stretch")
            st.caption("Inventory follows the recorded Kaggle snapshots. Approvals do not alter historical stock.")
            st.subheader("Open Shrinkage Audit Tickets")
            tickets = [ticket for ticket in SIM_STATE["anomaly_tickets"] if ticket["status"] == "OPEN_AUDIT_REQUIRED"]
            if tickets:
                st.dataframe(pd.DataFrame(tickets), hide_index=True, width="stretch")
            else:
                st.info("No open audit tickets. The agent checks shrinkage during a scan.")

        with tabs[1]:
            report_metrics()
            st.divider()
            sku = st.selectbox("Select SKU", sorted(inventory.SUPPLIERS.index), key="chart_sku")
            history = inventory.DATA.loc[(inventory.DATA["Product ID"] == sku) &
                                         (inventory.DATA["Date"] <= current_date)].sort_values("Date").tail(60)
            chart = go.Figure()
            chart.add_trace(go.Scatter(x=history["Date"], y=history["Units Sold"], name="Units Sold", mode="lines", line=dict(color="#2563eb")))
            chart.add_trace(go.Scatter(x=history["Date"], y=history["Inventory Level"], name="Inventory Level", mode="lines", line=dict(color="#059669")))
            chart.update_layout(title=f"{sku}: Last 60 Replay Days", xaxis_title="Date", yaxis_title="Units",
                                hovermode="x unified", legend=dict(orientation="h"), height=440)
            st.plotly_chart(chart, width="stretch")

        with tabs[2]:
            st.caption("Only a human can approve or reject a draft. Dispatch is simulated; no supplier transport is configured. Draft PDFs retain their original PENDING_APPROVAL status; human decisions are stored separately.")
            if st.session_state.queue_notice:
                st.info(st.session_state.queue_notice)
            if not SIM_STATE["po_queue"]:
                st.info("The approval queue is empty. Run an autonomous scan to draft purchase orders.")
            for po in SIM_STATE["po_queue"]:
                with st.expander(f"{po['sku_id']} | {po['po_id']} | {po['status']}", expanded=po["status"] == "PENDING_APPROVAL"):
                    columns = st.columns(4)
                    columns[0].metric("Supplier", po["supplier_name"])
                    columns[1].metric("Shipping mode", "EXPRESS" if po["is_express"] else "STANDARD")
                    columns[2].metric("Quantity", po["order_qty"])
                    columns[3].metric("Total cost (RM)", f"{po['total_cost_rm']:,.2f}")
                    st.write("AI justification:", po["reason"])
                    st.write("Status:", po["status"])
                    if "dispatch_status" in po:
                        st.write("Dispatch:", po["dispatch_status"])
                    buttons = st.columns(3)
                    for col, label, approve in [(buttons[0], "Approve & Dispatch PO", True), (buttons[1], "Reject PO", False)]:
                        if col.button(label, key=f"{'approve' if approve else 'reject'}_{po['po_id']}", disabled=po["status"] != "PENDING_APPROVAL"):
                            try:
                                record_decision(po, approve)
                            except OSError:
                                st.session_state.queue_notice = "The decision could not be saved. Please retry."
                            st.rerun()
                    pdf = Path(po.get("pdf_path", ""))
                    if pdf.is_file():
                        buttons[2].download_button("Download PO PDF", data=pdf.read_bytes(), file_name=f"{po['po_id']}.pdf",
                                                   mime="application/pdf", key=f"pdf_{po['po_id']}")
                    else:
                        buttons[2].button("Download PO PDF", disabled=True, key=f"missing_pdf_{po['po_id']}")
                        st.warning("The PDF file is unavailable.")

        with tabs[3]:
            if st.button("Send Test Stockout Alert Now (Live Stage Demo Trigger)", key="test_alert"):
                critical = risks.loc[risks["risk_status"] == "CRITICAL", "sku_id"].tolist()
                if critical:
                    sku = critical[0]
                    st.session_state.alert_result = inventory.send_stockout_email(
                        sku, f"StockPulse AI stage demo: {sku} stockout alert",
                        f"Live stage demo: {sku} is CRITICAL on replay day {SIM_STATE['day_offset'] + 1}. Please review inventory and any pending purchase order.")
                else:
                    st.session_state.alert_result = {"status": "SKIPPED_NOT_CRITICAL"}
            if "alert_result" in st.session_state:
                result = st.session_state.alert_result
                st.write("Latest alert status:", result["status"])
                if result.get("error"):
                    st.error(result["error"])
            st.caption("Alerts go only to DEMO_RECIPIENT_EMAIL. Missing SMTP credentials produce SIMULATED_SENT. A SKU receives at most one alert per replay day in this process.")
            st.subheader("Agent Executive Summary")
            st.write(st.session_state.latest_summary)
            st.subheader("Ask the AI Copilot")
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.write(message["content"])
            prompt = st.chat_input("Ask about stockout risk, forecasts, anomalies, or procurement", key="copilot")
            if prompt:
                execute_agent(prompt)


if __name__ == "__main__":
    main()
