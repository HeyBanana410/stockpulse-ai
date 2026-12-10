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
from backend.data_manager import DataManager, STOCK_ACTIONS, get_session_data_manager
from backend.agent_orchestrator import run_stockpulse_agent

ROOT = Path(__file__).resolve().parents[1]
SCAN_PROMPT = "Scan SKUs P0001 through P0006 for stockout risk and shrinkage anomalies. Draft POs for items below ROP or in CRITICAL status, and send email alerts for CRITICAL SKUs."
PAGE_TITLE = "StockPulse AI: Autonomous Inventory & Procurement Agent"
DATA_SOURCES = ("Built-in Kaggle S001 (90-Day)", "Upload Custom CSV/Excel", "Link Google Sheet URL")
st.set_page_config(page_title=PAGE_TITLE, layout="wide")


def inject_theme():
    st.markdown("""
    <style>
    .block-container {padding-top:1.5rem; padding-bottom:2.5rem; max-width:1600px}
    [data-testid="stHeader"] {background:transparent}
    [data-testid="stFooter"] {visibility:hidden}
    [data-testid="stSidebar"] {background:#0B1120; border-right:1px solid #1E293B}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div:has(> .sidebar-card-anchor) {background:#111827;border:1px solid #1E293B;border-radius:12px;padding:16px}
    .eyebrow {display:inline-block;color:#99F6E4;background:rgba(20,184,166,.10);border:1px solid rgba(20,184,166,.3);padding:6px 12px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;margin-bottom:12px}
    .hero {display:flex;justify-content:space-between;align-items:center;gap:24px;margin:4px 0 18px}
    .hero h1 {font-size:clamp(26px,3vw,38px);letter-spacing:-.04em;margin:0}
    .live-pill {white-space:nowrap;border:1px solid #14532D;background:#052E24;color:#86EFAC;border-radius:999px;padding:9px 14px;font-size:13px;font-weight:700}
    .sandbox-pill {white-space:nowrap;border:1px solid #1D4ED8;background:#172554;color:#BFDBFE;border-radius:999px;padding:9px 14px;font-size:13px;font-weight:700}
    .section-label {color:#94A3B8;font-size:11px;font-weight:800;letter-spacing:.12em;text-transform:uppercase;margin:0 0 12px}
    .kpi-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:10px 0 20px}
    .kpi-card {border:1px solid;border-radius:14px;padding:18px 20px;min-height:122px;box-shadow:0 10px 30px rgba(0,0,0,.12)}
    .kpi-card .label {font-size:11px;letter-spacing:.12em;font-weight:800;opacity:.85}
    .kpi-card .value {font-size:36px;font-weight:800;line-height:1.2;margin:7px 0 10px}
    .kpi-card .badge {display:inline-flex;border-radius:999px;padding:5px 9px;background:rgba(0,0,0,.22);font-size:11px;font-weight:700}
    .kpi-critical {background:linear-gradient(135deg,#2A121C,#1D111A);border-color:#F43F5E;color:#FDA4AF}
    .kpi-warning {background:linear-gradient(135deg,#271F11,#1C1912);border-color:#F59E0B;color:#FCD34D}
    .kpi-healthy {background:linear-gradient(135deg,#0F2922,#0D1F1B);border-color:#10B981;color:#6EE7B7}
    .metric-panel,.content-panel {background:#111827;border:1px solid #1E293B;border-radius:12px;padding:16px}
    [data-testid="stSidebar"] button[kind="primary"] {background:linear-gradient(110deg,#E11D48,#FB7185);border:0;color:white;box-shadow:0 0 18px rgba(225,29,72,.22)}
    [data-testid="stSidebar"] button[kind="primary"]:hover {box-shadow:0 0 24px rgba(225,29,72,.48);border:0;color:white}
    button[kind="primary"] {background:linear-gradient(110deg,#0D9488,#14B8A6);border:0;color:#F8FAFC}
    button[kind="primary"]:hover {box-shadow:0 0 20px rgba(20,184,166,.3);border:0;color:white}
    .terminal {background:#090D16;border:1px solid #1E293B;border-radius:10px;padding:12px 14px;color:#CBD5E1;font:12px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap}
    .terminal .tool {color:#67E8F9}.terminal .reason {color:#FBBF24}
    [data-testid="stDataFrame"] {border:1px solid #1E293B;border-radius:10px;overflow:hidden}
    @media(max-width:800px){.hero{align-items:flex-start;flex-direction:column}.kpi-grid{grid-template-columns:1fr}}
    </style>
    """, unsafe_allow_html=True)


def kpi_cards(items):
    cards = "".join(f'<div class="kpi-card {kind}"><div class="label">{label}</div><div class="value">{value}</div><span class="badge">{badge}</span></div>' for kind, label, value, badge in items)
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def style_chart(chart):
    chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.6)",
                        colorway=["#14B8A6", "#F59E0B", "#F43F5E", "#38BDF8", "#A78BFA"],
                        font=dict(color="#CBD5E1"), margin=dict(l=10,r=10,t=30,b=10))
    return chart


@st.cache_resource
def simulation_lock():
    """Serialize access to the backend's process-global simulation binding."""
    return RLock()


@contextmanager
def bound_simulation():
    """Use this browser session's state for every backend tool invocation."""
    if "sim_state" not in st.session_state:
        st.session_state.sim_state = {"day_offset": 0, "po_queue": [], "in_transit_pos": [],
                                      "anomaly_tickets": [], "forced_anomalies": set(), "history_stack": []}
    with simulation_lock():
        previous = inventory.SIM_STATE
        inventory.SIM_STATE = st.session_state.sim_state
        inventory.SIM_STATE["data_manager"] = get_session_data_manager()
        try:
            inventory.active_data_manager()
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
        st.session_state.latest_usage = result.get("usage")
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
        delivery = {"po_id": po["po_id"], "sku_id": po["sku_id"], "order_qty": po["order_qty"],
                    "arrival_day": inventory.SIM_STATE["day_offset"] + int(po["lead_time_days"]),
                    "received": False}
    decision = {"po_id": po["po_id"], "status": "APPROVED" if approve else "REJECTED",
                "dispatch_status": "SIMULATED_DISPATCHED" if approve else "NOT_DISPATCHED",
                "decided_at": datetime.now(timezone.utc).isoformat(), "decision_source": "HUMAN_UI"}
    if approve:
        inventory.record_po_dispatch(po, delivery["arrival_day"])
        inventory.SIM_STATE.setdefault("in_transit_pos", []).append(delivery)
        decision["arrival_day"] = delivery["arrival_day"]
    po.update(decision)
    output = ROOT / "outputs/pos"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{po['po_id']}_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    st.session_state.queue_notice = "Human approval recorded; dispatch simulated." if approve else "Purchase order rejected."


def report_metrics():
    try:
        metrics = json.loads((ROOT / "ml/metrics_report.json").read_text(encoding="utf-8"))
        backtest = json.loads((ROOT / "ml/backtest_summary.json").read_text(encoding="utf-8"))
        reduction = backtest["stockout_sku_days_reduction_percent"]
        with st.container(border=True):
            st.markdown('<p class="section-label">Backtest Benchmarks</p>', unsafe_allow_html=True)
            cards = st.columns(3)
            cards[0].metric("Stockout SKU-days reduction", f"{reduction:.2f}%" if reduction is not None else "N/A")
            cards[1].metric("Express switches", backtest["express_switch_count"])
            cards[2].metric("Backtest SKU-days", backtest["simulated_sku_days"])
        baseline, dynamic = st.columns(2)
        baseline.metric("Static policy stockout SKU-days", backtest["strategies"]["Strategy A"]["stockout_sku_days"])
        dynamic.metric("StockPulse AI stockout SKU-days", backtest["strategies"]["Strategy B"]["stockout_sku_days"])
        st.markdown("#### Forecast model and baseline comparison")
        comparison = pd.DataFrame(metrics["models"]).T.rename_axis("Model").reset_index()
        st.dataframe(comparison.style.format({"RMSE":"{:.2f}", "MAE":"{:.2f}", "WAPE_percent":"{:.2f}%", "MASE":"{:.3f}"}), hide_index=True, width="stretch")
        st.caption("Lower is better. MASE is scaled by the training set's per-SKU 1-day lag MAE; MASE below 1 beats that naive scale.")
        for baseline_name, deltas in metrics.get("baseline_comparison", {}).items():
            mae_delta = deltas.get("LightGBM_MAE_reduction_percent")
            st.write(f"LightGBM MAE reduction vs {baseline_name}: **{mae_delta:+.2f}%**" if mae_delta is not None else f"LightGBM comparison vs {baseline_name}: unavailable")
        cautions = metrics.get("high_variance_or_intermittent_skus", [])
        if cautions:
            st.warning("Elevated error remains for high-variance or intermittent SKUs; review forecasts before ordering: " + ", ".join(f"{item['sku_id']} (WAPE {item['WAPE_percent']:.1f}%{', intermittent' if item['zero_demand_share_percent'] >= 10 else ''})" for item in cautions))
        economics = backtest.get("economics", {})
        st.markdown("#### 90-Day Simulated Holdout Result (Single Store S001, 20 SKUs)")
        if economics:
            eco = st.columns(3)
            eco[0].metric("Strategy A procurement spend", f"RM {economics['strategy_a_total_procurement_spend_rm']:,.2f}")
            eco[1].metric("Strategy B procurement spend", f"RM {economics['strategy_b_total_procurement_spend_rm']:,.2f}")
            eco[2].metric("Incremental Strategy B cost", f"RM {economics['incremental_procurement_cost_strategy_b_over_a_rm']:,.2f}")
            st.write(f"Estimated gross margin preserved: **RM {economics['estimated_gross_margin_preserved_from_prevented_lost_sales_rm']:,.2f}** · Net simulated economic benefit: **RM {economics['net_simulated_economic_benefit_rm']:,.2f}**")
        st.caption(f"Held-out evaluation: {backtest['window_start']} to {backtest['window_end']}. Assumptions: wholesale = 60% of Price, express surcharge = 15% of wholesale, RM 15/order. Limitations: expiry, warehouse holding cost, and shelf capacity are not modeled.")
        return metrics["models"]["LightGBM"]["RMSE"]
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Benchmark reports are missing or invalid. Run the ML pipeline to refresh them.")


def sync_data_controls(manager):
    st.header("Live Data Source & Sync")
    selected = 0 if manager.mode == "kaggle" else 1 if manager.mode == "upload" else 2
    source = st.selectbox("Data source", DATA_SOURCES, index=selected)
    uploaded = sheet_url = public_csv = None
    if source == DATA_SOURCES[1]:
        uploaded = st.file_uploader("Inventory file", type=["csv", "xlsx"])
    elif source == DATA_SOURCES[2]:
        sheet_url = st.text_input("Google Sheet URL or ID", value=manager.sheet_url or "").strip()
        public_csv = st.text_input("Optional public CSV export URL", value=manager.public_csv_url or "").strip()
    if st.button("Sync Live Data Now", key="sync_live_data"):
        try:
            replacement = None
            if source == DATA_SOURCES[0]:
                if manager.mode == "kaggle":
                    manager.refresh_builtin()
                else:
                    replacement = DataManager()
            elif source == DATA_SOURCES[1]:
                if uploaded is None:
                    raise ValueError("Choose a CSV or Excel file to sync.")
                replacement = DataManager.from_upload(uploaded)
            elif (manager.mode in {"google_sheets", "public_csv"} and not manager.replay_local
                  and (manager.sheet_url or "") == sheet_url and (manager.public_csv_url or "") == public_csv):
                manager.sync_now()
            else:
                replacement = DataManager()
                replacement.sync_now(sheet_url=sheet_url, public_csv_url=public_csv)
            if replacement is not None:
                st.session_state.data_manager = replacement
                st.session_state.pop("sim_state", None)
                st.session_state.pop("store_replays", None)
                st.session_state.pop("active_store_id", None)
        except Exception as exc:
            st.error(f"Sync failed. {exc}")
        else:
            st.session_state.sync_notice = "Inventory data synced."
            st.rerun()
    if notice := st.session_state.pop("sync_notice", None):
        st.toast(notice)
    store_ids = manager.store_ids
    if len(store_ids) > 1:
        store_id = st.selectbox("Store ID", store_ids, index=store_ids.index(manager.store_id), key="active_store_id")
        if store_id != manager.store_id:
            replays = st.session_state.setdefault("store_replays", {})
            replays[manager.store_id] = st.session_state.pop("sim_state")
            if store_id in replays:
                replay = replays.pop(store_id)
                st.session_state.sim_state = replay
                st.session_state.data_manager = replay["data_manager"]
            else:
                st.session_state.data_manager = manager.for_store(store_id)
            st.session_state.queue_notice = ""
            st.session_state.pop("alert_result", None)
            st.rerun()
    st.caption(f"Active source: {DATA_SOURCES[selected]}")
    st.caption(f"Last Synced: {manager.last_synced_at}")
    if manager.replay_local:
        st.caption("Time travel is local to this session. Sync Live Data Now to start a fresh replay from the sheet.")


def replay_clock(state, dates):
    st.header("Kaggle Replay Clock")
    for notice in st.session_state.pop("delivery_notices", []):
        st.toast(notice)
    if error := st.session_state.pop("replay_error", None):
        st.error(error)
    final_day = len(dates) - 1
    st.metric("Replay progress", f"Day {state['day_offset'] + 1} / {len(dates)}")
    st.caption(pd.Timestamp(dates[state["day_offset"]]).strftime("%d %B %Y"))
    for rewind_label, rewind_key, forward_label, forward_key, days in (
        ("Rewind -1d", "rewind_day", "Advance +1d", "advance_day", 1),
        ("Rewind -7d", "rewind_week", "Fast-Forward +7d", "fast_forward", 7),
        ("Reset Day 1", "reset_replay", "Fast-Forward +30d", "fast_forward_30", 30),
    ):
        left, right = st.columns(2)
        if left.button(rewind_label, key=rewind_key,
                       disabled=state["day_offset"] == 0 and rewind_key != "reset_replay", width="stretch"):
            if rewind_key == "reset_replay":
                inventory.reset_simulation_to_day_1()
            else:
                inventory.rewind_simulation_days(days)
            st.session_state.queue_notice = ""
            st.session_state.pop("alert_result", None)
            st.rerun()
        if right.button(forward_label, key=forward_key, disabled=state["day_offset"] >= final_day, width="stretch"):
            pending = [po for po in state["in_transit_pos"] if not po.get("received")]
            try:
                inventory.advance_simulation_days(days)
            except Exception as exc:
                st.session_state.replay_error = f"Could not receive a scheduled delivery. {exc}"
            st.session_state.delivery_notices = [
                f"{po['sku_id']} received {po['order_qty']:,} units on day {po['arrival_day'] + 1} ({po['po_id']})."
                for po in pending if po.get("received")
            ]
            st.rerun()


def future_estimation(skus, history_data, state, demand_rmse):
    st.subheader("Future Demand & Inventory Estimation")
    controls = st.columns(3)
    sku = controls[0].selectbox("Select SKU", skus, key="chart_sku")
    horizon = controls[1].selectbox("Forecast Horizon", (14, 30, 60, 90), format_func=lambda days: f"{days} Days")
    uplift = controls[2].slider("Expected Promotion / Demand Uplift (%)", -20, 50, 0, format="%d%%")

    forecast = pd.DataFrame(inventory.forecast_sku_demand(sku, horizon)["daily_forecast"])
    forecast["date"] = pd.to_datetime(forecast["date"])
    start = forecast["date"].iloc[0]
    history = history_data.loc[(history_data["Product ID"] == sku) & (history_data["Date"] < start)].tail(90)
    multiplier = 1 + uplift / 100
    demand = forecast["predicted_units"] * multiplier
    # Approximate daily prediction uncertainty using the held-out one-day error.
    uncertainty = demand_rmse if demand_rmse is not None else history["Units Sold"].std(ddof=0)
    margin = (0 if pd.isna(uncertainty) else uncertainty) * multiplier
    opening_stock = stock = inventory.current_inventory(sku)
    deliveries = {}
    for po in state["in_transit_pos"]:
        if po["sku_id"] == sku and not po["received"]:
            days_until_arrival = po["arrival_day"] - state["day_offset"]
            if 0 <= days_until_arrival < horizon:
                deliveries.setdefault(days_until_arrival, []).append(po)

    dates, inventory_levels, receipt_dates, receipt_levels, receipt_labels = [start], [stock], [], [], []
    first_stockout = None
    for day, (date, estimated_units) in enumerate(zip(forecast["date"], demand)):
        arrivals = deliveries.get(day, [])
        if arrivals:
            dates.extend((date, date))
            inventory_levels.append(stock)
            stock += sum(po["order_qty"] for po in arrivals)
            inventory_levels.append(stock)
            receipt_dates.append(date)
            receipt_levels.append(stock)
            receipt_labels.append("<br>".join(f"{po['po_id']} · +{po['order_qty']:,} units" for po in arrivals))
        stock = max(stock - estimated_units, 0)
        dates.append(date)
        inventory_levels.append(stock)
        if first_stockout is None and stock == 0 and estimated_units > 0:
            first_stockout = date

    cards = st.columns(3)
    cards[0].metric("Opening stock", f"{opening_stock:,.0f} units")
    cards[1].metric("Estimated demand", f"{demand.sum():,.0f} units")
    cards[2].metric("Projected first stockout", first_stockout.strftime("%d %b %Y") if first_stockout is not None else "None in horizon")
    chart = go.Figure()
    chart.add_scatter(x=history["Date"], y=history["Units Sold"], name="Historical sales", line=dict(color="#38BDF8"))
    chart.add_scatter(x=history["Date"], y=history["Inventory Level"], name="Historical stock", line=dict(color="#14B8A6"))
    chart.add_scatter(x=forecast["date"], y=(demand - margin).clip(lower=0), mode="lines",
                      line=dict(width=0), showlegend=False, hoverinfo="skip")
    chart.add_scatter(x=forecast["date"], y=demand + margin, mode="lines", line=dict(width=0),
                      fill="tonexty", fillcolor="rgba(245, 158, 11, 0.14)", name="Illustrative Uncertainty Range (±1 RMSE)", hoverinfo="skip")
    chart.add_scatter(x=forecast["date"], y=demand, name="Estimated daily demand", line=dict(color="#F59E0B", dash="dash"))
    chart.add_scatter(x=dates, y=inventory_levels, name="Projected inventory", line=dict(color="#14B8A6", width=3))
    if receipt_dates:
        chart.add_scatter(x=receipt_dates, y=receipt_levels, mode="markers", name="Scheduled PO arrivals",
                          marker=dict(symbol="diamond", color="#F59E0B", size=11), text=receipt_labels,
                          hovertemplate="%{text}<extra>Scheduled PO arrivals</extra>")
    if first_stockout is not None:
        chart.add_scatter(x=[first_stockout], y=[0], mode="markers", name="First projected stockout",
                          marker=dict(symbol="x", color="#F43F5E", size=12))
        chart.add_annotation(x=first_stockout, y=0, text=first_stockout.strftime("Stockout %d %b %Y"),
                             showarrow=True, arrowhead=2, ay=-38)
    chart.add_vline(x=start, line_dash="dot", line_color="#8290a3")
    chart.update_layout(xaxis_title="Date", yaxis_title="Units", hovermode="x unified",
                        legend=dict(orientation="h", y=-0.28), height=490)
    style_chart(chart)
    chart.update_yaxes(rangemode="tozero")
    st.plotly_chart(chart, width="stretch")
    st.caption("The projection starts at the selected day's opening stock. Scheduled deliveries arrive before daily demand. "
               "Shaded band: Illustrative Uncertainty Range (±1 RMSE), not a calibrated confidence interval.")
    day14 = float(demand.iloc[:14].sum())
    st.warning(f"Replenishment urgency: this SKU's projected 14-day cumulative demand is {day14:,.0f} units versus {opening_stock:,.0f} units of opening stock. For scale, ~133 units/day implies ~1,864 units over 14 days, far above 162 units of stock. Plan replenishment against lead time.")


def main():
    inject_theme()
    with bound_simulation() as SIM_STATE:
        for key, default in {"latest_summary": "No agent scan has run yet.", "latest_trace": [], "latest_usage": None,
                             "chat_history": [], "agent_error": "", "queue_notice": ""}.items():
            st.session_state.setdefault(key, default)
        manager = inventory.active_data_manager()
        source_label = "Kaggle S001" if manager.mode == "kaggle" else "Google Sheets" if manager.mode == "google_sheets" else "Custom dataset"
        st.markdown('<div class="eyebrow">XMUM AI AGENT INNOVATION COMPETITION 2026 • Administrative Workflow Automation</div>', unsafe_allow_html=True)
        is_live_sheet = manager.mode == "google_sheets" and not manager.replay_local
        mode_text = "● Live Google Sheets Synced" if is_live_sheet else "● Simulation Sandbox Mode (Local Session)"
        mode_style = "live-pill" if is_live_sheet else "sandbox-pill"
        active_skus = inventory.active_history()["Product ID"].nunique()
        active_store_id = manager.store_id or ("S001" if manager.mode == "kaggle" else None)
        store_label = f"Store {active_store_id} ({active_skus} SKUs)" if active_store_id else f"{source_label} ({active_skus} SKUs)"
        st.markdown(f'<div class="hero"><h1>{PAGE_TITLE}</h1><div class="{mode_style}">{mode_text} &nbsp;·&nbsp; {source_label} &nbsp;·&nbsp; {store_label}</div></div>', unsafe_allow_html=True)
        st.caption("Human approval is required for every purchase order.")
        dates = sorted(inventory.TEST_DATA["Date"].unique())
        with st.sidebar:
            with st.container(border=True):
                st.markdown('<p class="section-label">LIVE DATA SOURCE &amp; SYNC</p>', unsafe_allow_html=True)
                sync_data_controls(manager)
            with st.container(border=True):
                st.markdown('<p class="section-label">KAGGLE REPLAY CLOCK</p>', unsafe_allow_html=True)
                replay_clock(SIM_STATE, dates)
            with st.container(border=True):
                st.markdown('<p class="section-label">DEMO CONTROLS</p>', unsafe_allow_html=True)
                scan_after_reset = st.checkbox("Run a pre-populated quick scan after reset", value=True, key="reset_quick_scan")
                if st.button("Reset Demo to Clean State", type="primary", key="reset_demo"):
                    inventory.reset_simulation_to_day_1()
                    st.session_state.latest_summary = "Demo reset to Day 1."
                    st.session_state.latest_trace = []
                    st.session_state.latest_usage = None
                    st.session_state.chat_history = []
                    st.session_state.agent_error = ""
                    st.session_state.queue_notice = ""
                    st.session_state.pop("alert_result", None)
                    if scan_after_reset:
                        execute_agent(SCAN_PROMPT)
                    st.rerun()
            with st.container(border=True):
                st.markdown('<p class="section-label">LIVE AGENT REASONING TRACE</p>', unsafe_allow_html=True)
                st.markdown('<span class="live-pill">● Active Agent</span>', unsafe_allow_html=True)
                if st.button("Run Autonomous Store Scan", type="primary", key="store_scan"):
                    selected_skus = sorted(inventory.active_history()["Product ID"].unique())[:6]
                    prompt = SCAN_PROMPT if manager.mode == "kaggle" else (
                        f"Scan these SKUs for stockout risk and shrinkage: {', '.join(selected_skus)}. "
                        "Follow the procurement workflow for each SKU.")
                    execute_agent(prompt)
                st.caption("Tool calls and results from the latest request.")
                if not st.session_state.latest_trace:
                    st.info("Run a scan or ask the copilot to see tool activity.")
                else:
                    trace = "\n".join(str(item) for item in st.session_state.latest_trace)
                    trace = trace.replace("[TOOL CALL]", '<span class="tool">[TOOL CALL]</span>').replace("[REASONING]", '<span class="reason">[REASONING]</span>')
                    st.markdown(f'<div class="terminal">{trace}</div>', unsafe_allow_html=True)
                if st.session_state.latest_usage:
                    usage = st.session_state.latest_usage
                    st.caption(f"Measured Gemini usage ({usage.get('model','') }): {usage['input_tokens']:,} input + {usage['output_tokens']:,} output = {usage['total_tokens']:,} tokens. Estimated cost: USD ${usage['estimated_cost_usd']:.6f} / MYR RM {usage['estimated_cost_myr']:.6f}. {usage['pricing_assumption']}")

        if st.session_state.agent_error:
            st.error(st.session_state.agent_error)
        history_data = inventory.active_history()
        skus = sorted(history_data["Product ID"].unique())
        risks = pd.DataFrame([inventory.evaluate_stockout_risk(sku) for sku in skus])
        tabs = st.tabs(["1. Inventory Health Monitor", "2. Forecast & Backtest Studio",
                        "3. PO Approval Queue (HITL)", "4. Alert Center & AI Copilot"])

        with tabs[0]:
            kpi_cards([("kpi-critical", "CRITICAL RISK", int(risks["risk_status"].eq("CRITICAL").sum()), "● Needs Immediate Restock"),
                       ("kpi-warning", "WARNING", int(risks["risk_status"].eq("WARNING").sum()), "⚠ Within Safe ROP"),
                       ("kpi-healthy", "HEALTHY", int(risks["risk_status"].eq("HEALTHY").sum()), "✓ Fully Stocked")])
            palette = {"CRITICAL": "background-color: #2A121C; color: #FDA4AF; font-weight: bold",
                       "WARNING": "background-color: #271F11; color: #FCD34D; font-weight: bold",
                       "HEALTHY": "background-color: #0F2922; color: #6EE7B7; font-weight: bold"}
            display = risks[["sku_id", "risk_status", "stock", "predicted_daily", "safety_stock", "dynamic_rop",
                             "days_until_stockout", "primary_lead_time"]]
            display = display.rename(columns={"sku_id":"SKU ID", "risk_status":"Risk Status", "stock":"Current Stock", "predicted_daily":"Pred. Daily Demand", "safety_stock":"Safety Stock", "dynamic_rop":"Dynamic ROP", "days_until_stockout":"Days Until Stockout", "primary_lead_time":"Primary Lead Time"})
            display = display.rename(columns={"Days Until Stockout":"Days Until Stockout (days)", "Primary Lead Time":"Primary Lead Time (days)"})
            formats = {key: "{:.2f}" for key in ["Current Stock", "Pred. Daily Demand", "Safety Stock", "Dynamic ROP"]}
            formats.update({"Days Until Stockout (days)":"{:.1f} days", "Primary Lead Time (days)":"{:.1f} days"})
            st.dataframe(display.style.map(lambda value: palette.get(value, ""), subset=["Risk Status"]).format(
                formats, na_rep="No predicted depletion"), hide_index=True, width="stretch")
            with st.form("inventory_adjustment", clear_on_submit=True):
                sku_id = st.selectbox("SKU to adjust", skus)
                action_type = st.selectbox("Stock action", STOCK_ACTIONS)
                quantity = st.number_input("Quantity (negative for sales or shrinkage)", value=0, step=1)
                note = st.text_input("Audit note")
                update_label = "[LIVE GOOGLE SHEET UPDATED] Save stock adjustment" if is_live_sheet else "[SESSION STATE UPDATED — Connect Google Sheet to persist externally] Save stock adjustment"
                if st.form_submit_button(update_label, disabled=manager.mode == "public_csv"):
                    try:
                        inventory.record_stock_adjustment(sku_id, action_type, quantity, note, source="HUMAN_MANAGER")
                    except Exception as exc:
                        st.error(f"Stock adjustment failed. {exc}")
                    else:
                        st.rerun()
            if not manager.transaction_log.empty:
                st.dataframe(manager.transaction_log, hide_index=True, width="stretch")
            st.subheader("Open Shrinkage Audit Tickets")
            tickets = [ticket for ticket in SIM_STATE["anomaly_tickets"] if ticket["status"] == "OPEN_AUDIT_REQUIRED"]
            if tickets:
                st.dataframe(pd.DataFrame(tickets), hide_index=True, width="stretch")
            else:
                st.info("No open audit tickets. The agent checks shrinkage during a scan.")

        with tabs[1]:
            demand_rmse = report_metrics()
            st.divider()
            future_estimation(skus, history_data, SIM_STATE, demand_rmse)

        with tabs[2]:
            st.markdown('<div class="content-panel">', unsafe_allow_html=True)
            update_status = "[LIVE GOOGLE SHEET UPDATED]" if is_live_sheet else "[SESSION STATE UPDATED — Connect Google Sheet to persist externally]"
            st.caption(f"Only a human can approve or reject a draft. {update_status}. PO dispatch is simulated; no supplier transport is configured. Draft PDFs retain their original PENDING_APPROVAL status; human decisions are stored separately.")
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
                    if "arrival_day" in po:
                        received = any(delivery["po_id"] == po["po_id"] and delivery["received"]
                                       for delivery in SIM_STATE["in_transit_pos"])
                        st.write("Delivery:", f"{'Received' if received else 'Due'} on day {po['arrival_day'] + 1}")
                    buttons = st.columns(3)
                    for col, label, approve in [(buttons[0], "Approve & Dispatch PO", True), (buttons[1], "Reject PO", False)]:
                        if col.button(label, key=f"{'approve' if approve else 'reject'}_{po['po_id']}", disabled=po["status"] != "PENDING_APPROVAL"):
                            try:
                                record_decision(po, approve)
                            except Exception as exc:
                                st.session_state.queue_notice = f"Could not finish saving the decision. {exc}"
                            st.rerun()
                    pdf = Path(po.get("pdf_path", ""))
                    if pdf.is_file():
                        buttons[2].download_button("Download PO PDF", data=pdf.read_bytes(), file_name=f"{po['po_id']}.pdf",
                                                   mime="application/pdf", key=f"pdf_{po['po_id']}")
                    else:
                        buttons[2].button("Download PO PDF", disabled=True, key=f"missing_pdf_{po['po_id']}")
                        st.warning("The PDF file is unavailable.")
            st.markdown('</div>', unsafe_allow_html=True)

        with tabs[3]:
            st.markdown('<div class="content-panel">', unsafe_allow_html=True)
            update_status = "[LIVE GOOGLE SHEET UPDATED]" if is_live_sheet else "[SESSION STATE UPDATED — Connect Google Sheet to persist externally]"
            st.caption(f"Agent stock edits: {update_status}.")
            if st.button("Send Demo Email Alert (Recipient-Locked)", key="test_alert"):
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
                status_text = "[SIMULATED EMAIL LOGGED]" if result["status"] == "SIMULATED_SENT" else result["status"]
                st.write("Latest alert status:", status_text)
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
            st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
