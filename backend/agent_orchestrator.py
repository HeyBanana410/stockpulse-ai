"""Gemini automatic function calling for approval-gated inventory decisions."""
import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
SECRET_ENV_KEYS = (
    "GEMINI_API_KEY",
    "DEMO_RECIPIENT_EMAIL",
    "SMTP_SENDER_EMAIL",
    "SMTP_APP_PASSWORD",
)


def load_streamlit_secrets():
    """Load configured Streamlit secrets when the project has no .env file."""
    if ENV_FILE.exists():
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
load_dotenv(ENV_FILE, override=False)

from backend.inventory_tools import (active_data_manager, forecast_sku_demand, evaluate_stockout_risk,
                                     detect_shrinkage_anomaly, draft_purchase_order, send_stockout_email,
                                     update_inventory_record)

MODEL_ID = "gemini-3.8-flash"
FALLBACK_MODEL_ID = "gemini-3-flash-preview"
# Illustrative rates used only for the demo estimator; update to the active Gemini price sheet as needed.
TOKEN_PRICE_USD_PER_MILLION = {"input": 0.10, "output": 0.40}
USD_TO_MYR_ASSUMPTION = 4.50
TOOLS = [forecast_sku_demand, evaluate_stockout_risk, detect_shrinkage_anomaly,
         draft_purchase_order, send_stockout_email, update_inventory_record]
SYSTEM_INSTRUCTION = """You are StockPulse AI, an inventory agent for the active dataset.
All outputs and tool arguments must be in English. Never expose secrets.
Always query the latest synced dataset with evaluate_stockout_risk before making inventory decisions.
Use the SKU IDs provided in the request or active dataset.
When the manager explicitly asks to record a stock change, call update_inventory_record.
For example, log 50 restocked units using RESTOCK_RECEIVED and 50. Set an audited
count of 30 using SET_STOCK and 30. Use negative deltas for sales and shrinkage.
Make one update per explicitly requested adjustment. Ask for any missing SKU, count,
or action before writing. Report the result, and do not start a procurement scan
for a stock edit unless requested. Never change stock on your own.
Follow this workflow for procurement requests:
1. Check risk and forecast using evaluate_stockout_risk and forecast_sku_demand.
2. Check shrinkage using detect_shrinkage_anomaly. If anomaly_detected is true,
   halt purchase order creation and report OPEN_AUDIT_REQUIRED. You may still
   send the required CRITICAL alert, clearly stating that the PO was blocked.
3. For replenishment-needed SKUs, switch to the Express Backup Supplier whenever
   days_until_stockout <= primary_lead_time; otherwise use the primary supplier.
   A null days_until_stockout means no predicted depletion, not zero days.
4. Draft a purchase order with draft_purchase_order only for WARNING or CRITICAL
   SKUs without an anomaly. Respect MOQ, use the exact catalog supplier name,
   and set is_express appropriately. Every PO MUST remain PENDING_APPROVAL.
   Never approve, place, fulfill, or claim to have sent an order to a supplier.
5. Send an email alert with send_stockout_email for CRITICAL SKUs only.
   The recipient is locked to DEMO_RECIPIENT_EMAIL and alerts are deduplicated.
Distinguish SENT, SIMULATED_SENT, SKIPPED_DUPLICATE and failed alerts accurately.
Do not invent tool results. Summarize risk, anomaly, supplier, PO status and alert.
"""


def _is_model_not_found(exc: Exception) -> bool:
    """Return whether the Gemini API rejected the requested model with a 404."""
    message = str(exc).upper()
    status = str(getattr(exc, "status", "")).upper()
    code = str(getattr(exc, "code", ""))
    return ("404" in message or code == "404") and "NOT_FOUND" in f"{message} {status}"


def run_inventory_agent(prompt: str) -> dict:
    """Run the inventory workflow and return its English summary and tool trace."""
    if not prompt.strip():
        raise ValueError("An inventory request is required")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY must be configured in .env")
    manager = active_data_manager()
    if manager.mode in {"google_sheets", "public_csv"}:
        manager.sync_now()
    with genai.Client(api_key=key) as client:
        config = types.GenerateContentConfig(
            temperature=0.2, system_instruction=SYSTEM_INSTRUCTION, tools=TOOLS,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=False, maximum_remote_calls=30, ignore_call_history=False))
        used_model = MODEL_ID
        try:
            response = client.models.generate_content(
                model=MODEL_ID, contents=prompt, config=config)
        except Exception as exc:
            if not _is_model_not_found(exc):
                raise
            used_model = FALLBACK_MODEL_ID
            response = client.models.generate_content(
                model=FALLBACK_MODEL_ID, contents=prompt, config=config)
    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    estimated_cost_usd = (input_tokens * TOKEN_PRICE_USD_PER_MILLION["input"] +
                          output_tokens * TOKEN_PRICE_USD_PER_MILLION["output"]) / 1_000_000
    trace = []
    for content in response.automatic_function_calling_history or []:
        for part in content.parts or []:
            if part.function_call:
                call = part.function_call
                trace.append(f"TOOL CALL -> {call.name}({json.dumps(call.args or {}, ensure_ascii=True, default=str)})")
            if part.function_response:
                result = part.function_response
                result_payload = result.response or {}
                if result.name == "update_inventory_record":
                    result_payload = dict(result_payload)
                    result_payload["persistence_status"] = (
                        "[LIVE GOOGLE SHEET UPDATED]" if manager.mode == "google_sheets" and not manager.replay_local
                        else "[SESSION STATE UPDATED — Connect Google Sheet to persist externally]"
                    )
                trace.append(f"TOOL RESULT <- {result.name}: {json.dumps(result_payload, ensure_ascii=True, default=str)}")
    return {"summary": response.text or "", "trace": trace,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                      "total_tokens": input_tokens + output_tokens,
                      "estimated_cost_usd": estimated_cost_usd,
                      "estimated_cost_myr": estimated_cost_usd * USD_TO_MYR_ASSUMPTION,
                      "model": used_model,
                      "pricing_assumption": "Illustrative USD per million tokens: input $0.10, output $0.40; USD/MYR 4.50. Verify against your active Gemini model pricing."}}


# Public dashboard entry point; retain the original name for existing callers.
run_stockpulse_agent = run_inventory_agent
