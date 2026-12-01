"""Gemini automatic function calling for approval-gated inventory decisions."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from backend.inventory_tools import (forecast_sku_demand, evaluate_stockout_risk,
                                     detect_shrinkage_anomaly, draft_purchase_order, send_stockout_email)

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
TOOLS = [forecast_sku_demand, evaluate_stockout_risk, detect_shrinkage_anomaly,
         draft_purchase_order, send_stockout_email]
SYSTEM_INSTRUCTION = """You are StockPulse AI, an inventory agent for Store S001.
All outputs and tool arguments must be in English. Never expose secrets.
Follow this exact workflow for each requested SKU:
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


def run_inventory_agent(prompt: str) -> dict:
    """Run the inventory workflow and return its English summary and tool trace."""
    if not prompt.strip():
        raise ValueError("An inventory request is required")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY must be configured in .env")
    with genai.Client(api_key=key) as client:
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2, system_instruction=SYSTEM_INSTRUCTION, tools=TOOLS,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=False, maximum_remote_calls=30, ignore_call_history=False)))
    trace = []
    for content in response.automatic_function_calling_history or []:
        for part in content.parts or []:
            if part.function_call:
                call = part.function_call
                trace.append(f"TOOL CALL -> {call.name}({json.dumps(call.args or {}, ensure_ascii=True, default=str)})")
            if part.function_response:
                result = part.function_response
                trace.append(f"TOOL RESULT <- {result.name}: {json.dumps(result.response or {}, ensure_ascii=True, default=str)}")
    return {"summary": response.text or "", "trace": trace}


# Public dashboard entry point; retain the original name for existing callers.
run_stockpulse_agent = run_inventory_agent
