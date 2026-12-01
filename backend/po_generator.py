"""Create approval-gated JSON and A4 purchase order documents."""
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/pos"


def create_po_document(po_data: dict) -> str:
    """Write a JSON record and A4 PDF, always requiring human approval.

    Args:
        po_data: Order fields including po_id, supplier_name, sku_id, order_qty,
            unit_cost_rm, total_cost_rm and reason.

    Returns:
        Absolute path to the generated PDF.
    """
    record = dict(po_data)
    po_id = str(record["po_id"])
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", po_id):
        raise ValueError("PO ID must contain only letters, numbers, underscores or hyphens")
    record["status"] = "PENDING_APPROVAL"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT_DIR / f"{po_id}.pdf"
    json_path = OUTPUT_DIR / f"{po_id}.json"
    if pdf_path.exists() or json_path.exists():
        raise FileExistsError("Purchase order ID already exists")
    payload = json.dumps(record, indent=2, allow_nan=False)
    styles = getSampleStyleSheet()

    def paragraph(value, style="BodyText"):
        return Paragraph(escape(str(value)), styles[style])

    story = [paragraph("StockPulse AI", "Title"), paragraph("PURCHASE ORDER", "Heading1"),
             paragraph("PENDING_APPROVAL - Human approval required", "Heading2"), Spacer(1, 6 * mm)]
    for label, key in [("PO ID", "po_id"), ("Created", "created_at"),
                       ("Simulation date", "simulation_date"), ("Supplier", "supplier_name"),
                       ("Delivery mode", "delivery_mode")]:
        story.append(paragraph(f"{label}: {record.get(key, '')}"))
    story.append(Spacer(1, 8 * mm))
    rows = [[paragraph(v) for v in ["SKU / Item", "Quantity", "Unit (RM)", "Total (RM)"]],
            [paragraph(f"{record.get('sku_id', '')} / {record.get('sku_name', '')}"),
             paragraph(record["order_qty"]), paragraph(f"{record['unit_cost_rm']:.2f}"),
             paragraph(f"{record['total_cost_rm']:.2f}")]]
    table = Table(rows, colWidths=[79 * mm, 25 * mm, 31 * mm, 35 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc9d7")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story += [table, Spacer(1, 8 * mm), paragraph("Order justification", "Heading2"),
              paragraph(record.get("reason", "")), Spacer(1, 10 * mm),
              paragraph("Approval: ____________________    Date: ____________________"),
              paragraph("This draft is not an authorization to purchase or dispatch goods.")]

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.drawString(20 * mm, 12 * mm, "StockPulse AI | PENDING_APPROVAL")
        canvas.drawRightString(190 * mm, 12 * mm, f"Page {doc.page}")

    SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm,
                      topMargin=18 * mm, bottomMargin=22 * mm).build(story, onFirstPage=footer, onLaterPages=footer)
    json_path.write_text(payload + "\n", encoding="utf-8")
    return str(pdf_path)
