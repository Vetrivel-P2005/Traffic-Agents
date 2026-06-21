from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from datetime import datetime
import os

def generate_challan(plate: str, violations: list, risk_level: str, risk_reason: str,
                     annotated_image_path: str, output_dir: str = "outputs",
                     offender_history: dict = None) -> dict:
    """
    Tool: generate_challan
    Creates a PDF e-challan with annotated image evidence, violation details,
    risk score, and offender history. Uses ReportLab (free, open-source).
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    challan_id = f"TL{timestamp}"
    out_path = os.path.join(output_dir, f"challan_{plate}_{timestamp}.pdf")

    doc = SimpleDocTemplate(out_path, pagesize=A4,
                            topMargin=15*mm, bottomMargin=15*mm,
                            leftMargin=20*mm, rightMargin=20*mm)
    styles = getSampleStyleSheet()
    elements = []

    # Title
    title_style = ParagraphStyle("title", parent=styles["Heading1"],
                                  fontSize=16, alignment=TA_CENTER, spaceAfter=4)
    sub_style = ParagraphStyle("sub", parent=styles["Normal"],
                                fontSize=10, alignment=TA_CENTER, spaceAfter=10)
    elements.append(Paragraph("TRAFFIC VIOLATION E-CHALLAN", title_style))
    elements.append(Paragraph("TrafficLens AI Enforcement System", sub_style))
    elements.append(Spacer(1, 6*mm))

    # Challan details table
    risk_color = colors.HexColor("#CC0000") if risk_level=="HIGH" else colors.HexColor("#CC7700") if risk_level=="MEDIUM" else colors.HexColor("#007700")
    detail_data = [
        ["Challan ID", challan_id],
        ["Date & Time", datetime.now().strftime("%d %b %Y, %I:%M %p")],
        ["Vehicle Plate", plate],
        ["Risk Level", risk_level],
        ["Prior Violations", str(offender_history.get("total_violations", 0)) if offender_history else "0"],
    ]
    detail_table = Table(detail_data, colWidths=[60*mm, 110*mm])
    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#f0f0f0")),
        ("FONTNAME", (0,0), (-1,-1), "Helvetica"),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 10),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [colors.white, colors.HexColor("#fafafa")]),
        ("TEXTCOLOR", (1,3), (1,3), risk_color),
        ("FONTNAME", (1,3), (1,3), "Helvetica-Bold"),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    elements.append(detail_table)
    elements.append(Spacer(1, 6*mm))

    # Violations
    elements.append(Paragraph("Violations Detected", styles["Heading2"]))
    v_data = [["#", "Violation Type", "Confidence"]]
    for i, v in enumerate(violations, 1):
        v_data.append([str(i), v.get("type","Unknown"), f"{v.get('confidence',0)*100:.0f}%"])
    v_table = Table(v_data, colWidths=[15*mm, 120*mm, 35*mm])
    v_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 10),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#fff5f5")]),
        ("PADDING", (0,0), (-1,-1), 6),
    ]))
    elements.append(v_table)
    elements.append(Spacer(1, 4*mm))

    # Risk reason
    elements.append(Paragraph(f"<b>Risk Assessment:</b> {risk_reason}", styles["Normal"]))
    elements.append(Spacer(1, 6*mm))

    # Annotated image evidence
    if annotated_image_path and os.path.exists(annotated_image_path):
        elements.append(Paragraph("Photographic Evidence", styles["Heading2"]))
        img = RLImage(annotated_image_path, width=160*mm, height=90*mm)
        elements.append(img)
        elements.append(Spacer(1, 4*mm))

    elements.append(Paragraph(
        "This challan was generated automatically by TrafficLens AI. "
        "Evidence is admissible under the Motor Vehicles Act.",
        ParagraphStyle("footer", parent=styles["Normal"], fontSize=8,
                       textColor=colors.HexColor("#888888"), alignment=TA_CENTER)
    ))

    doc.build(elements)
    return {
        "success": True,
        "challan_id": challan_id,
        "challan_path": out_path,
        "message": f"E-challan generated: {challan_id} → {out_path}"
    }
