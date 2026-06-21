"""
TrafficLens AI — 6 Agent Tools
All free & open source: YOLOv8, OpenCV, EasyOCR, ReportLab, SQLite
"""

import cv2
import numpy as np
import easyocr
import json
import re
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.lib import colors
from db.database import get_offender_history, log_violation

OUTPUT_DIR = Path(__file__).parent.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Lazy-loaded globals (avoid re-loading models on every call)
_yolo_model = None
_ocr_reader = None

def _get_yolo():
    global _yolo_model
    if _yolo_model is None:
        # YOLOv8n - smallest, fastest, free. Auto-downloads on first run.
        _yolo_model = YOLO("yolov8n.pt")
    return _yolo_model

def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(["en"], gpu=False)
    return _ocr_reader


# ─────────────────────────────────────────────
# TOOL 1 — enhance_image
# ─────────────────────────────────────────────
def enhance_image(image_path: str, mode: str = "auto") -> dict:
    """
    Enhance image quality before detection.
    mode: 'auto' | 'night' | 'fog' | 'blur' | 'normal'
    Returns: { enhanced_path, mode_used, quality_before, quality_after }
    """
    img = cv2.imread(image_path)
    if img is None:
        return {"error": f"Cannot read image: {image_path}"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast   = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Auto-detect condition
    if mode == "auto":
        if brightness < 60:
            mode = "night"
        elif contrast < 30:
            mode = "fog"
        elif blur_score < 80:
            mode = "blur"
        else:
            mode = "normal"

    enhanced = img.copy()

    if mode == "night":
        # CLAHE on L-channel of LAB
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    elif mode == "fog":
        # Simple dehazing via dark channel prior approximation
        enhanced = cv2.detailEnhance(img, sigma_s=10, sigma_r=0.15)
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.3, beta=20)

    elif mode == "blur":
        # Unsharp masking
        gaussian = cv2.GaussianBlur(img, (0, 0), 3)
        enhanced = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)

    elif mode == "normal":
        # Light CLAHE still helps
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    out_path = str(OUTPUT_DIR / f"enhanced_{Path(image_path).stem}.jpg")
    cv2.imwrite(out_path, enhanced)

    gray2 = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    return {
        "enhanced_path": out_path,
        "mode_used": mode,
        "brightness_before": round(brightness, 1),
        "brightness_after": round(float(np.mean(gray2)), 1),
        "condition_detected": mode,
    }


# ─────────────────────────────────────────────
# TOOL 2 — detect_violations
# ─────────────────────────────────────────────
def detect_violations(image_path: str) -> dict:
    """
    Run YOLOv8 on image. Detect vehicles, persons, and infer violations.
    Returns: { violations, annotated_path, detections }
    """
    model = _get_yolo()
    results = model(image_path, conf=0.35, verbose=False)[0]

    img = cv2.imread(image_path)
    detections = []
    violations = []

    persons, motorcycles, cars, bicycles = [], [], [], []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append({"class": cls_name, "confidence": round(conf, 2),
                            "bbox": [x1, y1, x2, y2]})

        if cls_name == "person":
            persons.append((x1, y1, x2, y2, conf))
        elif cls_name in ("motorcycle", "motorbike"):
            motorcycles.append((x1, y1, x2, y2, conf))
        elif cls_name == "car":
            cars.append((x1, y1, x2, y2, conf))
        elif cls_name == "bicycle":
            bicycles.append((x1, y1, x2, y2, conf))

    # ── Violation Rules ──────────────────────

    # Rule 1: Triple riding — 3+ persons overlapping a motorcycle bbox
    for moto in motorcycles:
        mx1, my1, mx2, my2, _ = moto
        riders = [p for p in persons
                  if _overlap(p[:4], moto[:4]) > 0.3]
        if len(riders) >= 3:
            violations.append({
                "type": "Triple riding",
                "confidence": round(min(r[4] for r in riders), 2),
                "bbox": [mx1, my1, mx2, my2],
                "detail": f"{len(riders)} persons on one motorcycle"
            })

    # Rule 2: Helmet non-compliance
    # If a person is on a motorcycle but no "helmet" class detected near head
    # (YOLOv8 base model doesn't have helmet — we use proxy: no head-region object)
    # For demo: flag all motorcycle riders as potential helmet violation
    # (In production: use a fine-tuned helmet detection model from Roboflow)
    for moto in motorcycles:
        riders = [p for p in persons if _overlap(p[:4], moto[:4]) > 0.2]
        if riders:
            violations.append({
                "type": "Helmet non-compliance (suspected)",
                "confidence": 0.72,
                "bbox": list(moto[:4]),
                "detail": "Rider detected — helmet verification required"
            })

    # Rule 3: Illegal parking — car/motorcycle with no motion context
    # Proxy: vehicle detected very close to image edge (parked on roadside)
    h, w = img.shape[:2]
    for car in cars:
        cx1, cy1, cx2, cy2, conf = car
        if cy2 > h * 0.75 and (cx1 < w * 0.1 or cx2 > w * 0.9):
            violations.append({
                "type": "Illegal parking (suspected)",
                "confidence": round(conf * 0.8, 2),
                "bbox": [cx1, cy1, cx2, cy2],
                "detail": "Vehicle at road edge — possible no-parking zone"
            })

    # ── Annotate image ───────────────────────
    color_map = {
        "Triple riding": (0, 0, 220),
        "Helmet non-compliance (suspected)": (0, 140, 255),
        "Illegal parking (suspected)": (0, 200, 100),
    }

    for v in violations:
        x1, y1, x2, y2 = v["bbox"]
        col = color_map.get(v["type"], (220, 50, 50))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        label = f"{v['type']} ({v['confidence']})"
        cv2.rectangle(img, (x1, y1 - 22), (x1 + len(label) * 8, y1), col, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    ann_path = str(OUTPUT_DIR / f"annotated_{Path(image_path).stem}.jpg")
    cv2.imwrite(ann_path, img)

    return {
        "violations": violations,
        "annotated_path": ann_path,
        "detections": detections,
        "violation_count": len(violations),
        "persons_detected": len(persons),
        "vehicles_detected": len(motorcycles) + len(cars),
    }


def _overlap(a, b):
    """IoU between two bboxes [x1,y1,x2,y2]"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area_a + area_b - inter)


# ─────────────────────────────────────────────
# TOOL 3 — ocr_plate
# ─────────────────────────────────────────────
def ocr_plate(image_path: str, bbox: list = None) -> dict:
    """
    Extract license plate text from image or specific bbox region.
    Returns: { plate_text, confidence, raw_results }
    """
    reader = _get_ocr()
    img = cv2.imread(image_path)

    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        # Expand crop slightly
        pad = 20
        x1, y1 = max(0, x1-pad), max(0, y1-pad)
        x2, y2 = min(img.shape[1], x2+pad), min(img.shape[0], y2+pad)
        region = img[y1:y2, x1:x2]
    else:
        # Search bottom half of image where plates usually are
        h = img.shape[0]
        region = img[h//2:, :]

    # Upscale for better OCR
    region = cv2.resize(region, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)

    results = reader.readtext(region, detail=1, paragraph=False)

    # Filter for plate-like strings: 2-4 chars, space, 4 digits pattern (Indian plates)
    plate_candidates = []
    for (_, text, conf) in results:
        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
        if 6 <= len(cleaned) <= 12:
            plate_candidates.append((cleaned, round(conf, 2)))

    if plate_candidates:
        best = max(plate_candidates, key=lambda x: x[1])
        return {
            "plate_text": best[0],
            "confidence": best[1],
            "all_candidates": plate_candidates,
            "status": "found"
        }

    return {
        "plate_text": "UNREADABLE",
        "confidence": 0.0,
        "all_candidates": [],
        "status": "not_found"
    }


# ─────────────────────────────────────────────
# TOOL 4 — lookup_offender
# ─────────────────────────────────────────────
def lookup_offender(plate: str) -> dict:
    """
    Query violation history for a plate number.
    Returns: { plate, total_violations, last_seen, recent_violations, is_repeat }
    """
    history = get_offender_history(plate)
    history["is_repeat_offender"] = history["count"] >= 2
    history["repeat_label"] = (
        "REPEAT OFFENDER" if history["count"] >= 3
        else "PRIOR RECORD" if history["count"] >= 1
        else "FIRST TIME"
    )
    return history


# ─────────────────────────────────────────────
# TOOL 5 — score_risk
# ─────────────────────────────────────────────
def score_risk(violations: list, offender_history: dict,
               time_of_day: str = "day", location_type: str = "road") -> dict:
    """
    Compute risk score and level for a detected violation.
    Returns: { score, level, explanation }
    """
    score = 0
    reasons = []

    # Violation severity weights
    severity = {
        "Triple riding": 30,
        "Helmet non-compliance (suspected)": 25,
        "Illegal parking (suspected)": 15,
    }
    for v in violations:
        pts = severity.get(v["type"], 10)
        score += pts
        reasons.append(f"{v['type']} (+{pts} pts)")

    # Confidence boost
    for v in violations:
        if v.get("confidence", 0) > 0.85:
            score += 5
            reasons.append("High detection confidence (+5 pts)")

    # Repeat offender
    count = offender_history.get("count", 0)
    if count >= 3:
        score += 25
        reasons.append(f"Repeat offender — {count} prior violations (+25 pts)")
    elif count >= 1:
        score += 10
        reasons.append(f"Prior record — {count} violations (+10 pts)")

    # Time of day
    if time_of_day in ("night", "evening"):
        score += 10
        reasons.append("Night-time violation (+10 pts)")

    # Location context
    loc_bonus = {"school_zone": 20, "hospital": 15, "highway": 10, "road": 0}
    loc_pts = loc_bonus.get(location_type, 0)
    if loc_pts:
        score += loc_pts
        reasons.append(f"{location_type.replace('_',' ').title()} zone (+{loc_pts} pts)")

    # Determine level
    if score >= 60:
        level = "HIGH"
    elif score >= 30:
        level = "MEDIUM"
    else:
        level = "LOW"

    explanation = (
        f"Risk: {level} (score {score}/100) — "
        + ", ".join(reasons)
    )

    return {
        "score": min(score, 100),
        "level": level,
        "explanation": explanation,
        "breakdown": reasons
    }


# ─────────────────────────────────────────────
# TOOL 6 — generate_challan
# ─────────────────────────────────────────────
def generate_challan(plate: str, violations: list, risk: dict,
                     annotated_image_path: str,
                     offender_history: dict) -> dict:
    """
    Generate a PDF e-challan with annotated evidence.
    Returns: { challan_path, challan_id }
    """
    challan_id = f"TL{datetime.now().strftime('%Y%m%d%H%M%S')}"
    out_path = str(OUTPUT_DIR / f"challan_{challan_id}.pdf")

    c = pdf_canvas.Canvas(out_path, pagesize=A4)
    W, H = A4

    # Header
    c.setFillColorRGB(0.1, 0.2, 0.5)
    c.rect(0, H - 80, W, 80, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(W / 2, H - 35, "TRAFFICLENS AI — E-CHALLAN")
    c.setFont("Helvetica", 11)
    c.drawCentredString(W / 2, H - 55, "Automated Traffic Violation Notice")
    c.drawCentredString(W / 2, H - 68, f"Challan ID: {challan_id}  |  Date: {datetime.now().strftime('%d-%b-%Y %H:%M')}")

    # Risk badge
    risk_colors = {"HIGH": (0.8, 0.1, 0.1), "MEDIUM": (0.8, 0.5, 0.0), "LOW": (0.1, 0.6, 0.2)}
    rc = risk_colors.get(risk["level"], (0.5, 0.5, 0.5))
    c.setFillColorRGB(*rc)
    c.roundRect(W - 140, H - 130, 110, 35, 6, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(W - 85, H - 108, f"RISK: {risk['level']}")

    # Vehicle info
    y = H - 110
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "Vehicle Details")
    c.setFont("Helvetica", 11)
    c.drawString(50, y - 20, f"  Registration:  {plate}")
    history_label = offender_history.get("repeat_label", "FIRST TIME")
    c.drawString(50, y - 38, f"  Offender status:  {history_label}  ({offender_history.get('count', 0)} prior violations)")

    # Violations table
    y -= 70
    c.setFont("Helvetica-Bold", 13)
    c.drawString(50, y, "Violations Detected")
    c.setFillColorRGB(0.9, 0.9, 0.95)
    c.rect(45, y - 18, W - 90, 16, fill=1, stroke=0)
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, y - 12, "Violation")
    c.drawString(350, y - 12, "Confidence")

    c.setFont("Helvetica", 10)
    for i, v in enumerate(violations):
        yy = y - 32 - i * 20
        if i % 2 == 0:
            c.setFillColorRGB(0.97, 0.97, 0.97)
            c.rect(45, yy - 6, W - 90, 18, fill=1, stroke=0)
        c.setFillColorRGB(0, 0, 0)
        c.drawString(50, yy, v.get("type", "Unknown"))
        c.drawString(350, yy, f"{int(v.get('confidence', 0) * 100)}%")

    # Risk explanation
    y = y - 40 - len(violations) * 20
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Risk Assessment")
    c.setFont("Helvetica", 9)
    exp = risk.get("explanation", "")
    for i, chunk in enumerate([exp[j:j+90] for j in range(0, len(exp), 90)]):
        c.drawString(50, y - 16 - i * 14, chunk)

    # Annotated image
    if annotated_image_path and Path(annotated_image_path).exists():
        img_y = max(y - 240, 80)
        try:
            c.drawImage(annotated_image_path, 50, img_y, width=W - 100, height=160,
                        preserveAspectRatio=True, mask="auto")
            c.setFont("Helvetica", 8)
            c.setFillColorRGB(0.4, 0.4, 0.4)
            c.drawCentredString(W / 2, img_y - 10, "AI-annotated evidence image")
        except Exception:
            pass

    # Footer
    c.setFillColorRGB(0.1, 0.2, 0.5)
    c.rect(0, 0, W, 35, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica", 8)
    c.drawCentredString(W / 2, 20, "Generated by TrafficLens AI  |  This is a computer-generated document.")
    c.drawCentredString(W / 2, 10, "For disputes contact your nearest traffic authority.")

    c.save()

    # Log to DB
    for v in violations:
        log_violation(
            plate=plate,
            violation=v.get("type", "Unknown"),
            confidence=v.get("confidence", 0),
            risk_level=risk["level"],
            risk_reason=risk.get("explanation", ""),
            image_path=annotated_image_path,
            challan_path=out_path,
        )

    return {
        "challan_path": out_path,
        "challan_id": challan_id,
        "status": "generated"
    }
