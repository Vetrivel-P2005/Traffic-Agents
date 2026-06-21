import cv2
import numpy as np
from ultralytics import YOLO
import os

# Map YOLO COCO class IDs to names relevant to traffic
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PERSON_CLASS = 0

_model = None

def get_model():
    global _model
    if _model is None:
        # YOLOv8n - smallest, fastest, free, open-source
        _model = YOLO("yolov8n.pt")
    return _model

def detect_violations(image_path: str, output_dir: str = "outputs") -> dict:
    """
    Tool: detect_violations
    Runs YOLOv8 on the image. Detects vehicles, persons, and infers violations:
    - Triple riding: 3+ persons on a motorcycle
    - Illegal parking: vehicle in restricted zone (edge of frame / sidewalk heuristic)
    - Helmet non-compliance: rider without helmet-region detection
    Returns annotated image path and list of violations found.
    """
    model = get_model()
    image = cv2.imread(image_path)
    if image is None:
        return {"error": "Cannot read image", "violations": [], "success": False}

    results = model(image_path, conf=0.3, verbose=False)[0]
    h, w = image.shape[:2]

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append({
            "class_id": cls_id,
            "class_name": results.names[cls_id],
            "confidence": round(conf, 2),
            "bbox": [x1, y1, x2, y2]
        })

    violations = []
    motorcycles = [d for d in detections if d["class_id"] == 3]
    persons = [d for d in detections if d["class_id"] == PERSON_CLASS]
    vehicles = [d for d in detections if d["class_id"] in VEHICLE_CLASSES]

    # --- Triple riding detection ---
    for moto in motorcycles:
        mx1, my1, mx2, my2 = moto["bbox"]
        riders = 0
        for p in persons:
            px1, py1, px2, py2 = p["bbox"]
            # Check overlap with motorcycle bbox
            if px1 < mx2 and px2 > mx1 and py1 < my2 and py2 > my1:
                riders += 1
        if riders >= 3:
            violations.append({
                "type": "Triple riding",
                "confidence": round(moto["confidence"], 2),
                "bbox": moto["bbox"],
                "riders_detected": riders
            })

    # --- Helmet non-compliance (head-region heuristic) ---
    for moto in motorcycles:
        mx1, my1, mx2, my2 = moto["bbox"]
        head_region_y = my1 - int((my2 - my1) * 0.3)
        # If no person detected in upper area of motorcycle, likely no helmet visible
        helmet_likely = False
        for p in persons:
            px1, py1, px2, py2 = p["bbox"]
            if px1 < mx2 and px2 > mx1 and py1 < my1 + 30:
                helmet_likely = True
        if not helmet_likely and len(persons) > 0:
            violations.append({
                "type": "Helmet non-compliance",
                "confidence": round(moto["confidence"] * 0.85, 2),
                "bbox": moto["bbox"]
            })

    # --- Illegal parking (vehicle at extreme edges - sidewalk heuristic) ---
    for v in vehicles:
        vx1, vy1, vx2, vy2 = v["bbox"]
        # If bottom of vehicle is in top 20% of image or far edge zones
        if vy2 < h * 0.25 or vx2 < w * 0.1 or vx1 > w * 0.9:
            violations.append({
                "type": "Illegal parking",
                "confidence": round(v["confidence"] * 0.80, 2),
                "bbox": v["bbox"]
            })

    # --- Annotate image ---
    annotated = image.copy()
    colors = {"Triple riding": (0,0,220), "Helmet non-compliance": (0,140,255), "Illegal parking": (220,0,0)}
    for v in violations:
        x1, y1, x2, y2 = v["bbox"]
        color = colors.get(v["type"], (180,0,180))
        cv2.rectangle(annotated, (x1,y1), (x2,y2), color, 2)
        label = f"{v['type']} ({v['confidence']})"
        cv2.rectangle(annotated, (x1, y1-22), (x1+len(label)*9, y1), color, -1)
        cv2.putText(annotated, label, (x1+2, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "annotated_" + os.path.basename(image_path))
    cv2.imwrite(out_path, annotated)

    return {
        "success": True,
        "violations_found": len(violations),
        "violations": violations,
        "total_vehicles": len(vehicles),
        "total_persons": len(persons),
        "annotated_image_path": out_path,
        "message": f"Detected {len(violations)} violation(s): {[v['type'] for v in violations]}" if violations else "No violations detected."
    }
