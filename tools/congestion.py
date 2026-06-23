"""
Tool: congestion_analysis
Runs YOLOv8 directly on the image (does NOT depend on raw_detections from detector.py).
Counts all vehicles, measures road occupancy, detects emergency vehicles.
"""
import cv2
import numpy as np
from ultralytics import YOLO
import os

VEHICLE_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
PERSON_ID   = 0

_model = None
def get_model():
    global _model
    if _model is None:
        _model = YOLO("yolov8n.pt")
    return _model

# Emergency vehicle color detection (HSV)
AMBULANCE_HSV_LOWER = np.array([0,   0, 200])
AMBULANCE_HSV_UPPER = np.array([180, 40, 255])
RED_LOWER1 = np.array([0,   120, 70]);  RED_UPPER1 = np.array([10,  255, 255])
RED_LOWER2 = np.array([170, 120, 70]);  RED_UPPER2 = np.array([180, 255, 255])


def _dominant_color(crop: np.ndarray) -> str:
    if crop.size == 0:
        return "other"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white_pct = np.sum(cv2.inRange(hsv, AMBULANCE_HSV_LOWER, AMBULANCE_HSV_UPPER) > 0) / (crop.shape[0] * crop.shape[1] + 1)
    red_pct   = np.sum((cv2.inRange(hsv, RED_LOWER1, RED_UPPER1) | cv2.inRange(hsv, RED_LOWER2, RED_UPPER2)) > 0) / (crop.shape[0] * crop.shape[1] + 1)
    if white_pct > 0.35: return "white"
    if red_pct   > 0.15: return "red"
    return "other"


def _is_emergency(image: np.ndarray, bbox: list, cls_id: int) -> tuple:
    x1, y1, x2, y2 = bbox
    crop  = image[max(0,y1):y2, max(0,x1):x2]
    color = _dominant_color(crop)
    if cls_id in {5, 7} and color == "white": return True, "Ambulance"
    if cls_id in {5, 7} and color == "red":   return True, "Fire Truck"
    return False, ""


def congestion_analysis(image_path: str, detections: list = None) -> dict:
    """
    Runs its own YOLO pass so it always works — detections param is optional/ignored.
    This fixes the 'Vehicles: 0' bug (detector.py doesn't expose raw_detections).
    """
    image = cv2.imread(image_path)
    if image is None:
        return {"error": "Cannot read image", "vehicle_count": 0,
                "congestion_level": "UNKNOWN", "congestion_score": 0,
                "road_occupancy_pct": 0, "status_color": "gray",
                "emergency_detected": False, "emergency_type": "",
                "vehicle_breakdown": {}, "weighted_count": 0}

    model   = get_model()
    results = model(image_path, conf=0.25, verbose=False)[0]  # lower conf = detect more
    h, w    = image.shape[:2]
    total_pixels = h * w

    all_dets   = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        all_dets.append({"class_id": cls_id, "class_name": results.names[cls_id],
                          "confidence": round(conf, 2), "bbox": [x1, y1, x2, y2]})

    vehicles  = [d for d in all_dets if d["class_id"] in VEHICLE_IDS]
    vehicle_count = len(vehicles)

    # Weighted count: bus/truck heavy, motorcycle light
    weight_map = {2: 1.0, 3: 0.5, 5: 2.5, 7: 2.5}
    weighted   = sum(weight_map.get(d["class_id"], 1.0) for d in vehicles)

    # Road occupancy = bbox area / image area (scaled)
    bbox_area = sum((d["bbox"][2]-d["bbox"][0]) * (d["bbox"][3]-d["bbox"][1]) for d in vehicles)
    occupancy_pct = round(min(bbox_area / total_pixels * 100 * 3.5, 100), 1)

    # Vehicle breakdown
    breakdown = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
    emergency_detected = False
    emergency_type     = ""
    for d in vehicles:
        name = VEHICLE_IDS.get(d["class_id"], "car")
        if name in breakdown:
            breakdown[name] += 1
        is_em, em_type = _is_emergency(image, d["bbox"], d["class_id"])
        if is_em:
            emergency_detected = True
            emergency_type     = em_type

    # Congestion score 0–100
    count_score     = min(weighted / 25 * 60, 60)
    occupancy_score = min(occupancy_pct / 100 * 40, 40)
    congestion_score = round(count_score + occupancy_score, 1)

    if emergency_detected or congestion_score >= 65:
        level = "HIGH CONGESTION"; color = "red"
    elif congestion_score >= 35:
        level = "MODERATE";        color = "yellow"
    else:
        level = "FREE FLOW";       color = "green"

    return {
        "vehicle_count":      vehicle_count,
        "weighted_count":     round(weighted, 1),
        "road_occupancy_pct": occupancy_pct,
        "congestion_score":   congestion_score,
        "congestion_level":   level,
        "status_color":       color,
        "emergency_detected": emergency_detected,
        "emergency_type":     emergency_type,
        "vehicle_breakdown":  breakdown,
    }
