import easyocr
import cv2
import numpy as np
import re
import os

_reader = None

def get_reader():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader

def ocr_plate(image_path: str, bbox: list = None) -> dict:
    """
    Tool: ocr_plate
    Extracts license plate text from the image (or a specific bounding box region).
    Uses EasyOCR - free and open-source.
    """
    image = cv2.imread(image_path)
    if image is None:
        return {"success": False, "plate": "UNKNOWN", "error": "Cannot read image"}

    # Crop to bbox if provided
    if bbox:
        x1, y1, x2, y2 = bbox
        # Expand bbox slightly downward to catch plate below vehicle
        h = image.shape[0]
        y2_ext = min(h, y2 + int((y2 - y1) * 0.5))
        region = image[y1:y2_ext, x1:x2]
    else:
        region = image

    reader = get_reader()
    results = reader.readtext(region)

    # Filter for plate-like patterns (alphanumeric, 5-12 chars)
    plate_candidates = []
    for (bbox_r, text, prob) in results:
        cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
        if 4 <= len(cleaned) <= 12 and prob > 0.3:
            plate_candidates.append((cleaned, round(prob, 2)))

    if plate_candidates:
        plate_candidates.sort(key=lambda x: x[1], reverse=True)
        plate, confidence = plate_candidates[0]
        return {
            "success": True,
            "plate": plate,
            "confidence": confidence,
            "all_candidates": plate_candidates,
            "message": f"License plate detected: {plate} (confidence: {confidence})"
        }

    return {
        "success": True,
        "plate": "UNREADABLE",
        "confidence": 0.0,
        "message": "Plate detected but text unreadable — poor angle or quality."
    }
