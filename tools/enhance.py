import cv2
import numpy as np
from PIL import Image
import os

def detect_condition(image: np.ndarray) -> str:
    """Detect image condition: night, fog, blur, or normal."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    contrast = np.std(gray)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    if brightness < 60:
        return "night"
    elif contrast < 30:
        return "fog"
    elif laplacian_var < 50:
        return "blur"
    else:
        return "normal"

def enhance_image(image_path: str, output_dir: str = "outputs") -> dict:
    """
    Tool: enhance_image
    Auto-detects image condition and applies the right enhancement.
    Returns path to enhanced image and condition detected.
    """
    image = cv2.imread(image_path)
    if image is None:
        return {"error": "Could not read image", "success": False}

    condition = detect_condition(image)
    enhanced = image.copy()

    if condition == "night":
        # CLAHE for low light
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    elif condition == "fog":
        # Dark channel prior dehazing (simple version)
        enhanced = cv2.detailEnhance(image, sigma_s=10, sigma_r=0.15)
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.3, beta=20)

    elif condition == "blur":
        # Unsharp masking for motion blur
        gaussian = cv2.GaussianBlur(image, (0, 0), 3)
        enhanced = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "enhanced_" + os.path.basename(image_path))
    cv2.imwrite(out_path, enhanced)

    return {
        "success": True,
        "condition_detected": condition,
        "enhanced_image_path": out_path,
        "message": f"Image condition: {condition}. Applied {'CLAHE night enhancement' if condition=='night' else 'dehazing' if condition=='fog' else 'sharpening' if condition=='blur' else 'no enhancement (normal)'}."
    }
