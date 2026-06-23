"""
Tool: signal_control
AI-driven traffic signal recommendation engine.
Calculates optimal green time, detects emergency priority, 
and suggests alternate routes based on congestion.
"""
from datetime import datetime


# Base green time in seconds per direction
BASE_GREEN   = 30
MIN_GREEN    = 10
MAX_GREEN    = 90
EMERGENCY_GREEN = 120   # full clear for emergency vehicles

# Simulated zone road network (for alternate route suggestions)
# In production: replace with real graph / map API
ROAD_NETWORK = {
    "Zone A - MG Road":        {"alternate": "Zone B - Anna Nagar",   "distance_km": 2.1},
    "Zone B - Anna Nagar":     {"alternate": "Zone A - MG Road",      "distance_km": 2.1},
    "Zone C - Connaught":      {"alternate": "Zone D - Juhu Beach",   "distance_km": 3.4},
    "Zone D - Juhu Beach":     {"alternate": "Zone C - Connaught",    "distance_km": 3.4},
    "Zone E - Park Street":    {"alternate": "Zone A - MG Road",      "distance_km": 1.8},
    "Unknown":                 {"alternate": "Use parallel road",      "distance_km": 0},
}

# Time-of-day multipliers for signal adjustment
def _time_multiplier() -> float:
    hour = datetime.now().hour
    if 8 <= hour <= 10 or 17 <= hour <= 19:
        return 1.3   # peak hours
    if 0 <= hour <= 5:
        return 0.6   # night
    return 1.0


def recommend_signal(congestion_result: dict, location: str = "Unknown") -> dict:
    """
    Main tool function.
    Args:
        congestion_result: output from congestion_analysis()
        location: zone name
    Returns:
        {
          recommended_green_sec, signal_mode, adjustment_seconds,
          reason, emergency_priority, alternate_route,
          signal_phases
        }
    """
    level      = congestion_result.get("congestion_level", "FREE FLOW")
    score      = congestion_result.get("congestion_score", 0)
    occupancy  = congestion_result.get("road_occupancy_pct", 0)
    vehicles   = congestion_result.get("vehicle_count", 0)
    emergency  = congestion_result.get("emergency_detected", False)
    em_type    = congestion_result.get("emergency_type", "")
    multiplier = _time_multiplier()

    reasons = []

    # ── Emergency mode (highest priority) ────────────────────────────────
    if emergency:
        return {
            "recommended_green_sec": EMERGENCY_GREEN,
            "signal_mode":           "EMERGENCY PRIORITY 🚨",
            "adjustment_seconds":    f"+{EMERGENCY_GREEN - BASE_GREEN}",
            "reason":                f"{em_type} detected — all signals cleared immediately. Green extended to {EMERGENCY_GREEN}s.",
            "emergency_priority":    True,
            "emergency_type":        em_type,
            "alternate_route":       _get_alternate(location),
            "signal_phases":         _emergency_phases(),
        }

    # ── Dynamic green time calculation ───────────────────────────────────
    if level == "HIGH CONGESTION":
        extension   = min(int(score * 0.6), 50)
        green_time  = int(min(BASE_GREEN + extension, MAX_GREEN) * multiplier)
        mode        = "EXTENDED GREEN ⬆️"
        reasons.append(f"High congestion (score {score}) → extend green by +{extension}s")
    elif level == "MODERATE":
        extension   = min(int(score * 0.3), 20)
        green_time  = int(min(BASE_GREEN + extension, MAX_GREEN) * multiplier)
        mode        = "SLIGHT EXTENSION 🔶"
        reasons.append(f"Moderate traffic → slight extension +{extension}s")
    else:
        green_time  = max(int(BASE_GREEN * 0.7), MIN_GREEN)
        mode        = "REDUCED GREEN ⬇️"
        reasons.append("Free flow — reduce green to optimise cycle")

    if multiplier > 1.1:
        reasons.append("Peak hour detected → additional boost applied")
    elif multiplier < 0.8:
        reasons.append("Off-peak hours → conservative timing")

    adjustment = green_time - BASE_GREEN
    adj_str    = f"+{adjustment}s" if adjustment >= 0 else f"{adjustment}s"

    # ── Alternate route ───────────────────────────────────────────────────
    alt_route = None
    if level == "HIGH CONGESTION":
        alt_route = _get_alternate(location)
        reasons.append(f"Diversion recommended to {alt_route['road']}")

    return {
        "recommended_green_sec": green_time,
        "signal_mode":           mode,
        "adjustment_seconds":    adj_str,
        "reason":                " | ".join(reasons),
        "emergency_priority":    False,
        "emergency_type":        "",
        "alternate_route":       alt_route,
        "signal_phases":         _normal_phases(green_time),
        "vehicle_count":         vehicles,
        "occupancy_pct":         occupancy,
    }


def _get_alternate(location: str) -> dict:
    info = ROAD_NETWORK.get(location, ROAD_NETWORK["Unknown"])
    return {
        "road":        info["alternate"],
        "distance_km": info["distance_km"],
        "status":      "FREE FLOW (estimated)",
    }


def _normal_phases(green_sec: int) -> list:
    """Return a simple 4-phase signal cycle."""
    yellow = 5
    red    = max(green_sec - 10, 10)
    return [
        {"direction": "North–South", "green": green_sec, "yellow": yellow, "red": red},
        {"direction": "East–West",   "green": max(green_sec - 10, MIN_GREEN), "yellow": yellow, "red": red + 10},
        {"direction": "Left turn",   "green": MIN_GREEN, "yellow": yellow, "red": red + green_sec},
    ]


def _emergency_phases() -> list:
    return [
        {"direction": "ALL",         "green": EMERGENCY_GREEN, "yellow": 0, "red": 0, "note": "Emergency clearance"},
    ]
