from datetime import datetime

def score_risk(violations: list, offender_history: dict, context: dict = None) -> dict:
    """
    Tool: score_risk
    Scores violation danger level: HIGH / MEDIUM / LOW
    Factors: violation type severity + repeat offender history + time/location context.
    Returns score and plain-English explanation.
    """
    if not violations:
        return {"risk_level": "NONE", "score": 0, "reason": "No violations detected."}

    context = context or {}
    score = 0
    reasons = []

    # --- Violation severity weights ---
    severity = {
        "Triple riding": 35,
        "Helmet non-compliance": 30,
        "Illegal parking": 20,
        "Red-light violation": 40,
        "Wrong-side driving": 45,
        "Stop-line violation": 25,
    }
    for v in violations:
        pts = severity.get(v["type"], 20)
        score += pts
        reasons.append(f"{v['type']} (+{pts} pts)")

    # --- Repeat offender bonus ---
    prior = offender_history.get("total_violations", 0)
    if prior >= 5:
        score += 25
        reasons.append(f"Repeat offender: {prior} prior violations (+25 pts)")
    elif prior >= 2:
        score += 12
        reasons.append(f"Prior violations: {prior} (+12 pts)")

    # --- Time context: night driving is riskier ---
    hour = int(context.get("hour", datetime.now().hour))
    if hour < 6 or hour > 21:
        score += 15
        reasons.append("Night time (+15 pts)")

    # --- Location context ---
    location = context.get("location", "").lower()
    if any(x in location for x in ["school", "hospital", "market"]):
        score += 20
        reasons.append(f"High-risk zone: {context['location']} (+20 pts)")

    # --- Determine level ---
    if score >= 60:
        level = "HIGH"
    elif score >= 30:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "risk_level": level,
        "score": score,
        "reason": " | ".join(reasons),
        "message": f"Risk: {level} (score {score}/100). Reasons: {' | '.join(reasons)}"
    }
