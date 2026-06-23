"""
TrafficLens — Signal Control Agent (Second Agent)
Separate ReAct agent responsible for:
  1. Analysing congestion from detection results
  2. Recommending smart signal timings
  3. Detecting emergency vehicles → priority mode
  4. Suggesting alternate routes
Works alongside brain.py (violation enforcement agent).
"""
import json
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tools.congestion       import congestion_analysis
from tools.signal_controller import recommend_signal

# ── Tool registry for Signal Agent ─────────────────────────────────────────
SIGNAL_TOOLS = {
    "analyze_congestion": {
        "fn": lambda args: congestion_analysis(
            args["image_path"]   # runs its own YOLO pass — no detections list needed
        ),
        "description": "Count vehicles, measure density, detect emergency vehicles, classify congestion level.",
    },
    "recommend_signal": {
        "fn": lambda args: recommend_signal(
            args["congestion_result"], args.get("location", "Unknown")
        ),
        "description": "Calculate optimal green time, signal mode, alternate route diversion.",
    },
}

SIGNAL_SYSTEM_PROMPT = """You are TrafficLens Signal Agent, an AI traffic signal controller.
Your job is to analyse road congestion and recommend optimal signal timings.

Tools available: analyze_congestion, recommend_signal.

Always follow this exact order:
1. analyze_congestion — count vehicles, detect emergency vehicles, measure density
2. recommend_signal  — calculate green time, mode, alternate route

Respond as JSON each step:
{"thought": "reasoning", "action": "tool_name", "args": {...}}

When done:
{"thought": "final summary", "action": "FINISH", "summary": "..."}

Special rules:
- If emergency vehicle detected → immediately set EMERGENCY PRIORITY mode
- If HIGH CONGESTION → always include alternate_route in recommendation
- Show clear reasoning: why you chose that green time"""


def _try_ollama(messages: list) -> str | None:
    try:
        import ollama
        resp = ollama.chat(
            model="mistral",
            messages=messages,
            format="json",
            options={"temperature": 0.1}
        )
        return resp["message"]["content"]
    except Exception:
        return None


def rule_based_signal_agent(image_path: str, detections: list, location: str = "Unknown"):
    """Deterministic fallback — same logic, no LLM needed."""
    steps = []

    def step(thought, action, result):
        steps.append({"thought": thought, "action": action, "result": result})
        return result

    r1 = step(
        "Running YOLO to count vehicles, measure occupancy, and detect emergency vehicles.",
        "analyze_congestion",
        congestion_analysis(image_path)   # runs own YOLO internally
    )

    em_note = f" ⚠️ {r1['emergency_type']} DETECTED!" if r1.get("emergency_detected") else ""
    r2 = step(
        f"Congestion: {r1['congestion_level']} (score {r1['congestion_score']}).{em_note} Calculating signal recommendation.",
        "recommend_signal",
        recommend_signal(r1, location)
    )

    summary = (
        f"Vehicles: {r1['vehicle_count']} | "
        f"Occupancy: {r1['road_occupancy_pct']}% | "
        f"Status: {r1['congestion_level']} | "
        f"Signal: {r2['signal_mode']} → {r2['recommended_green_sec']}s green"
    )
    if r1.get("emergency_detected"):
        summary = f"🚨 EMERGENCY PRIORITY — {r1['emergency_type']} | " + summary

    steps.append({"thought": summary, "action": "FINISH"})
    return steps, r1, r2


def run_signal_agent(image_path: str, detections: list, location: str = "Unknown"):
    """
    Entry point for the Signal Control Agent.
    Yields (thought, action, result_str) tuples for Gradio streaming.
    detections: raw_detections list from detect_violations()
    """
    # Try Ollama (LLM reasoning)
    llm_available = False
    try:
        import ollama
        ollama.list()
        llm_available = True
    except Exception:
        pass

    if llm_available:
        yield from _llm_signal_agent(image_path, detections, location)
    else:
        yield from _rule_signal_stream(image_path, detections, location)


def _rule_signal_stream(image_path, detections, location):
    steps, congestion_r, signal_r = rule_based_signal_agent(image_path, detections, location)
    for s in steps:
        yield s.get("thought", ""), s.get("action", ""), json.dumps(s.get("result", {}), indent=2)
    yield "__SIGNAL_DONE__", json.dumps(congestion_r), json.dumps(signal_r)


def _llm_signal_agent(image_path, detections, location):
    messages = [
        {"role": "system",  "content": SIGNAL_SYSTEM_PROMPT},
        {"role": "user",    "content": (
            f"Analyse traffic congestion at {location}. "
            "Start with analyze_congestion — it will run YOLO internally and return vehicle counts."
        )}
    ]
    state = {"congestion": {}, "signal": {}}

    for _ in range(6):
        raw = _try_ollama(messages)
        if raw is None:
            yield "LLM unavailable. Using rule-based fallback.", "FALLBACK", "{}"
            yield from _rule_signal_stream(image_path, detections, location)
            return

        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"thought": raw, "action": "FINISH", "summary": raw}

        thought = parsed.get("thought", "")
        action  = parsed.get("action", "FINISH")

        if action == "FINISH":
            yield thought, "FINISH", parsed.get("summary", "Signal analysis complete.")
            yield "__SIGNAL_DONE__", json.dumps(state["congestion"]), json.dumps(state["signal"])
            return

        args = parsed.get("args", {})
        args.setdefault("image_path", image_path)
        args.setdefault("location",   location)

        # analyze_congestion only needs image_path (already set above)
        if action == "recommend_signal":
            args.setdefault("congestion_result", state["congestion"])

        tool = SIGNAL_TOOLS.get(action)
        try:
            result = tool["fn"](args) if tool else {"error": f"Unknown: {action}"}
        except Exception as e:
            result = {"error": str(e)}

        if action == "analyze_congestion": state["congestion"] = result
        if action == "recommend_signal":   state["signal"]     = result

        result_str = json.dumps(result, indent=2)
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user",      "content": f"Tool result: {result_str}\nContinue."})
        yield thought, action, result_str

    yield "Max steps.", "FINISH", "{}"
    yield "__SIGNAL_DONE__", json.dumps(state["congestion"]), json.dumps(state["signal"])
