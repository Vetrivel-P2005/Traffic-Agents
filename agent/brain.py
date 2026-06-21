"""
TrafficLens Agent Brain
Uses Ollama (free, local, open-source) with llava (multimodal) as the reasoning LLM.
The agent follows a ReAct loop: Think → Act (call tool) → Observe → Think again.
"""
import json
import sys
import os
import base64
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tools.enhance import enhance_image
from tools.detector import detect_violations
from tools.ocr_plate import ocr_plate
from tools.risk_scorer import score_risk
from tools.challan import generate_challan
from tools.heatmap import generate_heatmap
from db.database import lookup_offender, log_violation, init_db

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")

# --- Tool registry ---
TOOLS = {
    "enhance_image": {
        "fn": lambda args: enhance_image(args["image_path"], OUTPUT_DIR),
        "description": "Detect image condition (night/fog/blur/normal) and enhance it. Call this FIRST.",
    },
    "detect_violations": {
        "fn": lambda args: detect_violations(args["image_path"], OUTPUT_DIR),
        "description": "Run YOLOv8 to detect vehicles, persons, and infer violations.",
    },
    "ocr_plate": {
        "fn": lambda args: ocr_plate(args["image_path"], args.get("bbox")),
        "description": "Extract license plate number using EasyOCR.",
    },
    "lookup_offender": {
        "fn": lambda args: lookup_offender(args["plate"]),
        "description": "Check violation history for a given plate number in the database.",
    },
    "score_risk": {
        "fn": lambda args: score_risk(args["violations"], args["offender_history"], args.get("context", {})),
        "description": "Score the risk level (HIGH/MEDIUM/LOW) with explanation.",
    },
    "generate_challan": {
        "fn": lambda args: generate_challan(
            args["plate"], args["violations"], args["risk_level"],
            args["risk_reason"], args["annotated_image_path"], OUTPUT_DIR,
            args.get("offender_history")
        ),
        "description": "Generate a PDF e-challan with annotated image evidence.",
    },
    "generate_heatmap": {
        "fn": lambda args: generate_heatmap(OUTPUT_DIR),
        "description": "Generate interactive violation heatmap from the database.",
    },
}

SYSTEM_PROMPT = """You are TrafficLens Agent, an intelligent traffic enforcement AI.
You analyze traffic images and orchestrate tools to detect violations, identify offenders, and generate evidence.

Your tools: enhance_image, detect_violations, ocr_plate, lookup_offender, score_risk, generate_challan, generate_heatmap.

ALWAYS follow this reasoning approach:
1. First call enhance_image to check and fix image quality.
2. Then call detect_violations on the (enhanced) image.
3. If violations found: call ocr_plate to read the plate.
4. Call lookup_offender with the plate.
5. Call score_risk with violations + offender history.
6. Call generate_challan if risk is MEDIUM or HIGH.
7. Call generate_heatmap at the end.
8. If NO violations found: stop after step 2 and explain clearly.

Respond ONLY in this JSON format for each step:
{
  "thought": "your reasoning here",
  "action": "tool_name",
  "args": { ...tool arguments... }
}

When done with all steps, respond:
{
  "thought": "final summary",
  "action": "FINISH",
  "summary": "human-readable final report"
}"""

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def call_ollama(messages: list, image_path: str = None) -> str:
    """Call Ollama local LLM. Uses llava for vision, mistral for text fallback."""
    try:
        import ollama
        model = "llava" if image_path else "mistral"

        if image_path and os.path.exists(image_path):
            response = ollama.chat(
                model=model,
                messages=messages,
                images=[image_path] if image_path else None,
                format="json",
                options={"temperature": 0.1}
            )
        else:
            response = ollama.chat(
                model=model,
                messages=messages,
                format="json",
                options={"temperature": 0.1}
            )
        return response["message"]["content"]
    except Exception as e:
        return json.dumps({
            "thought": f"Ollama not available ({e}). Using rule-based fallback agent.",
            "action": "FALLBACK",
            "error": str(e)
        })

def rule_based_agent(image_path: str, location: str = "Unknown"):
    """
    Fallback: deterministic rule-based agent when Ollama is not running.
    Follows the same ReAct loop but without LLM reasoning.
    """
    steps = []

    def step(thought, action, result):
        steps.append({"thought": thought, "action": action, "result": result})
        return result

    # Step 1: Enhance
    r = step("Image may need enhancement. Checking condition first.",
             "enhance_image",
             enhance_image(image_path, OUTPUT_DIR))
    img = r.get("enhanced_image_path", image_path)

    # Step 2: Detect
    r2 = step(f"Image condition: {r.get('condition_detected','normal')}. Running violation detection.",
              "detect_violations",
              detect_violations(img, OUTPUT_DIR))

    if not r2.get("violations"):
        steps.append({"thought": "No violations found. Stopping here.", "action": "FINISH"})
        return steps, None, None

    violations = r2["violations"]
    annotated = r2.get("annotated_image_path", img)

    # Step 3: OCR plate
    bbox = violations[0].get("bbox") if violations else None
    r3 = step("Violations found. Reading license plate.",
              "ocr_plate",
              ocr_plate(img, bbox))
    plate = r3.get("plate", "UNKNOWN")

    # Step 4: Lookup
    r4 = step(f"Plate: {plate}. Checking offender history.",
              "lookup_offender",
              lookup_offender(plate))

    # Step 5: Risk score
    r5 = step("Calculating risk score based on violations and history.",
              "score_risk",
              score_risk(violations, r4, {"location": location, "hour": datetime.now().hour}))

    challan_path = None
    # Step 6: Challan (if MEDIUM or HIGH)
    if r5["risk_level"] in ("HIGH", "MEDIUM"):
        r6 = step(f"Risk is {r5['risk_level']}. Generating e-challan.",
                  "generate_challan",
                  generate_challan(plate, violations, r5["risk_level"],
                                   r5["reason"], annotated, OUTPUT_DIR, r4))
        challan_path = r6.get("challan_path")

        # Log to DB
        for v in violations:
            log_violation(plate, v["type"], v["confidence"],
                          r5["risk_level"], r5["reason"], location, annotated, challan_path or "")

    # Step 7: Heatmap
    step("Updating violation heatmap.", "generate_heatmap", generate_heatmap(OUTPUT_DIR))

    steps.append({
        "thought": f"Analysis complete. Found {len(violations)} violation(s) for plate {plate}. Risk: {r5['risk_level']}.",
        "action": "FINISH"
    })
    return steps, annotated, challan_path

def run_agent(image_path: str, location: str = "Unknown"):
    """
    Main agent entry point.
    Tries Ollama LLM first; falls back to rule-based agent if Ollama not running.
    Yields (thought, action, result_str) tuples for streaming to Gradio UI.
    """
    init_db()

    # Try Ollama first
    try:
        import ollama
        ollama.list()  # ping to check if running
        use_llm = True
    except Exception:
        use_llm = False

    if use_llm:
        yield from _llm_agent(image_path, location)
    else:
        yield from _rule_agent_stream(image_path, location)

def _rule_agent_stream(image_path: str, location: str):
    """Stream rule-based agent steps."""
    steps, annotated, challan_path = rule_based_agent(image_path, location)
    for s in steps:
        yield s.get("thought", ""), s.get("action", ""), json.dumps(s.get("result", {}), indent=2)
    yield "__DONE__", annotated or "", challan_path or ""

def _llm_agent(image_path: str, location: str):
    """LLM-driven ReAct agent via Ollama."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Analyze this traffic image. Location: {location}. Start with enhance_image."}
    ]

    state = {"image_path": image_path, "enhanced_path": image_path,
             "violations": [], "plate": "UNKNOWN", "offender_history": {},
             "annotated_path": image_path, "challan_path": None,
             "risk_level": "LOW", "risk_reason": ""}
    max_steps = 10

    for _ in range(max_steps):
        raw = call_ollama(messages, image_path if _ == 0 else None)
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"thought": raw, "action": "FINISH", "summary": raw}

        thought = parsed.get("thought", "")
        action = parsed.get("action", "FINISH")

        if action == "FINISH":
            yield thought, "FINISH", parsed.get("summary", "Analysis complete.")
            yield "__DONE__", state.get("annotated_path", image_path), state.get("challan_path", "")
            return

        args = parsed.get("args", {})

        # Inject state into args
        if "image_path" not in args:
            args["image_path"] = state["enhanced_path"]
        if action == "lookup_offender" and "plate" not in args:
            args["plate"] = state["plate"]
        if action == "score_risk":
            args.setdefault("violations", state["violations"])
            args.setdefault("offender_history", state["offender_history"])
            args.setdefault("context", {"location": location, "hour": datetime.now().hour})
        if action == "generate_challan":
            args.setdefault("plate", state["plate"])
            args.setdefault("violations", state["violations"])
            args.setdefault("risk_level", state["risk_level"])
            args.setdefault("risk_reason", state["risk_reason"])
            args.setdefault("annotated_image_path", state["annotated_path"])
            args.setdefault("offender_history", state["offender_history"])

        tool = TOOLS.get(action)
        if not tool:
            result = {"error": f"Unknown tool: {action}"}
        else:
            try:
                result = tool["fn"](args)
            except Exception as e:
                result = {"error": str(e)}

        # Update state
        if action == "enhance_image":
            state["enhanced_path"] = result.get("enhanced_image_path", image_path)
        elif action == "detect_violations":
            state["violations"] = result.get("violations", [])
            state["annotated_path"] = result.get("annotated_image_path", image_path)
        elif action == "ocr_plate":
            state["plate"] = result.get("plate", "UNKNOWN")
        elif action == "lookup_offender":
            state["offender_history"] = result
        elif action == "score_risk":
            state["risk_level"] = result.get("risk_level", "LOW")
            state["risk_reason"] = result.get("reason", "")
            # Log to DB
            for v in state["violations"]:
                log_violation(state["plate"], v["type"], v["confidence"],
                              state["risk_level"], state["risk_reason"],
                              location, state["annotated_path"], "")
        elif action == "generate_challan":
            state["challan_path"] = result.get("challan_path", "")

        result_str = json.dumps(result, indent=2)
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": f"Tool result: {result_str}\nContinue."})

        yield thought, action, result_str

    yield "Max steps reached.", "FINISH", "{}"
    yield "__DONE__", state.get("annotated_path", image_path), state.get("challan_path", "")
