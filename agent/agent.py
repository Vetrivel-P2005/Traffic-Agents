"""
TrafficLens Agent Brain
Uses Ollama (free, local LLM) with a ReAct-style reasoning loop.
Model: llama3 or mistral (both free, run locally via Ollama)

Install Ollama: https://ollama.com
Run model:      ollama pull llama3
"""

import json
import re
import sys
from pathlib import Path
from typing import Generator

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

from tools.tools import (
    enhance_image,
    detect_violations,
    ocr_plate,
    lookup_offender,
    score_risk,
    generate_challan,
)

# ── Tool Registry ─────────────────────────────────────────────────────────────

TOOLS = {
    "enhance_image": {
        "fn": enhance_image,
        "description": "Enhance image quality. Call this FIRST if image may be dark, foggy, or blurry. Args: image_path (str), mode ('auto'|'night'|'fog'|'blur'|'normal')",
    },
    "detect_violations": {
        "fn": detect_violations,
        "description": "Run YOLOv8 to detect vehicles, persons, and violations. Returns list of violations with bboxes. Args: image_path (str)",
    },
    "ocr_plate": {
        "fn": ocr_plate,
        "description": "Extract license plate number via OCR. Args: image_path (str), bbox (list [x1,y1,x2,y2] optional)",
    },
    "lookup_offender": {
        "fn": lookup_offender,
        "description": "Check violation history for a plate number. Args: plate (str)",
    },
    "score_risk": {
        "fn": score_risk,
        "description": "Score danger level. Args: violations (list), offender_history (dict), time_of_day ('day'|'night'|'evening'), location_type ('road'|'school_zone'|'highway'|'hospital')",
    },
    "generate_challan": {
        "fn": generate_challan,
        "description": "Generate PDF e-challan with evidence. Call only when violations are confirmed. Args: plate (str), violations (list), risk (dict), annotated_image_path (str), offender_history (dict)",
    },
}

SYSTEM_PROMPT = """You are TrafficLens AI, an intelligent traffic enforcement agent.
You analyze traffic images and autonomously detect violations, identify vehicles, assess risk, and generate challans.

You have access to these tools:
{tool_descriptions}

REASONING RULES:
1. Always think step-by-step before calling a tool.
2. Call enhance_image FIRST if the image looks dark, foggy, or low quality.
3. Always call detect_violations to find what's in the image.
4. If violations are found, call ocr_plate to get the vehicle number.
5. Call lookup_offender to check if this vehicle has prior violations.
6. Call score_risk with all gathered context.
7. Call generate_challan only if violations are confirmed.
8. If no violations found, say so clearly and stop.

RESPONSE FORMAT — use this EXACT format for each step:
THOUGHT: <your reasoning about what to do next>
ACTION: <tool_name>
ARGS: <json args dict>
OBSERVATION: <will be filled by system>

When done, write:
FINAL ANSWER: <clear summary of findings, risk level, and actions taken>
"""


def _build_tool_descriptions() -> str:
    lines = []
    for name, info in TOOLS.items():
        lines.append(f"- {name}: {info['description']}")
    return "\n".join(lines)


def _parse_action(text: str):
    """Extract tool name and args from agent response."""
    action_match = re.search(r"ACTION:\s*(\w+)", text)
    args_match   = re.search(r"ARGS:\s*(\{.*?\})", text, re.DOTALL)
    if not action_match:
        return None, {}
    tool_name = action_match.group(1).strip()
    args = {}
    if args_match:
        try:
            args = json.loads(args_match.group(1))
        except json.JSONDecodeError:
            pass
    return tool_name, args


def _call_tool(tool_name: str, args: dict) -> str:
    if tool_name not in TOOLS:
        return f"ERROR: Unknown tool '{tool_name}'"
    try:
        result = TOOLS[tool_name]["fn"](**args)
        return json.dumps(result, indent=2)
    except Exception as e:
        return f"ERROR calling {tool_name}: {str(e)}"


# ── Main Agent Loop ───────────────────────────────────────────────────────────

def run_agent(image_path: str,
              time_of_day: str = "day",
              location_type: str = "road",
              model: str = "llama3") -> Generator[str, None, None]:
    """
    ReAct agent loop. Yields step-by-step reasoning as strings (for Gradio streaming).
    Falls back to rule-based pipeline if Ollama is not available.
    """
    if not OLLAMA_AVAILABLE:
        yield from _fallback_pipeline(image_path, time_of_day, location_type)
        return

    system = SYSTEM_PROMPT.format(tool_descriptions=_build_tool_descriptions())
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": (
            f"Analyze this traffic image: {image_path}\n"
            f"Context — Time of day: {time_of_day}, Location: {location_type}\n"
            "Begin your investigation."
        )},
    ]

    max_steps = 10
    step = 0

    while step < max_steps:
        step += 1
        yield f"\n**Step {step} — Agent thinking...**\n"

        try:
            response = ollama.chat(model=model, messages=messages)
            agent_text = response["message"]["content"]
        except Exception as e:
            yield f"Ollama error: {e}\nFalling back to rule-based pipeline...\n"
            yield from _fallback_pipeline(image_path, time_of_day, location_type)
            return

        yield agent_text

        if "FINAL ANSWER:" in agent_text:
            break

        tool_name, args = _parse_action(agent_text)
        if not tool_name:
            break

        yield f"\n**Calling tool: `{tool_name}`** with args: `{json.dumps(args)}`\n"
        observation = _call_tool(tool_name, args)
        yield f"\n**Observation:**\n```json\n{observation}\n```\n"

        messages.append({"role": "assistant", "content": agent_text})
        messages.append({"role": "user",      "content": f"OBSERVATION: {observation}\nContinue."})

    yield "\n**Agent finished.**\n"


# ── Fallback Rule-Based Pipeline (no Ollama needed for demo) ─────────────────

def _fallback_pipeline(image_path: str, time_of_day: str, location_type: str) -> Generator[str, None, None]:
    """
    Deterministic pipeline used when Ollama is not installed.
    Shows same step-by-step output as the agentic version.
    Perfect for hackathon demo without needing a GPU or large model.
    """
    yield "**[Rule-Based Agent Mode — Ollama not detected, using deterministic pipeline]**\n\n"

    # Step 1: Enhance
    yield "**THOUGHT:** Let me first check image quality and enhance if needed.\n"
    yield "**ACTION:** enhance_image\n"
    enh = enhance_image(image_path, mode="auto")
    enhanced_path = enh.get("enhanced_path", image_path)
    yield f"**OBSERVATION:** Condition detected: `{enh.get('condition_detected','normal')}`. Enhanced image saved.\n\n"

    # Step 2: Detect
    yield "**THOUGHT:** Image ready. Running violation detection with YOLOv8.\n"
    yield "**ACTION:** detect_violations\n"
    det = detect_violations(enhanced_path)
    violations = det.get("violations", [])
    yield f"**OBSERVATION:** Found **{det['violation_count']} violation(s)**, {det['persons_detected']} persons, {det['vehicles_detected']} vehicles.\n\n"

    if not violations:
        yield "**THOUGHT:** No violations detected in this image. Investigation complete.\n"
        yield "**FINAL ANSWER:** No traffic violations detected in this image. Image quality was good. No further action required.\n"
        return

    for v in violations:
        yield f"  - `{v['type']}` (confidence: {v['confidence']})\n"

    # Step 3: OCR
    yield "\n**THOUGHT:** Violations found. I need to identify the vehicle. Running plate OCR.\n"
    yield "**ACTION:** ocr_plate\n"
    plate_result = ocr_plate(enhanced_path, bbox=violations[0].get("bbox"))
    plate = plate_result.get("plate_text", "UNREADABLE")
    yield f"**OBSERVATION:** Plate detected: `{plate}` (confidence: {plate_result.get('confidence', 0)})\n\n"

    # Step 4: Offender lookup
    yield f"**THOUGHT:** Plate is `{plate}`. Checking violation history.\n"
    yield "**ACTION:** lookup_offender\n"
    history = lookup_offender(plate)
    yield f"**OBSERVATION:** Status: `{history['repeat_label']}` — {history['count']} prior violation(s).\n\n"

    # Step 5: Risk score
    yield "**THOUGHT:** Now scoring overall risk combining violation type, history, time, and location.\n"
    yield "**ACTION:** score_risk\n"
    risk = score_risk(violations, history, time_of_day, location_type)
    yield f"**OBSERVATION:** Risk Level: **{risk['level']}** (score: {risk['score']}/100)\n"
    yield f"  Explanation: {risk['explanation']}\n\n"

    # Step 6: Challan
    yield "**THOUGHT:** Violations confirmed. Generating official e-challan PDF with evidence.\n"
    yield "**ACTION:** generate_challan\n"
    challan = generate_challan(
        plate=plate,
        violations=violations,
        risk=risk,
        annotated_image_path=det.get("annotated_path", enhanced_path),
        offender_history=history,
    )
    yield f"**OBSERVATION:** Challan generated! ID: `{challan['challan_id']}`\n\n"

    yield (
        f"**FINAL ANSWER:**\n"
        f"- **Vehicle:** `{plate}` ({history['repeat_label']})\n"
        f"- **Violations:** {', '.join(v['type'] for v in violations)}\n"
        f"- **Risk Level:** {risk['level']} ({risk['score']}/100)\n"
        f"- **Challan:** {challan['challan_id']}\n"
        f"- **PDF:** `{challan['challan_path']}`\n"
        f"- **Annotated image:** `{det.get('annotated_path', '')}`\n"
    )
