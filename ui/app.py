"""
TrafficLens AI — Unified Dashboard
Tab 1: Violation Enforcement Agent (existing)
Tab 2: Signal Control Agent (NEW — congestion + smart signal + emergency priority + alternate route)
"""
import gradio as gr
import sys
import os
import json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from agent.brain        import run_agent
from agent.signal_brain import run_signal_agent
from tools.detector     import detect_violations       # reuse for signal tab
from tools.enhance      import enhance_image
from db.database        import get_all_violations, init_db

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
init_db()

LOCATIONS = [
    "Zone A - MG Road", "Zone B - Anna Nagar",
    "Zone C - Connaught", "Zone D - Juhu Beach",
    "Zone E - Park Street", "Unknown"
]

# ────────────────────────────────────────────────────────────
# TAB 1: Violation Enforcement (existing — no changes)
# ────────────────────────────────────────────────────────────
def analyze_image(image_path, location, progress=gr.Progress()):
    if image_path is None:
        yield ("Please upload an image first.", None, None, None, pd.DataFrame(), "No violations logged yet.")
        return

    agent_log    = ""
    annotated_img = None
    challan_path  = None
    progress(0, desc="Starting enforcement agent...")

    for i, step in enumerate(run_agent(image_path, location)):
        thought, action, result = step
        if thought == "__DONE__":
            annotated_img = action if action and os.path.exists(action) else None
            challan_path  = result if result and os.path.exists(result) else None
            break

        progress((i + 1) / 10, desc=f"Agent: {action}...")
        agent_log += f"\n[THINK] {thought}\n[ACT]   {action}\n"
        if result and result != "{}":
            agent_log += f"[OBS]   {result[:300]}{'...' if len(result) > 300 else ''}\n"
        agent_log += "-" * 50 + "\n"

        violations   = get_all_violations()
        df           = pd.DataFrame(violations) if violations else pd.DataFrame(
            columns=["plate", "violation_type", "confidence", "risk_level", "timestamp"])
        heatmap_path = os.path.join(OUTPUT_DIR, "violation_heatmap.html")

        yield (
            agent_log, annotated_img, challan_path,
            heatmap_path if os.path.exists(heatmap_path) else None,
            df[["plate", "violation_type", "confidence", "risk_level", "timestamp"]].head(20)
            if not df.empty else df,
            f"Total violations logged: {len(violations)}"
        )

    violations   = get_all_violations()
    df           = pd.DataFrame(violations) if violations else pd.DataFrame(
        columns=["plate", "violation_type", "confidence", "risk_level", "timestamp"])
    heatmap_path = os.path.join(OUTPUT_DIR, "violation_heatmap.html")
    yield (
        agent_log + "\n✅ Enforcement agent completed.",
        annotated_img, challan_path,
        heatmap_path if os.path.exists(heatmap_path) else None,
        df[["plate", "violation_type", "confidence", "risk_level", "timestamp"]].head(20)
        if not df.empty else df,
        f"Total violations logged: {len(violations)}"
    )


# ────────────────────────────────────────────────────────────
# TAB 2: Signal Control Agent (NEW)
# ────────────────────────────────────────────────────────────
def _signal_status_card(congestion: dict, signal: dict) -> str:
    """Build a rich HTML card for signal results."""
    level = congestion.get("congestion_level", "UNKNOWN")
    color_map = {"HIGH CONGESTION": "#ef4444", "MODERATE": "#f59e0b", "FREE FLOW": "#22c55e", "UNKNOWN": "#6b7280"}
    bg_map    = {"HIGH CONGESTION": "#fef2f2", "MODERATE": "#fffbeb", "FREE FLOW": "#f0fdf4", "UNKNOWN": "#f9fafb"}
    clr  = color_map.get(level, "#6b7280")
    bg   = bg_map.get(level, "#f9fafb")

    em_html = ""
    if congestion.get("emergency_detected"):
        em_html = f"""
        <div style="background:#fef2f2;border:2px solid #ef4444;border-radius:10px;padding:14px;margin:10px 0;text-align:center;">
          <div style="font-size:28px;">🚨</div>
          <div style="font-size:16px;font-weight:600;color:#dc2626;">EMERGENCY VEHICLE DETECTED</div>
          <div style="font-size:14px;color:#7f1d1d;">{congestion.get('emergency_type','')} — Priority Mode Activated</div>
          <div style="font-size:13px;color:#dc2626;margin-top:6px;">All signals cleared. Green extended to {signal.get('recommended_green_sec',120)}s</div>
        </div>"""

    # Vehicle breakdown
    breakdown = congestion.get("vehicle_breakdown", {})
    bd_items  = " · ".join(f"<b>{v}</b> {k}" for k, v in breakdown.items() if v > 0)

    # Signal phases table
    phases    = signal.get("signal_phases", [])
    phases_html = ""
    if phases:
        rows = "".join(
            f"<tr><td style='padding:5px 10px;'>{p['direction']}</td>"
            f"<td style='padding:5px 10px;color:#22c55e;font-weight:600;'>{p['green']}s</td>"
            f"<td style='padding:5px 10px;color:#f59e0b;'>{p.get('yellow',5)}s</td>"
            f"<td style='padding:5px 10px;color:#ef4444;'>{p.get('red',30)}s</td>"
            f"<td style='padding:5px 10px;color:#6b7280;font-size:12px;'>{p.get('note','')}</td></tr>"
            for p in phases
        )
        phases_html = f"""
        <div style="margin-top:12px;">
          <div style="font-size:12px;font-weight:600;color:#6b7280;letter-spacing:.05em;text-transform:uppercase;margin-bottom:6px;">Signal Phases</div>
          <table style="width:100%;border-collapse:collapse;font-size:13px;background:#fff;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;">
            <tr style="background:#f3f4f6;"><th style="padding:6px 10px;text-align:left;">Direction</th><th>🟢 Green</th><th>🟡 Yellow</th><th>🔴 Red</th><th>Note</th></tr>
            {rows}
          </table>
        </div>"""

    # Alternate route
    alt = signal.get("alternate_route")
    alt_html = ""
    if alt:
        alt_html = f"""
        <div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:8px;padding:12px;margin-top:10px;">
          <div style="font-size:12px;font-weight:600;color:#1d4ed8;margin-bottom:4px;">🗺️ ALTERNATE ROUTE SUGGESTED</div>
          <div style="font-size:14px;color:#1e3a5f;font-weight:500;">{alt.get('road','')}</div>
          <div style="font-size:12px;color:#6b7280;">Distance: {alt.get('distance_km',0)} km · Status: {alt.get('status','')}</div>
        </div>"""

    return f"""
    <div style="font-family:system-ui,sans-serif;padding:4px;">
      {em_html}
      <div style="background:{bg};border:2px solid {clr};border-radius:12px;padding:16px;margin-bottom:10px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <div>
            <div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.06em;">Traffic Status</div>
            <div style="font-size:22px;font-weight:700;color:{clr};">{level}</div>
          </div>
          <div style="text-align:right;">
            <div style="font-size:11px;color:#6b7280;">Congestion Score</div>
            <div style="font-size:28px;font-weight:700;color:{clr};">{congestion.get('congestion_score',0)}<span style="font-size:14px;">/100</span></div>
          </div>
        </div>
        <div style="display:flex;gap:20px;margin-top:12px;flex-wrap:wrap;">
          <div><div style="font-size:11px;color:#6b7280;">Vehicles</div><div style="font-size:18px;font-weight:600;">{congestion.get('vehicle_count',0)}</div></div>
          <div><div style="font-size:11px;color:#6b7280;">Road Occupancy</div><div style="font-size:18px;font-weight:600;">{congestion.get('road_occupancy_pct',0)}%</div></div>
          <div><div style="font-size:11px;color:#6b7280;">Weighted Load</div><div style="font-size:18px;font-weight:600;">{congestion.get('weighted_count',0)}</div></div>
        </div>
        {f'<div style="margin-top:8px;font-size:12px;color:#6b7280;">{bd_items}</div>' if bd_items else ''}
      </div>

      <div style="background:#f0fdf4;border:1px solid #86efac;border-radius:10px;padding:14px;margin-bottom:10px;">
        <div style="font-size:11px;color:#166534;font-weight:600;text-transform:uppercase;letter-spacing:.05em;">Signal Recommendation</div>
        <div style="font-size:20px;font-weight:700;color:#15803d;margin:4px 0;">{signal.get('signal_mode','')}</div>
        <div style="display:flex;gap:16px;flex-wrap:wrap;margin-top:6px;">
          <div><div style="font-size:11px;color:#6b7280;">Green Time</div><div style="font-size:22px;font-weight:700;color:#16a34a;">{signal.get('recommended_green_sec',30)}s</div></div>
          <div><div style="font-size:11px;color:#6b7280;">Adjustment</div><div style="font-size:22px;font-weight:700;color:#15803d;">{signal.get('adjustment_seconds','0s')}</div></div>
        </div>
        <div style="font-size:12px;color:#166534;margin-top:6px;">{signal.get('reason','')}</div>
      </div>

      {phases_html}
      {alt_html}
    </div>"""


def run_signal_tab(image_path, location, progress=gr.Progress()):
    if image_path is None:
        yield "Please upload an image.", "<p>No result yet.</p>"
        return

    progress(0, desc="Signal agent starting...")
    signal_log   = ""
    congestion_r = {}
    signal_r     = {}

    # Enhance image first, then pass path directly to signal agent
    # (congestion.py runs its own YOLO pass internally — no raw_detections needed)
    enhance_r = enhance_image(image_path, OUTPUT_DIR)
    img       = enhance_r.get("enhanced_image_path", image_path)

    signal_log += f"[PREP] Image enhanced (condition: {enhance_r.get('condition_detected','normal')}). Running signal agent...\n"
    signal_log += "-" * 50 + "\n"
    yield signal_log, "<p>Running signal agent...</p>"

    for i, step in enumerate(run_signal_agent(img, [], location)):
        thought, action, result_str = step

        if thought == "__SIGNAL_DONE__":
            try:
                congestion_r = json.loads(action)
                signal_r     = json.loads(result_str)
            except Exception:
                pass
            break

        progress((i + 1) / 6, desc=f"Signal agent: {action}...")
        signal_log += f"\n[THINK] {thought}\n[ACT]   {action}\n"
        if result_str and result_str != "{}":
            signal_log += f"[OBS]   {result_str[:400]}{'...' if len(result_str) > 400 else ''}\n"
        signal_log += "-" * 50 + "\n"

        yield signal_log, "<p>Analysing...</p>"

    signal_log += "\n✅ Signal agent completed."
    result_card = _signal_status_card(congestion_r, signal_r)
    yield signal_log, result_card


# ────────────────────────────────────────────────────────────
# BUILD UI
# ────────────────────────────────────────────────────────────
def build_ui():
    with gr.Blocks(title="TrafficLens AI", theme=gr.themes.Soft()) as demo:

        gr.Markdown("""
# 🚦 TrafficLens AI — Agentic Traffic Management
**Two AI agents working together: Violation Enforcement + Smart Signal Control**
> YOLOv8 · EasyOCR · Ollama (local LLM) · OpenCV · ReportLab · Folium · Gradio · 100% free
        """)

        with gr.Tabs():

            # ── TAB 1: Violation Enforcement ──────────────────────────
            with gr.Tab("🚔 Violation Enforcement"):
                gr.Markdown("Upload a traffic image → Agent detects violations → OCR plate → Risk score → PDF challan")
                with gr.Row():
                    with gr.Column(scale=1):
                        t1_image    = gr.Image(type="filepath", label="Upload traffic image")
                        t1_location = gr.Dropdown(choices=LOCATIONS, value="Unknown", label="Camera location")
                        t1_btn      = gr.Button("Analyze with Enforcement Agent", variant="primary", size="lg")
                    with gr.Column(scale=2):
                        t1_log = gr.Textbox(label="Agent reasoning (live)", lines=14, interactive=False,
                                            placeholder="Agent thoughts stream here...")

                gr.Markdown("### Results")
                with gr.Row():
                    t1_annotated = gr.Image(label="Annotated output", height=300)
                    t1_challan   = gr.File(label="Download e-challan PDF")

                t1_heatmap = gr.HTML(label="Violation heatmap")

                gr.Markdown("### Violation log")
                t1_table  = gr.DataFrame(
                    headers=["plate", "violation_type", "confidence", "risk_level", "timestamp"],
                    label="All violations")
                t1_status = gr.Markdown("Upload an image and click Analyze.")

                t1_btn.click(
                    fn=analyze_image,
                    inputs=[t1_image, t1_location],
                    outputs=[t1_log, t1_annotated, t1_challan, t1_heatmap, t1_table, t1_status]
                )

            # ── TAB 2: Signal Control Agent ───────────────────────────
            with gr.Tab("🚦 Smart Signal Control"):
                gr.Markdown("""
Upload a traffic image → Signal Agent counts vehicles → Measures congestion → Detects emergency vehicles → Recommends optimal signal timing + alternate route
                """)
                with gr.Row():
                    with gr.Column(scale=1):
                        t2_image    = gr.Image(type="filepath", label="Upload traffic image")
                        t2_location = gr.Dropdown(choices=LOCATIONS, value="Unknown", label="Junction / Zone")
                        t2_btn      = gr.Button("Run Signal Control Agent", variant="primary", size="lg")
                    with gr.Column(scale=2):
                        t2_log = gr.Textbox(label="Signal agent reasoning (live)", lines=14, interactive=False,
                                            placeholder="Signal agent reasoning appears here...")

                t2_result = gr.HTML(label="Signal recommendation dashboard")

                t2_btn.click(
                    fn=run_signal_tab,
                    inputs=[t2_image, t2_location],
                    outputs=[t2_log, t2_result]
                )

        gr.Markdown("""
---
**Open-source stack:** YOLOv8n · EasyOCR · Ollama llava/mistral · OpenCV · ReportLab · Folium · Gradio · SQLite
**Two agents:** Enforcement Agent (violations + challan) + Signal Control Agent (congestion + smart signal + emergency priority + alternate route)
        """)

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(share=False, server_name="127.0.0.1", server_port=7860)
