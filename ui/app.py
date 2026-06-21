"""
TrafficLens AI — Gradio Dashboard
Single environment. Upload image -> Agent thinks live -> All results shown together.
"""
import gradio as gr
import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from agent.brain import run_agent
from db.database import get_all_violations, init_db

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
init_db()

LOCATIONS = [
    "Zone A - MG Road", "Zone B - Anna Nagar",
    "Zone C - Connaught", "Zone D - Juhu Beach",
    "Zone E - Park Street", "Unknown"
]

def analyze_image(image_path, location, progress=gr.Progress()):
    if image_path is None:
        yield ("Please upload an image first.", None, None, None, pd.DataFrame(), "No violations logged yet.")
        return

    agent_log = ""
    annotated_img = None
    challan_path = None

    progress(0, desc="Starting agent...")

    for i, step in enumerate(run_agent(image_path, location)):
        thought, action, result = step

        if thought == "__DONE__":
            annotated_img = action if action and os.path.exists(action) else None
            challan_path = result if result and os.path.exists(result) else None
            break

        progress((i + 1) / 10, desc=f"Agent: {action}...")
        agent_log += f"\n[THINK] {thought}\n[ACT]   {action}\n"
        if result and result != "{}":
            agent_log += f"[OBS]   {result[:300]}{'...' if len(result) > 300 else ''}\n"
        agent_log += "-" * 50 + "\n"

        violations = get_all_violations()
        df = pd.DataFrame(violations) if violations else pd.DataFrame(
            columns=["plate","violation_type","confidence","risk_level","timestamp"])
        heatmap_path = os.path.join(OUTPUT_DIR, "violation_heatmap.html")

        yield (
            agent_log,
            annotated_img,
            challan_path,
            heatmap_path if os.path.exists(heatmap_path) else None,
            df[["plate","violation_type","confidence","risk_level","timestamp"]].head(20) if not df.empty else df,
            f"Total violations logged: {len(violations)}"
        )

    violations = get_all_violations()
    df = pd.DataFrame(violations) if violations else pd.DataFrame(
        columns=["plate","violation_type","confidence","risk_level","timestamp"])
    heatmap_path = os.path.join(OUTPUT_DIR, "violation_heatmap.html")

    yield (
        agent_log + "\n✅ Agent completed analysis.",
        annotated_img,
        challan_path,
        heatmap_path if os.path.exists(heatmap_path) else None,
        df[["plate","violation_type","confidence","risk_level","timestamp"]].head(20) if not df.empty else df,
        f"Total violations logged: {len(violations)}"
    )


def build_ui():
    with gr.Blocks(title="TrafficLens AI", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
# TrafficLens AI — Agentic Traffic Enforcement
**Upload a traffic image → AI Agent reasons → Detects violations → OCR plate → Scores risk → Generates challan**
> Powered by YOLOv8 + EasyOCR + Ollama (local LLM) — 100% free and open-source
        """)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="filepath", label="Upload traffic image")
                location_dd = gr.Dropdown(choices=LOCATIONS, value="Unknown", label="Camera location")
                analyze_btn = gr.Button("Analyze with AI Agent", variant="primary", size="lg")

            with gr.Column(scale=2):
                agent_log_box = gr.Textbox(
                    label="Agent reasoning (live stream)", lines=14,
                    interactive=False,
                    placeholder="Agent thoughts will appear here in real time..."
                )

        gr.Markdown("### Results")
        with gr.Row():
            annotated_out = gr.Image(label="Annotated detection output", height=300)
            challan_out = gr.File(label="Download e-challan PDF")

        heatmap_out = gr.HTML(label="Violation heatmap")

        gr.Markdown("### Violation log")
        log_table = gr.DataFrame(
            headers=["plate","violation_type","confidence","risk_level","timestamp"],
            label="All violations"
        )
        status_text = gr.Markdown("Upload an image and click Analyze.")

        analyze_btn.click(
            fn=analyze_image,
            inputs=[image_input, location_dd],
            outputs=[agent_log_box, annotated_out, challan_out, heatmap_out, log_table, status_text]
        )

        gr.Markdown("""
---
**Open-source stack:** YOLOv8 · EasyOCR · Ollama llava/mistral · OpenCV · ReportLab · Folium · Gradio · SQLite
        """)
    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(share=False, server_name="0.0.0.0", server_port=7860)
