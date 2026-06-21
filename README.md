# TrafficLens AI — Agentic Traffic Violation Detection

## 100% Free & Open-Source Stack
| Component | Tool | Cost |
|-----------|------|------|
| Object detection | YOLOv8n (Ultralytics) | Free |
| License plate OCR | EasyOCR | Free |
| Agent brain (LLM) | Ollama + llava + mistral | Free, runs locally |
| Image enhancement | OpenCV | Free |
| PDF challan | ReportLab | Free |
| Violation heatmap | Folium | Free |
| Dashboard UI | Gradio | Free |
| Database | SQLite | Free |

## Quick Start
```bash
cd trafficlens
bash setup.sh         # installs everything
python3 ui/app.py     # launches dashboard at http://localhost:7860
```

## Project Structure
```
trafficlens/
├── agent/
│   └── brain.py          # Agentic ReAct loop (LLM + rule-based fallback)
├── tools/
│   ├── enhance.py        # Image enhancement (CLAHE, dehaze, deblur)
│   ├── detector.py       # YOLOv8 violation detection
│   ├── ocr_plate.py      # EasyOCR license plate reader
│   ├── risk_scorer.py    # Risk scoring engine
│   ├── challan.py        # PDF e-challan generator
│   └── heatmap.py        # Folium violation heatmap
├── db/
│   └── database.py       # SQLite offender database
├── ui/
│   └── app.py            # Gradio streaming dashboard
├── outputs/              # Generated images, PDFs, heatmaps
├── setup.sh              # One-command setup
└── requirements.txt
```

## How the Agent Works
The agent follows a ReAct (Reason + Act) loop:
1. **Observe** — sees the traffic image
2. **Think** — reasons about what to do next (shown live in UI)
3. **Act** — calls a tool (enhance / detect / ocr / lookup / score / challan / heatmap)
4. **Observe result** — reads tool output
5. **Think again** — decides next tool or finishes

If Ollama is running → uses llava (vision LLM) for reasoning
If Ollama is not running → uses built-in rule-based fallback agent (no LLM needed)

## Unique Features vs Existing Systems
- Agent THINKS before acting — shown live in UI
- Weather-adaptive image enhancement (auto-detects night/fog/blur)
- Repeat offender detection via plate history
- Context-aware risk scoring (time + location + violation type)
- Auto PDF e-challan with annotated image evidence
- Live violation heatmap across sessions
