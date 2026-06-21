#!/bin/bash
echo "=== TrafficLens AI Setup ==="
echo ""
echo "Step 1: Installing Python dependencies..."
pip install -r requirements.txt --break-system-packages -q

echo ""
echo "Step 2: Downloading YOLOv8n model (auto on first run)..."
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" 2>/dev/null || echo "Will download on first use."

echo ""
echo "Step 3: Installing Ollama (local LLM)..."
if ! command -v ollama &> /dev/null; then
    curl -fsSL https://ollama.ai/install.sh | sh
else
    echo "Ollama already installed."
fi

echo ""
echo "Step 4: Pulling open-source models..."
ollama pull llava     # multimodal vision model (for image reasoning)
ollama pull mistral   # fast text model (fallback)

echo ""
echo "=== Setup complete! ==="
echo "Run: python3 ui/app.py"
echo "Open: http://localhost:7860"
