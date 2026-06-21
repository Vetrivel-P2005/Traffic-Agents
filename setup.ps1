# TrafficLens AI Setup for Windows
Write-Host "=== TrafficLens AI Setup (Windows) ===" -ForegroundColor Green

# Step 1: Install dependencies
Write-Host "Step 1: Installing Python packages..." -ForegroundColor Yellow
pip install -r requirements.txt --quiet
Write-Host "Dependencies installed" -ForegroundColor Green

# Step 2: Download YOLOv8 model
Write-Host "Step 2: Downloading YOLOv8n model..." -ForegroundColor Yellow
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" 2>$null
Write-Host "Model downloaded" -ForegroundColor Green

# Step 3: Check Ollama
Write-Host "Step 3: Checking Ollama..." -ForegroundColor Yellow
$hasOllama = Get-Command ollama -ErrorAction SilentlyContinue
if ($hasOllama) {
    Write-Host "Ollama found. Pulling models..." -ForegroundColor Cyan
    ollama pull llava
    ollama pull mistral
    Write-Host "Models ready" -ForegroundColor Green
} else {
    Write-Host "Ollama not installed. Download from https://ollama.com" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== Setup Complete! ===" -ForegroundColor Green
Write-Host "Run: python ui/app.py" -ForegroundColor Cyan
