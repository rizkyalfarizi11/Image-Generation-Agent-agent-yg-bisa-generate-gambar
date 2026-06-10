#!/usr/bin/env bash
set -euo pipefail

# ── Image Generation Agent — auto-setup ─────────────────────────
echo "==> Installing system deps (if any)..."
# Uncomment for llama.cpp support:
# sudo apt-get update && sudo apt-get install -y build-essential cmake

echo "==> Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "==> Installing torch (CUDA 12.1)..."
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo "==> Installing diffusers & friends..."
pip install -r requirements.txt

echo "==> Setup complete! Activate with: source venv/bin/activate"
echo "==> Run: python image_agent.py 'a cat in a spaceship'"
