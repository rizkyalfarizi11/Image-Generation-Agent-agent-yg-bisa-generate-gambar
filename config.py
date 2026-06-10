"""
Configuration for Image Generation Agent.
"""
import os
from pathlib import Path

# ── Model settings ──────────────────────────────────────────────
# SDXL: "stabilityai/stable-diffusion-xl-base-1.0"
# FLUX: "black-forest-labs/FLUX.1-dev"
# SD 1.5: "runwayml/stable-diffusion-v1-5"
MODEL_ID = os.getenv("MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")

# Enable memory-efficient attention (xformers / sdp)
ENABLE_MEMORY_EFFICIENT = os.getenv("ENABLE_MEMORY_EFFICIENT", "1") == "1"

# Use FP16 for VRAM savings
USE_FP16 = os.getenv("USE_FP16", "1") == "1"

# ── Device (auto-detect GPU) ────────────────────────────────────
if os.getenv("DEVICE"):
    DEVICE = os.getenv("DEVICE")
else:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")

# ── Output directory ────────────────────────────────────────────
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Generation defaults ─────────────────────────────────────────
DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, ugly, deformed, bad anatomy, "
    "extra limbs, watermark, text, signature"
)
DEFAULT_STEPS = 30
DEFAULT_GUIDANCE_SCALE = 7.5
