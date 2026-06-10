# 🖼️ Image Generation Agent

> An AI agent that turns text prompts into stunning images using GPU-accelerated Stable Diffusion / FLUX.

## Architecture

```
User Prompt → Prompt Engine (LLM refinement) → Image Generator (diffusers) → Output PNG
```

- **`image_agent.py`** — Main agent orchestration (refine → generate → save)
- **`prompt_engine.py`** — LLM-based prompt refinement (llama.cpp / API)
- **`generator.py`** — GPU-accelerated image generation via `diffusers`
- **`config.py`** — Model selection, device auto-detection, output dir

## Quick Start

```bash
# Setup
bash setup.sh
source venv/bin/activate

# Generate
python image_agent.py "a majestic dragon flying over a futuristic city"
```

## Features

- 🚀 **GPU-accelerated** (CUDA auto-detect, FP16, memory-efficient attention)
- 🧠 **LLM prompt refinement** (local llama.cpp or API) for better generations
- 🔧 **Configurable** — swap models (SDXL, FLUX, SD 1.5) via env var
- 💾 **Automatic saving** with SHA256 filenames to `outputs/`

## Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `MODEL_ID` | `stabilityai/stable-diffusion-xl-base-1.0` | HuggingFace model ID |
| `DEVICE` | auto | `cuda` or `cpu` |
| `OUTPUT_DIR` | `outputs` | Image save directory |

## Requirements

- Python 3.10+
- CUDA-capable GPU with ≥8GB VRAM
- PyTorch with CUDA

## License

MIT
