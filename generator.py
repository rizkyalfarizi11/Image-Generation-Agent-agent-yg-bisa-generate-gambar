"""
GPU-accelerated image generator — Stable Diffusion / FLUX wrapper.
"""
import torch
from diffusers import StableDiffusionXLPipeline, DiffusionPipeline, AutoPipelineForText2Image
from PIL import Image
from pathlib import Path
import config


class ImageGenerator:
    """Thin wrapper around diffusers pipelines for GPU text-to-image."""

    def __init__(self, model_id: str | None = None):
        self.model_id = model_id or config.MODEL_ID
        self.device = config.DEVICE
        self.dtype = torch.float16 if config.USE_FP16 and self.device == "cuda" else torch.float32
        self.pipe = self._load_pipeline()

    def _load_pipeline(self):
        """Load appropriate pipeline based on model id."""
        print(f"Loading {self.model_id} ...")

        kwargs = {
            "torch_dtype": self.dtype,
            "variant": "fp16" if self.dtype == torch.float16 else None,
            "use_safetensors": True,
        }

        # Try SDXL first
        try:
            pipe = StableDiffusionXLPipeline.from_pretrained(self.model_id, **kwargs)
        except Exception:
            # Fallback to generic text2image pipeline
            pipe = AutoPipelineForText2Image.from_pretrained(self.model_id, **kwargs)

        pipe.to(self.device)

        if config.ENABLE_MEMORY_EFFICIENT and self.device == "cuda":
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pipe.enable_attention_slicing()

        if self.device == "cuda":
            pipe.enable_model_cpu_offload()  # VRAM savings

        return pipe

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
    ) -> Image.Image:
        """Generate an image from a text prompt."""
        if seed is not None:
            torch.manual_seed(seed)

        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or config.DEFAULT_NEGATIVE_PROMPT,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps or config.DEFAULT_STEPS,
            guidance_scale=guidance_scale or config.DEFAULT_GUIDANCE_SCALE,
        ).images[0]

        return image

    def save(self, image: Image.Image, filename: str | None = None) -> Path:
        """Save image to output directory. Returns path."""
        if filename is None:
            import uuid
            filename = f"{uuid.uuid4().hex}.png"
        path = config.OUTPUT_DIR / filename
        image.save(path)
        print(f"Saved: {path}")
        return path
