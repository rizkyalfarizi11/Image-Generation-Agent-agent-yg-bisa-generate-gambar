"""
Prompt refinement using a local LLM (via llama.cpp).
"""
import subprocess
import json
import re


# Default system prompt for image-prompt engineering
SYSTEM_PROMPT = (
    "You are an expert prompt engineer for text-to-image models (Stable Diffusion, FLUX). "
    "Rewrite the user's request into a detailed, highly aesthetic image prompt. "
    "Include: subject, style, lighting, colors, composition, mood. "
    "Use vivid descriptive language. Output ONLY the refined prompt, no explanations."
)


def refine_prompt(
    user_input: str,
    model_path: str = "models/llama-2-7b-q4.gguf",
    system_prompt: str | None = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """
    Use llama.cpp to refine a raw user request into a detailed image prompt.
    Falls back to returning the original input if llama.cpp is unavailable.
    """
    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT

    try:
        result = subprocess.run(
            [
                "llama-cli",
                "-m", model_path,
                "--prompt", f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{user_input} [/INST]",
                "--temp", str(temperature),
                "--max-tokens", str(max_tokens),
                "--no-display-prompt",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        refined = result.stdout.strip()

        # Clean any leftover tokens
        refined = re.sub(r"\[INST\].*?\[/INST\]", "", refined, flags=re.DOTALL).strip()
        return refined if refined else user_input

    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        print("Warning: llama.cpp not available, using raw prompt.")
        return user_input


def refine_with_api(
    user_input: str,
    api_url: str = "http://localhost:8080/v1/chat/completions",
    system_prompt: str | None = None,
) -> str:
    """Alternative: refine via OpenAI-compatible API (e.g., llama.cpp server)."""
    import requests

    if system_prompt is None:
        system_prompt = SYSTEM_PROMPT

    try:
        resp = requests.post(
            api_url,
            json={
                "model": "local-model",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input},
                ],
                "max_tokens": 256,
                "temperature": 0.7,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"Warning: API refinement failed ({e}), using raw prompt.")
        return user_input
