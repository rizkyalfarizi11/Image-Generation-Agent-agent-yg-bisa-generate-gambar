"""
Image Generation Agent — main entry point.
Pipeline: user prompt → LLM refine → GPU generate → save.
"""
import sys
import config
from generator import ImageGenerator
from prompt_engine import refine_prompt


class ImageAgent:
    """End-to-end agent: prompt refinement → image generation."""

    def __init__(self):
        print("Initializing Image Generation Agent ...")
        self.generator = ImageGenerator()
        self.refine_enabled = True

    def run(self, raw_prompt: str, seed: int | None = None) -> str:
        """Execute full pipeline. Returns saved image path."""
        print(f"Input: {raw_prompt}")

        # Step 1: Refine prompt
        if self.refine_enabled:
            prompt = refine_prompt(raw_prompt)
            print(f"Refined: {prompt}")
        else:
            prompt = raw_prompt

        # Step 2: Generate
        image = self.generator.generate(prompt, seed=seed)

        # Step 3: Save
        import hashlib
        filename = hashlib.sha256(prompt.encode()).hexdigest()[:16] + ".png"
        path = self.generator.save(image, filename)

        return str(path)

    def run_with_custom_prompt(self, raw_prompt: str, refined_prompt: str, seed: int | None = None) -> str:
        """Skip refinement, use pre-refined prompt directly."""
        print(f"Input: {raw_prompt}")
        print(f"Using custom prompt: {refined_prompt}")
        image = self.generator.generate(refined_prompt, seed=seed)

        import hashlib
        filename = hashlib.sha256(refined_prompt.encode()).hexdigest()[:16] + ".png"
        path = self.generator.save(image, filename)
        return str(path)


def main():
    if len(sys.argv) < 2:
        print("Usage: python image_agent.py \"your prompt\" [--seed N]")
        sys.exit(1)

    args = sys.argv[1:]
    seed = None

    if "--seed" in args:
        idx = args.index("--seed")
        seed = int(args[idx + 1])
        args = args[:idx] + args[idx + 2:]

    raw_prompt = " ".join(args)

    agent = ImageAgent()
    path = agent.run(raw_prompt, seed=seed)
    print(f"\n✅ Image saved to: {path}")


if __name__ == "__main__":
    main()
