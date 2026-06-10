#!/usr/bin/env python3
"""
Demo: Image Generation Agent — generate from a text prompt.
Usage: python demo.py [prompt]
"""
import sys
sys.path.insert(0, "..")

from image_agent import ImageAgent


def main():
    prompt = " ".join(sys.argv[1:]) or "a serene cyberpunk city at night, neon lights reflecting on wet streets, cinematic lighting"

    print("╔══════════════════════════════════════════╗")
    print("║   Image Generation Agent — Demo          ║")
    print("╚══════════════════════════════════════════╝")
    print(f"Prompt: {prompt}")

    agent = ImageAgent()
    path = agent.run(prompt)

    print(f"\n✅ Generated image: {path}")
    print("   Open the file to view it.")


if __name__ == "__main__":
    main()
