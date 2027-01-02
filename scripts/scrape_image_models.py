#!/usr/bin/env python3
"""
Scraper for popular open-weight image generation models from Hugging Face.
Fetches model metadata (downloads, release date, license) and pairs it with
architecture-specific VRAM, RAM offload, and GPU compute requirements.
Outputs llmfit-core/data/image_models.json consumable by llmfit-core's image.rs.

Uses only Python standard library (urllib, json, argparse).

Usage:
  python3 scripts/scrape_image_models.py
  python3 scripts/scrape_image_models.py --offline
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HF_API = "https://huggingface.co/api/models"

# Curated open-weight image generation models with architecture-grounded specs.
# VRAM figures include model weights + text encoders (CLIP/T5) + VAE + latent/activation
# buffer at the model's default resolution.
TARGET_IMAGE_MODELS = [
    {
        "name": "black-forest-labs/FLUX.1-schnell",
        "architecture": "Flux",
        "parameter_count": "12B",
        "parameters_b": 12.0,
        "vram_fp16_gb": 24.5,
        "vram_fp8_gb": 14.5,
        "vram_q4_gb": 9.5,
        "ram_offload_gb": 28.0,
        "default_resolution": "1024x1024",
        "default_steps": 4,
        "tflops_per_step_1024": 12.5,
        "providers": ["ComfyUI", "Forge", "Diffusers"],
        "license": "Apache-2.0",
        "use_case": "Fast high-quality generation (4-step distilled)",
        "fallback_downloads": 2500000,
        "fallback_release_date": "2024-08-01",
    },
    {
        "name": "black-forest-labs/FLUX.1-dev",
        "architecture": "Flux",
        "parameter_count": "12B",
        "parameters_b": 12.0,
        "vram_fp16_gb": 24.5,
        "vram_fp8_gb": 14.5,
        "vram_q4_gb": 9.5,
        "ram_offload_gb": 28.0,
        "default_resolution": "1024x1024",
        "default_steps": 28,
        "tflops_per_step_1024": 12.5,
        "providers": ["ComfyUI", "Forge", "Diffusers"],
        "license": "FLUX.1-dev-non-commercial",
        "use_case": "Flagship photorealistic & prompt adherence",
        "fallback_downloads": 3800000,
        "fallback_release_date": "2024-08-01",
    },
    {
        "name": "stabilityai/stable-diffusion-3.5-large",
        "architecture": "SD3.5",
        "parameter_count": "8.1B",
        "parameters_b": 8.1,
        "vram_fp16_gb": 18.5,
        "vram_fp8_gb": 11.5,
        "vram_q4_gb": 7.5,
        "ram_offload_gb": 22.0,
        "default_resolution": "1024x1024",
        "default_steps": 28,
        "tflops_per_step_1024": 9.0,
        "providers": ["ComfyUI", "Forge", "Diffusers"],
        "license": "Stability-AI-Community",
        "use_case": "Typography, complex scenes & multi-subject",
        "fallback_downloads": 950000,
        "fallback_release_date": "2024-10-22",
    },
    {
        "name": "stabilityai/stable-diffusion-3.5-large-turbo",
        "architecture": "SD3.5",
        "parameter_count": "8.1B",
        "parameters_b": 8.1,
        "vram_fp16_gb": 18.5,
        "vram_fp8_gb": 11.5,
        "vram_q4_gb": 7.5,
        "ram_offload_gb": 22.0,
        "default_resolution": "1024x1024",
        "default_steps": 4,
        "tflops_per_step_1024": 9.0,
        "providers": ["ComfyUI", "Forge", "Diffusers"],
        "license": "Stability-AI-Community",
        "use_case": "Fast 4-step SD3.5 generation",
        "fallback_downloads": 420000,
        "fallback_release_date": "2024-10-22",
    },
    {
        "name": "stabilityai/stable-diffusion-3.5-medium",
        "architecture": "SD3.5",
        "parameter_count": "2.5B",
        "parameters_b": 2.5,
        "vram_fp16_gb": 9.5,
        "vram_fp8_gb": 6.5,
        "vram_q4_gb": 4.8,
        "ram_offload_gb": 14.0,
        "default_resolution": "1024x1024",
        "default_steps": 28,
        "tflops_per_step_1024": 4.2,
        "providers": ["ComfyUI", "Forge", "Diffusers"],
        "license": "Stability-AI-Community",
        "use_case": "Balanced mid-VRAM MMDiT generation",
        "fallback_downloads": 610000,
        "fallback_release_date": "2024-10-29",
    },
    {
        "name": "stabilityai/stable-diffusion-xl-base-1.0",
        "architecture": "SDXL",
        "parameter_count": "3.5B",
        "parameters_b": 3.5,
        "vram_fp16_gb": 8.0,
        "vram_fp8_gb": 5.5,
        "vram_q4_gb": None,
        "ram_offload_gb": 12.0,
        "default_resolution": "1024x1024",
        "default_steps": 30,
        "tflops_per_step_1024": 3.4,
        "providers": ["ComfyUI", "Automatic1111", "Forge", "Diffusers"],
        "license": "OpenRAIL++",
        "use_case": "Broad ecosystem, LoRAs & ControlNet",
        "fallback_downloads": 6200000,
        "fallback_release_date": "2023-07-26",
    },
    {
        "name": "stabilityai/sdxl-turbo",
        "architecture": "SDXL",
        "parameter_count": "3.5B",
        "parameters_b": 3.5,
        "vram_fp16_gb": 7.5,
        "vram_fp8_gb": 5.2,
        "vram_q4_gb": None,
        "ram_offload_gb": 12.0,
        "default_resolution": "512x512",
        "default_steps": 4,
        "tflops_per_step_1024": 3.4,
        "providers": ["ComfyUI", "Automatic1111", "Forge", "Diffusers"],
        "license": "Stability-AI-Non-Commercial",
        "use_case": "Real-time / interactive 1-4 step synthesis",
        "fallback_downloads": 1800000,
        "fallback_release_date": "2023-11-28",
    },
    {
        "name": "RunDiffusion/Juggernaut-XL-v9",
        "architecture": "SDXL",
        "parameter_count": "3.5B",
        "parameters_b": 3.5,
        "vram_fp16_gb": 8.0,
        "vram_fp8_gb": 5.5,
        "vram_q4_gb": None,
        "ram_offload_gb": 12.0,
        "default_resolution": "1024x1024",
        "default_steps": 25,
        "tflops_per_step_1024": 3.4,
        "providers": ["ComfyUI", "Automatic1111", "Forge", "Diffusers"],
        "license": "OpenRAIL++",
        "use_case": "Photorealistic portraits & cinematic scenes",
        "fallback_downloads": 850000,
        "fallback_release_date": "2024-02-19",
    },
    {
        "name": "cagliostrolab/animagine-xl-3.1",
        "architecture": "SDXL",
        "parameter_count": "3.5B",
        "parameters_b": 3.5,
        "vram_fp16_gb": 8.0,
        "vram_fp8_gb": 5.5,
        "vram_q4_gb": None,
        "ram_offload_gb": 12.0,
        "default_resolution": "1024x1024",
        "default_steps": 28,
        "tflops_per_step_1024": 3.4,
        "providers": ["ComfyUI", "Automatic1111", "Forge", "Diffusers"],
        "license": "Fair-AI-Public-1.0-SD",
        "use_case": "Anime & illustration generation",
        "fallback_downloads": 740000,
        "fallback_release_date": "2024-03-13",
    },
    {
        "name": "playgroundai/playground-v2.5-1024px-aesthetic",
        "architecture": "SDXL",
        "parameter_count": "3.5B",
        "parameters_b": 3.5,
        "vram_fp16_gb": 8.0,
        "vram_fp8_gb": 5.5,
        "vram_q4_gb": None,
        "ram_offload_gb": 12.0,
        "default_resolution": "1024x1024",
        "default_steps": 25,
        "tflops_per_step_1024": 3.4,
        "providers": ["ComfyUI", "Automatic1111", "Diffusers"],
        "license": "Playground-v2.5-Community",
        "use_case": "High-aesthetic commercial & design visuals",
        "fallback_downloads": 920000,
        "fallback_release_date": "2024-02-23",
    },
    {
        "name": "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
        "architecture": "DiT",
        "parameter_count": "0.6B",
        "parameters_b": 0.6,
        "vram_fp16_gb": 6.5,
        "vram_fp8_gb": 4.2,
        "vram_q4_gb": 3.2,
        "ram_offload_gb": 10.0,
        "default_resolution": "1024x1024",
        "default_steps": 20,
        "tflops_per_step_1024": 2.4,
        "providers": ["ComfyUI", "Diffusers"],
        "license": "OpenRAIL++",
        "use_case": "Lightweight DiT 1024px+ generation",
        "fallback_downloads": 310000,
        "fallback_release_date": "2024-04-01",
    },
    {
        "name": "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "architecture": "DiT",
        "parameter_count": "1.6B",
        "parameters_b": 1.6,
        "vram_fp16_gb": 6.0,
        "vram_fp8_gb": 4.0,
        "vram_q4_gb": None,
        "ram_offload_gb": 10.0,
        "default_resolution": "1024x1024",
        "default_steps": 20,
        "tflops_per_step_1024": 1.8,
        "providers": ["ComfyUI", "Diffusers"],
        "license": "Apache-2.0",
        "use_case": "Ultra-fast linear-attention 1K/4K synthesis",
        "fallback_downloads": 280000,
        "fallback_release_date": "2024-11-18",
    },
    {
        "name": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "architecture": "SD1.5",
        "parameter_count": "0.9B",
        "parameters_b": 0.9,
        "vram_fp16_gb": 4.0,
        "vram_fp8_gb": None,
        "vram_q4_gb": None,
        "ram_offload_gb": 8.0,
        "default_resolution": "512x512",
        "default_steps": 20,
        "tflops_per_step_1024": 1.1,
        "providers": ["ComfyUI", "Automatic1111", "Forge", "Diffusers"],
        "license": "CreativeML-OpenRAIL-M",
        "use_case": "Low-VRAM baseline, ControlNet & DreamBooth",
        "fallback_downloads": 8500000,
        "fallback_release_date": "2022-10-20",
    },
    {
        "name": "Lykon/dreamshaper-8",
        "architecture": "SD1.5",
        "parameter_count": "0.9B",
        "parameters_b": 0.9,
        "vram_fp16_gb": 4.0,
        "vram_fp8_gb": None,
        "vram_q4_gb": None,
        "ram_offload_gb": 8.0,
        "default_resolution": "512x512",
        "default_steps": 25,
        "tflops_per_step_1024": 1.1,
        "providers": ["ComfyUI", "Automatic1111", "Forge", "Diffusers"],
        "license": "CreativeML-OpenRAIL-M",
        "use_case": "Low-VRAM stylized & photorealistic 512px",
        "fallback_downloads": 1900000,
        "fallback_release_date": "2023-07-31",
    },
]


def fetch_hf_metadata(repo_id: str, token: str | None) -> dict | None:
    url = f"{HF_API}/{repo_id}"
    headers = {"User-Agent": "llmfit-image-scraper/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return None


def load_existing_catalog(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {entry["name"]: entry for entry in data if isinstance(entry, dict) and "name" in entry}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def build_catalog(offline: bool, token: str | None, existing: dict[str, dict] | None = None) -> list[dict]:
    entries = []
    failed_fetches = []
    existing = existing or {}
    for spec in TARGET_IMAGE_MODELS:
        repo_id = spec["name"]
        provider = repo_id.split("/")[0] if "/" in repo_id else "community"
        prev = existing.get(repo_id, {})
        downloads = spec["fallback_downloads"]
        release_date = spec["fallback_release_date"]

        if not offline:
            meta = fetch_hf_metadata(repo_id, token)
            if meta:
                if isinstance(meta.get("downloads"), int):
                    downloads = meta["downloads"]
                created_at = meta.get("createdAt")
                if isinstance(created_at, str) and len(created_at) >= 10:
                    release_date = created_at[:10]
            else:
                failed_fetches.append(repo_id)
                if isinstance(prev.get("downloads"), int):
                    downloads = prev["downloads"]
                if isinstance(prev.get("release_date"), str):
                    release_date = prev["release_date"]

        entries.append(
            {
                "name": repo_id,
                "provider": provider,
                "architecture": spec["architecture"],
                "parameter_count": spec["parameter_count"],
                "parameters_b": spec["parameters_b"],
                "vram_fp16_gb": spec["vram_fp16_gb"],
                "vram_fp8_gb": spec["vram_fp8_gb"],
                "vram_q4_gb": spec["vram_q4_gb"],
                "ram_offload_gb": spec["ram_offload_gb"],
                "default_resolution": spec["default_resolution"],
                "default_steps": spec["default_steps"],
                "tflops_per_step_1024": spec["tflops_per_step_1024"],
                "providers": spec["providers"],
                "license": spec["license"],
                "use_case": spec["use_case"],
                "downloads": downloads,
                "release_date": release_date,
            }
        )
    if failed_fetches:
        print(
            f"Warning: failed to refresh {len(failed_fetches)} model(s) from HuggingFace "
            f"(preserved existing metadata): {', '.join(failed_fetches)}",
            file=sys.stderr,
        )
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Scrape image generation models for llmfit")
    parser.add_argument("--offline", action="store_true", help="Use fallback metadata without hitting HuggingFace API")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent.parent / "llmfit-core" / "data" / "image_models.json"),
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    existing = {} if args.offline else load_existing_catalog(out_path)
    entries = build_catalog(offline=args.offline, token=args.token, existing=existing)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} image models to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
