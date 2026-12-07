#!/usr/bin/env python3
"""Optional & shared encoder/utility model downloader for ComfyUI-Wan22-5B-Video-Studio.

Downloads:
  - encoders   : Shared Wan UMT5-XXL FP8 text encoder (umt5_xxl_fp8_e4m3fn_scaled.safetensors)
                 and Wan 2.2 5B VAE (wan2.2_vae.safetensors)
  - seedvr2    : Optional Stage 3 SeedVR2 3B INT8 restoration model + dedicated EMA VAE
  - facerestore: Optional Option D face lock models (inswapper_128.onnx + codeformer-v0.1.0.pth)
  - upscaler   : Optional 2x fallback upscaler (RealESRGAN_x2.pth)

Zero third-party diffusion checkpoints or LoRAs are bundled or promoted. Pick any
Wan 2.2 5B TI2V or Fun-Control diffusion model (.safetensors or .gguf) in Zone 1.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    group: str
    rel_path: str
    url: str
    description: str


MODELS: list[ModelSpec] = [
    # Group: encoders (Shared Wan UMT5-XXL Text Encoder & Wan 2.2 VAE)
    ModelSpec(
        key="umt5_xxl",
        group="encoders",
        rel_path="text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        url="https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        description="Wan UMT5-XXL FP8 text encoder (Zone 1 CLIPLoader, type: wan)",
    ),
    ModelSpec(
        key="wan22_vae",
        group="encoders",
        rel_path="vae/wan2.2_vae.safetensors",
        url="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors",
        description="Wan 2.2 dedicated 5B VAE (Zone 1 VAELoader)",
    ),
    # Group: seedvr2 (Optional Stage 3 SeedVR2 3B INT8 2x AI Restore)
    ModelSpec(
        key="seedvr2_3b_int8",
        group="seedvr2",
        rel_path="diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        url="https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        description="SeedVR2 3B INT8 diffusion restoration model (Stage 3 2x AI Restore)",
    ),
    ModelSpec(
        key="seedvr2_vae",
        group="seedvr2",
        rel_path="vae/seedvr2_ema_vae_fp16.safetensors",
        url="https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors",
        description="SeedVR2 dedicated EMA FP16 VAE (Stage 3)",
    ),
    # Group: facerestore (Optional Option D ReActor + CodeFormer Face Lock)
    ModelSpec(
        key="codeformer",
        group="facerestore",
        rel_path="facerestore_models/codeformer-v0.1.0.pth",
        url="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        description="CodeFormer face restoration weights (Option D Face Lock)",
    ),
    ModelSpec(
        key="inswapper_128",
        group="facerestore",
        rel_path="insightface/inswapper_128.onnx",
        url="https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
        description="InsightFace inswapper_128 ONNX model (Option D ReActorFaceSwap)",
    ),
    # Group: upscaler (Optional 2x Fallback Upscaler)
    ModelSpec(
        key="realesrgan_x2",
        group="upscaler",
        rel_path="upscale_models/RealESRGAN_x2.pth",
        url="https://huggingface.co/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth",
        description="RealESRGAN 2x upscaler base (optional fallback upscaler)",
    ),
]

SPECIALIZED_NOTE = (
    "Note on Diffusion Models, GGUF Quantizations & RIFE Interpolation:\n"
    "  - No diffusion checkpoints or LoRAs are bundled or promoted by this script.\n"
    "    Place any Wan 2.2 5B TI2V (.safetensors in models/diffusion_models/ or .gguf in\n"
    "    models/unet/) and optional Fun-Control 5B checkpoint, then select them in Zone 1.\n"
    "    (Want GGUF Q4-Q8? Swap UNETLoader for UnetLoaderGGUF from ComfyUI-GGUF.)\n"
    "  - RIFE frame interpolation weights (rife49.pth / rife47.pth) auto-download on first run via\n"
    "    ComfyUI-Frame-Interpolation when Stage 2 or Stage 3 is enabled."
)


def detect_models_dir() -> pathlib.Path:
    """Resolve ComfyUI/models relative to ComfyUI/custom_nodes/ComfyUI-Wan22-5B-Video-Studio."""
    here = pathlib.Path(__file__).resolve()
    candidates = [
        here.parents[2] / "models",
        here.parent / "models",
        pathlib.Path.cwd() / "models",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return here.parents[2] / "models"


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KB", "MB", "GB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def download_file(spec: ModelSpec, models_dir: pathlib.Path, force: bool = False) -> None:
    dest = models_dir / spec.rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[SKIP] {spec.key}: already exists at {dest}")
        return

    tmp_path = dest.with_name(dest.name + ".part")
    print(f"[DOWN] {spec.key} -> {dest}")
    print(f"       URL: {spec.url}")

    req = urllib.request.Request(spec.url, headers={"User-Agent": "ComfyUI-Wan22-5B-Video-Studio/2.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out_f:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 256
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100.0
                    print(
                        f"\r       {pct:5.1f}% ({format_bytes(downloaded)} / {format_bytes(total)})",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\r       {format_bytes(downloaded)}", end="", flush=True)
        print()
        tmp_path.replace(dest)
        print(f"[DONE] Saved {dest}")
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        print(f"\n[FAIL] {spec.key}: {exc}", file=sys.stderr)
        raise


def print_catalog(models_dir: pathlib.Path) -> None:
    print(f"Target models directory: {models_dir}\n")
    current_group = None
    for m in MODELS:
        if m.group != current_group:
            current_group = m.group
            print(f"[{current_group.upper()}]")
        exists = (models_dir / m.rel_path).exists()
        status = "INSTALLED" if exists else "missing"
        print(f"  - {m.key:16s} [{status:9s}] -> {m.rel_path}")
        print(f"    {m.description}")
        print(f"    {m.url}")
    print("\n" + SPECIALIZED_NOTE)


def interactive_select(models_dir: pathlib.Path, force: bool) -> int:
    print("=== Wan 2.2 5B Video Studio — Shared Encoder & Optional Upscaler Downloader ===")
    print(f"Models directory: {models_dir}\n")
    print("Choose a group to download:")
    print("  1. encoders    — Shared Wan UMT5-XXL text encoder and Wan 2.2 VAE")
    print("  2. seedvr2     — Optional Stage 3 SeedVR2 3B INT8 + EMA VAE")
    print("  3. facerestore — Optional Option D ReActor (inswapper_128) + CodeFormer")
    print("  4. upscaler    — Optional 2x RealESRGAN fallback upscaler")
    print("  5. all         — Download all 7 models above")
    print("  6. list        — Show status & URLs only")
    print("  0. exit\n")

    choice = input("Enter choice [0-6]: ").strip()
    mapping = {
        "1": "encoders",
        "2": "seedvr2",
        "3": "facerestore",
        "4": "upscaler",
        "5": "all",
    }
    if choice == "0" or not choice:
        return 0
    if choice == "6":
        print_catalog(models_dir)
        return 0
    if choice not in mapping:
        print(f"Invalid selection: {choice}", file=sys.stderr)
        return 1

    group = mapping[choice]
    selected = MODELS if group == "all" else [m for m in MODELS if m.group == group]
    for spec in selected:
        download_file(spec, models_dir, force=force)
    print("\n" + SPECIALIZED_NOTE)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download shared Wan 2.2 5B encoders/VAE and optional Stage 3 upscaler for ComfyUI-Wan22-5B-Video-Studio."
    )
    parser.add_argument(
        "--models-dir",
        type=pathlib.Path,
        default=None,
        help="Path to ComfyUI/models directory (auto-detected by default).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all models, target paths, URLs, and local status without downloading.",
    )
    parser.add_argument(
        "--group",
        choices=["encoders", "seedvr2", "facerestore", "upscaler", "all"],
        default=None,
        help="Download all models in the specified group.",
    )
    parser.add_argument(
        "--item",
        action="append",
        choices=[m.key for m in MODELS],
        default=None,
        help="Download specific model key(s). Can be repeated.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the target file already exists.",
    )
    args = parser.parse_args(argv)

    models_dir = args.models_dir.resolve() if args.models_dir else detect_models_dir()

    if args.list:
        print_catalog(models_dir)
        return 0

    if not args.group and not args.item:
        return interactive_select(models_dir, force=args.force)

    targets: list[ModelSpec] = []
    if args.group:
        if args.group == "all":
            targets.extend(MODELS)
        else:
            targets.extend(m for m in MODELS if m.group == args.group)
    if args.item:
        by_key = {m.key: m for m in MODELS}
        for k in args.item:
            if by_key[k] not in targets:
                targets.append(by_key[k])

    for spec in targets:
        download_file(spec, models_dir, force=args.force)
    print("\n" + SPECIALIZED_NOTE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
