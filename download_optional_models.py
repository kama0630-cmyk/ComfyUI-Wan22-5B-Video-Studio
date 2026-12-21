#!/usr/bin/env python3
"""Reference & optional model downloader for ComfyUI-Wan22-5B-Video-Studio (V3.0.0).

Downloads:
  - required     : Default Mode 1 + Stage 1/2 + Option D starter set (8 models:
                   encoders + base + fastwan + preview + interpolation + facerestore)
  - encoders     : Shared Wan UMT5-XXL FP8 text encoder & Wan 2.2 5B VAE
  - base         : Reference Wan 2.2 5B TI2V FP16 checkpoint ([M1-1], freely swappable)
  - fastwan      : FastWan 10-step acceleration LoRA ([1-4], freely swappable)
  - preview      : TAEW 2.2 ultra-fast Stage 1 preview decoder (taew2_2.pth)
  - interpolation: Official Comfy-Org Core RIFE 4.26 safetensors (Stage 2/3 48fps)
  - facerestore  : Option D face lock models (inswapper_128.onnx + codeformer-v0.1.0.pth)
  - deflicker    : Optional Option F RAFT Large optical flow safetensors (VideoDeflicker)
  - audio        : Optional Option G ACE-Step 1.5 Turbo AIO (MIT AI BGM checkpoint)
  - funcontrol   : Optional Mode 2 FunControl 5B GGUF Q8_0 model ([M2-1])
  - seedvr2      : Optional Stage 3 SeedVR2 3B INT8 restoration model + dedicated EMA VAE
  - upscaler     : Optional 2x fallback upscaler (RealESRGAN_x2.pth)
  - all          : All 14 models above

Using your own Wan 2.2 5B checkpoint (FP16/FP8/GGUF/fine-tune) or LoRA?
Main checkpoints ([M1-1], [M2-1]) and LoRAs ([1-4]) are recommended defaults, not
mandatory — skip 'base'/'fastwan'/'funcontrol' and select your own files directly.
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
    # Group: base (Reference Mode 1 TI2V 5B FP16 checkpoint — freely swappable)
    ModelSpec(
        key="wan22_ti2v_5b",
        group="base",
        rel_path="diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
        url="https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
        description="Reference Wan 2.2 5B TI2V FP16 checkpoint ([M1-1], 9.5 GB)",
    ),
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
    # Group: fastwan (Default Zone 1 10-step FastWan LoRA)
    ModelSpec(
        key="fastwan_lora",
        group="fastwan",
        rel_path="loras/wan5b/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors",
        url="https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors",
        description="Wan 2.2 5B FastWan FullAttn 10-step acceleration LoRA (Zone 1 Power Lora Loader)",
    ),
    # Group: preview (Stage 1 TAEW ultra-fast preview decoder)
    ModelSpec(
        key="taew2_2",
        group="preview",
        rel_path="vae_approx/taew2_2.pth",
        url="https://huggingface.co/lightx2v/Autoencoders/resolve/main/taew2_2.pth",
        description="TAEW 2.2 ultra-fast Stage 1 preview decoder (Zone 3 BlehTAEVideoDecode)",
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
    # Group: funcontrol (Optional Mode 2 FunControl 5B GGUF Q8_0)
    ModelSpec(
        key="funcontrol_q8",
        group="funcontrol",
        rel_path="unet/Wan2.2-Fun-5B-Control-Q8_0.gguf",
        url="https://huggingface.co/QuantStack/Wan2.2-Fun-5B-Control-GGUF/resolve/main/Wan2.2-Fun-5B-Control-Q8_0.gguf",
        description="Mode 2 FunControl 5B GGUF Q8_0 checkpoint ([M2-1], 5.2 GB)",
    ),
    # Group: interpolation (Core ComfyUI 0.49+ RIFE 4.26 safetensors)
    ModelSpec(
        key="rife_v426",
        group="interpolation",
        rel_path="frame_interpolation/rife_v4.26.safetensors",
        url="https://huggingface.co/Comfy-Org/frame_interpolation/resolve/main/frame_interpolation/rife_v4.26.safetensors",
        description="Official Comfy-Org Core RIFE v4.26 safetensors (Stage 2/3 24->48fps)",
    ),
    # Group: deflicker (Optional Option F RAFT Large optical flow safetensors)
    ModelSpec(
        key="raft_large",
        group="deflicker",
        rel_path="optical_flow/raft_large_C_T_SKHT_V2-ff5fadd5.safetensors",
        url="https://huggingface.co/Comfy-Org/void-model/resolve/main/optical_flow/raft_large_C_T_SKHT_V2-ff5fadd5.safetensors",
        description="Official Comfy-Org RAFT Large optical flow weights (Option F VideoDeflicker)",
    ),
    # Group: audio (Optional Option G ACE-Step 1.5 Turbo AIO — MIT)
    ModelSpec(
        key="ace_step_15",
        group="audio",
        rel_path="checkpoints/ace_step_1.5_turbo_aio.safetensors",
        url="https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files/resolve/main/checkpoints/ace_step_1.5_turbo_aio.safetensors",
        description="ACE-Step 1.5 Turbo All-in-One checkpoint (MIT, Option G AI BGM, 9.3 GB)",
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

REQUIRED_GROUPS = {"encoders", "base", "fastwan", "preview", "interpolation", "facerestore"}

SPECIALIZED_NOTE = (
    "Note on Custom Models, GGUF Quantizations, LoRAs & Core RIFE 4.26:\n"
    "  - The 'base' (wan2.2_ti2v_5B_fp16), 'funcontrol', and 'fastwan' models are verified\n"
    "    reference defaults, NOT mandatory. Already have your own Wan 2.2 5B FP16/FP8/GGUF or\n"
    "    LoRAs? Close (X) ComfyUI's Missing Models popup and pick yours in [M1-1]/[M2-1]/[1-4].\n"
    "    (Want GGUF Q4-Q8 in Mode 1? Swap [M1-1] UNETLoader for UnetLoaderGGUF.)\n"
    "    (No Fast LoRA? Simply click the 'High Quality' LED card on [2-0] Preset Deck!)\n"
    "  - Core FrameInterpolate (rife_v4.26.safetensors) removes the need for external RIFE node packs.\n"
    "  - DWPose TorchScript weights auto-download on first Mode 2 run."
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

    req = urllib.request.Request(spec.url, headers={"User-Agent": "ComfyUI-Wan22-5B-Video-Studio/3.0"})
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


def resolve_group_specs(group: str) -> list[ModelSpec]:
    if group == "all":
        return list(MODELS)
    if group == "required":
        return [m for m in MODELS if m.group in REQUIRED_GROUPS]
    return [m for m in MODELS if m.group == group]


def interactive_select(models_dir: pathlib.Path, force: bool) -> int:
    print("=== Wan 2.2 5B Video Studio — Model Downloader (V3.0.0) ===")
    print(f"Models directory: {models_dir}\n")
    print("Choose a group to download:")
    print("  1. required      — Default Mode 1 + Stage 1/2 + Option D starter set (8 models)")
    print("  2. encoders      — Shared Wan UMT5-XXL text encoder and Wan 2.2 VAE")
    print("  3. base          — Reference Wan 2.2 5B TI2V FP16 checkpoint ([M1-1])")
    print("  4. fastwan       — Default FastWan FullAttn 10-step acceleration LoRA")
    print("  5. preview       — Stage 1 TAEW ultra-fast preview decoder (taew2_2.pth)")
    print("  6. interpolation — Official Comfy-Org Core RIFE v4.26 safetensors (Stage 2/3)")
    print("  7. facerestore   — Option D ReActor (inswapper_128) + CodeFormer")
    print("  8. deflicker     — Optional Option F RAFT Large optical flow (VideoDeflicker)")
    print("  9. audio         — Optional Option G ACE-Step 1.5 Turbo AIO (MIT AI BGM)")
    print(" 10. funcontrol    — Optional Mode 2 FunControl 5B GGUF Q8_0 ([M2-1])")
    print(" 11. seedvr2       — Optional Stage 3 SeedVR2 3B INT8 + EMA VAE")
    print(" 12. upscaler      — Optional 2x RealESRGAN fallback upscaler")
    print(" 13. all           — Download all 14 models above")
    print(" 14. list          — Show status & URLs only")
    print("  0. exit\n")

    choice = input("Enter choice [0-14]: ").strip()
    mapping = {
        "1": "required",
        "2": "encoders",
        "3": "base",
        "4": "fastwan",
        "5": "preview",
        "6": "interpolation",
        "7": "facerestore",
        "8": "deflicker",
        "9": "audio",
        "10": "funcontrol",
        "11": "seedvr2",
        "12": "upscaler",
        "13": "all",
    }
    if choice == "0" or not choice:
        return 0
    if choice == "14":
        print_catalog(models_dir)
        return 0
    if choice not in mapping:
        print(f"Invalid selection: {choice}", file=sys.stderr)
        return 1

    group = mapping[choice]
    for spec in resolve_group_specs(group):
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
        choices=["required", "encoders", "base", "fastwan", "preview", "interpolation", "facerestore", "deflicker", "audio", "funcontrol", "seedvr2", "upscaler", "all"],
        default=None,
        help="Download all models in the specified group ('required' fetches all 8 default-run files).",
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
        targets.extend(resolve_group_specs(args.group))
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
