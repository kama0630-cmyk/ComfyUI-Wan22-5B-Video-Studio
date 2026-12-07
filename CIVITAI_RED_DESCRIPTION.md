# Wan 2.2 5B Video Studio V2.1 — 1:1 Full-Spec FastWan, Face Lock, SeedVR2 3B 2x & GPU DWPose

**v2.1.0 Release** — Strict **1:1 full-spec studio parity** (`workflows/Wan22_Video_Studio_v2.1.json`, `69 nodes / 11 groups`, full `6460×3470` spacing with 5 built-in Zone Scrollbooks). Runs on **any Wan 2.2 5B-capable GPU (8GB–12GB+ VRAM)** (drop `[2-8] target_megapixels` to `0.50` on 8GB cards). Ships with **`FastWan 0.70` (10 steps / CFG 1.0 / `WanVideoNAG` / `SageAttention 2` / `TAEW` Stage 1 preview / Stage 2 `48fps` + `Option D` ReActor + SmartFaceBlend ON)** and **Mode 2 (`FunControl GGUF Q8_0`), Options A/B/C, Stage 3 (`SeedVR2 3B 2x`) muted/bypassed by default**.  
*(Verification Environment: Tested and verified on NVIDIA RTX 3080 Ti 12GB VRAM.)*

![Wan 2.2 5B Video Studio V2.1](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/banner_wan22_video_studio.png)

## Visual Quick-Start (Zero-Error Setup)

![Visual Quick-Start Cheat Sheet](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_3_visual_quickstart.png)

## What's New in V2.1.0 (Full-Spec 1:1 Parity)
* **`FastWan` 10-Step Boost + `WanVideoNAG` + `TAEW` Stage 1 Preview**: Matches our production studio defaults (`FastWanFullAttn 0.70`, `10 steps / CFG 1.0 / euler`, `SageAttention 2`, `BlehModelPatchFastTerminate`, and instant `taew2_2.pth` Stage 1 decoding) with `PrimitiveStringMultiline` direct English prompting in `[2-5]`.
* **`0.90MP` Area Auto-Ratio & `5s` (`121f`) Default**: `[2-8] ImageScaleToTotalPixels` (`0.90MP`, `align=32`) + `[2-9]`/`[2-10b]` `4n+1` frame formula scale any portrait, square, or `16:9` photo cleanly (`704×1280`, `960×960`, `1280×736`). Unlink `start_image` on `[M1-3]` anytime for Text-to-Video.
* **Option D Face Identity Lock + Anti-Ghosting (`ReActor + CodeFormer + SmartFaceBlend`)**: Active by default in Stage 2 (`48fps`) and Stage 3 (`2x`). Built-in `Wan22StudioSmartFaceBlend` evaluates 3D head pose (`Yaw/Pitch/Roll`), eye blinks (`EAR`), and detection score per frame so sharp head turns, closed eyes, and hair occlusion smoothly keep native frames with **zero face ghosting**. *(Backward-compatible `v2.0.x` helper nodes stay registered in Python.)*
* **Stage 3: `SeedVR2 3B INT8` 2x Temporal AI Restore**: Toggle **Stage 3 ON alone** in `[2-2]` with a fixed seed to skip upstream stages via cache and run `2.0x` temporal diffusion restoration + CIELAB color alignment + single-pass `RIFE 4.9` (`48fps`).
* **Mode 2: `GGUF Q8_0` FunControl + PyTorch GPU `DWPose` (`~18.2ms/f`) + Silent-Safe Audio**: `Wan2.2-Fun-5B-Control-Q8_0.gguf` + `yolox_l.torchscript.pt` on CUDA GPU (`73f` in `20.1s` vs `~305s` CPU), with `VHS_LoadVideo.audio` unlinked by default so silent driving MP4s never crash `ffmpeg`.

![Option D Face Lock & SeedVR2 3B 2x Restore](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_1_stage_pipeline.png)

![0.90MP Wide Auto-Ratio + SeedVR2 2x & GPU DWPose FunControl](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_2_autoratio_and_funcontrol.png)

## Installation, Models & Custom Model Swaps
* **1-Click Install (ComfyUI-Manager / Comfy Registry)**: Search **`Wan 2.2 5B Video Studio`** or run `comfy node install wan22-5b-video-studio`, drag [`Wan22_Video_Studio_v2.1.json`](https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/blob/main/workflows/Wan22_Video_Studio_v2.1.json) onto ComfyUI, and click **`Install Missing Custom Nodes`**.
* **Community Packs Used**: `rgthree-comfy`, `ComfyUI-VideoHelperSuite`, `ComfyUI-KJNodes`, `ComfyUI-Easy-Use`, `ComfyUI-bleh`, `ComfyUI-Custom-Scripts`, `ComfyUI_essentials`, `ComfyUI-Frame-Interpolation`, `ComfyUI-ReActor`, and optional `comfyui_controlnet_aux`, `ComfyUI-GGUF` (Mode 2).
* **Built-In Model Links (`properties.models` + Zone Scrollbooks)**: Dropping the JSON triggers ComfyUI's 1-click Missing Models dialog, and Zones 1/2/4 include clickable direct Hugging Face / GitHub links for all 10 models (`wan2.2_ti2v_5B_fp16`, `umt5_xxl_fp8`, `wan2.2_vae`, `FastWan` LoRA, `taew2_2.pth`, `inswapper_128`, `codeformer`, `Fun-5B-Control-Q8_0.gguf`, `SeedVR2 3B INT8 + EMA VAE`).
* **Using Your Own Model or LoRA?**: Main checkpoints (`[M1-1]`, `[M2-1]`) and LoRAs (`[1-4]`) are verified defaults, **NOT mandatory** — close (`X`) the Missing Models popup and pick any Wan 2.2 5B FP16/FP8/fine-tune in `[M1-1]` (or swap to `UnetLoaderGGUF` for GGUF), or change `[1-4]` LoRAs (no FastWan = `20 steps / CFG 5.0 / uni_pc` + Option A).
* **1-Command Downloader (from GitHub)**: `python download_optional_models.py --group required` (downloads the 7 default starter files; also `encoders`, `base`, `fastwan`, `preview`, `facerestore`, `funcontrol`, `seedvr2`, `upscaler`, `all`).

Full docs & MIT License: https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio
