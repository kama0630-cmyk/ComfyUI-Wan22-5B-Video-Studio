# Wan 2.2 5B Video Studio V2.0 — 0.90MP Auto-Ratio, Face Lock, SeedVR2 3B 2x & GPU DWPose

**v2.0.1 Release** — Runs on **any Wan 2.2 5B-capable GPU (8GB–12GB+ VRAM)**; FP16, FP8, and GGUF Q4–Q8 supported. Ships as **one unified workflow (`Wan22_Video_Studio_v2.0.json`)** with built-in Markdown guides on every Zone. Mode 2 (`FunControl`), Options A–D, Stage 2/3, and `SageAttention` ship **muted/bypassed by default** for true **zero missing-file validation errors** on first run.  
*(Verification Environment: Tested and verified on NVIDIA RTX 3080 Ti 12GB VRAM.)*

![Wan 2.2 5B Video Studio V2.0](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/banner_wan22_video_studio.png)

## Visual Quick-Start (3 Clicks)

![Visual Quick-Start Cheat Sheet](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_3_visual_quickstart.png)

## What's New in V2.0
* **`0.90MP` Area Auto-Ratio (`Wan22StudioAutoSize`)**: Any portrait, square, or widescreen photo scales automatically to 32px-aligned ~720p pixel budget (`800x1184`, `1280x736`, `1088x864`, `960x960`) with strict `4n + 1` frames (`2s=49f`, `3s=73f`, `5s=121f`). Unlink `start_image` anytime for Text-to-Video.
* **Option D: Face Identity Lock + Anti-Ghosting (`ReActor + Wan22StudioSmartFaceBlend`, `v2.0.1`)**: Optional full-body facial identity lock at `24fps` before RIFE `48fps` or Stage 3 `SeedVR2`. Built-in `Wan22StudioSmartFaceBlend` automatically evaluates 3D head pose (`Yaw/Pitch/Roll`), eye blinks (`EAR`), and detection confidence per frame so sharp head turns, closed eyes, and hair occlusion smoothly preserve native frames with **zero face ghosting**.
* **Stage 3: `SeedVR2 3B INT8` 2x Temporal AI Restore**: Diffusion-based `2.0x` restoration (`1280x736 -> 2560x1472`, `800x1184 -> 1600x2368 @ 48fps`) with CIELAB color alignment and zero-recompute cached stage jumps.
* **Mode 2: PyTorch GPU `DWPose` (`~18.2ms/f`) + Silent-Safe Audio**: `yolox_l.torchscript.pt` replaces slow CPU OpenCV DNN (`73f` in `20.1s` vs `~305s`), and `VHS_LoadVideo.audio` starts unlinked so silent driving MP4s never crash `ffmpeg`.
* **Horizontal 3-Column Monitor Wall + Options A/B/C**: Stage 1/2/3 outputs sit at column bottoms with zero preview overlap; includes `EasyCache + CFGZeroStar*` (Option A), `RifleX RoPE` for `5s–10s` clips (Option B), and `WanVideoNAG + FETA` for Fast LoRAs (Option C).

![Option D Face Lock & SeedVR2 3B 2x Restore](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_1_stage_pipeline.png)

![0.90MP Wide Auto-Ratio + SeedVR2 2x & GPU DWPose FunControl](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_2_autoratio_and_funcontrol.png)

## Installation & Models
* **1-Click Install (ComfyUI-Manager / Comfy Registry)**: Search **`Wan 2.2 5B Video Studio`** or run `comfy node install wan22-5b-video-studio`, then drag [`Wan22_Video_Studio_v2.0.json`](https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/blob/main/workflows/Wan22_Video_Studio_v2.0.json) onto ComfyUI.
* **Required Packs**: `rgthree-comfy`, `ComfyUI-VideoHelperSuite`, `ComfyUI-KJNodes`.
* **Optional Packs**: `ComfyUI-Frame-Interpolation` (Stage 2/3), `comfyui_controlnet_aux` (Mode 2 DWPose), `ComfyUI-ReActor` (Option D), `ComfyUI-GGUF` (GGUF Q4–Q8).
* **1-Command Downloader (from GitHub)**: `python download_optional_models.py --group encoders` (`seedvr2`, `facerestore`, `upscaler`).

Full docs & MIT License: https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio
