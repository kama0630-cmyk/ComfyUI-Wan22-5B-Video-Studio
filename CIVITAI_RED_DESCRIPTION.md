# Wan 2.2 5B Video Studio V3.0 — 1-Click LED Cockpit, Audio Studio, Core RIFE 4.26 & SeedVR2 3B

**v3.0.0 Release** — Strict **1:1 full-spec studio parity** (`workflows/Wan22_Video_Studio_v3.0.json`, `91 nodes / 14 groups / 120 links`, 0 overlaps, 5 built-in Zone Scrollbooks). Supports FP16, FP8, and GGUF Q4–Q8 Wan 2.2 5B models (drop `[2-8] target_megapixels` to `0.50` for lighter runs). Ships with **1-Click LED Cockpit + Safety Guards**, **Built-in Audio & BGM Studio (`lazy=True`)**, **Core ComfyUI 0.49+ `FrameInterpolate` (`rife_v4.26.safetensors` — zero external RIFE pack!)**, **`FastWan 0.70` + `WanVideoNAG` + `SageAttention 2` + `TAEW` Stage 1 + Stage 2 (`48fps` + Option D Face Lock) ON**, while Mode 2 (`FunControl GGUF Q8_0`), Options A/B/C/E/F/G, and Stage 3 (`SeedVR2 3B INT8 2x`) start muted/bypassed.

![Wan 2.2 5B Video Studio V3.0](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/banner_wan22_video_studio.png)

## Visual Quick-Start (Zero-Error Setup)

![Visual Quick-Start Cheat Sheet](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_3_visual_quickstart.png)

## What's New in V3.0.0
* **1-Click LED Cockpit + Live Safety Guards (`[2-0]`, `[2-3b]`, `[M1-3]`, `[3-7b]`)**: Switch between **⚡ Fast 10-Step**, **💎 High Quality (20st)**, **🎞️ Long 6s+**, and **🔧 Custom** with one click (auto-toggling LoRA, Options A/B, NAG & KSampler). Switching to Mode 2 auto-bypasses Mode 1-only `Option C (FETA)` and unlocks `Source Audio`; Mode 1 dims/blocks `Source Audio` to prevent skipped video saves.
* **Built-in Audio & BGM Studio (`[2-3b] Wan22StudioAudioRouter`, `lazy=True`)**: **🔇 Silent** (0s overhead default) · **🎵 AI BGM (`ACE-Step 1.5 Turbo AIO`, MIT)** synced to clip duration · **📂 My Audio (MP3/WAV)** with dB gain & fade-out · **🎥 Source Audio** (Mode 2 videos with audio track).
* **Core ComfyUI 0.49+ Native Upgrades**: Migrates Stage 2/3 to native **`FrameInterpolate` (`rife_v4.26.safetensors` — drops external `ComfyUI-Frame-Interpolation` dependency!)**, adds **Option E `BlockSparseAttention` (`spark-attn`)**, **Option F `VideoDeflicker` (`raft_large_C_T_SKHT_V2-ff5fadd5.safetensors`)**, **Mode 2 `Depth Anything V2 Small` (`Apache-2.0`)**, and a built-in `is_directml_enabled` compatibility shim for `ApplyRifleXRoPE_WanVideo`.
* **First-Last Frame, 1-Click Loop, Loop Seam & Shot Handoff**: Switch `[M1-3]` between **Standard**, **1-Click Loop**, and **Start->End FLF** (`[M1-4]` auto-enables); polish seams with **`[3-7b] LoopSeamMaster`** (`Smooth Loop` / `Ping-Pong` / CTA overlay) and chain multi-shot clips with **`[3-7c] ShotHandoff`**.
* **10 Registered `Wan22Studio*` Nodes**: 100% backward-compatible with `v2.x` workflows.

![Option D Face Lock & SeedVR2 3B 2x Restore](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_1_stage_pipeline.png)

![0.90MP Wide Auto-Ratio + SeedVR2 2x & GPU DWPose FunControl](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_2_autoratio_and_funcontrol.png)

## Installation & Models
* **1-Click Install (ComfyUI-Manager / Registry)**: Search **`Wan 2.2 5B Video Studio`** or run `comfy node install wan22-5b-video-studio`, drag [`Wan22_Video_Studio_v3.0.json`](https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/blob/main/workflows/Wan22_Video_Studio_v3.0.json) onto ComfyUI **0.49.0+**, and click **`Install Missing Custom Nodes`**.
* **Community Packs Used**: `rgthree-comfy`, `ComfyUI-VideoHelperSuite`, `ComfyUI-KJNodes`, `ComfyUI-Easy-Use`, `ComfyUI-bleh`, `ComfyUI-Custom-Scripts`, `ComfyUI_essentials`, `ComfyUI-ReActor`, plus optional `comfyui_controlnet_aux` & `ComfyUI-GGUF` (Mode 2). *(`ComfyUI-Frame-Interpolation` is no longer needed!)*
* **1-Click Auto-Download (`properties.models`)**: All 13 model loaders include verified official Hugging Face / GitHub links (including `rife_v4.26.safetensors`, `raft_large_C_T_SKHT_V2-ff5fadd5.safetensors`, and `ace_step_1.5_turbo_aio.safetensors`).
* **1-Command Downloader (from GitHub)**: `python download_optional_models.py --group required` (8 starter files; also `interpolation`, `deflicker`, `audio`, `funcontrol`, `seedvr2`, `upscaler`, `all`).

Full docs & MIT License: https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio
