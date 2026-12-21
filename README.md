# ComfyUI-Wan22-5B-Video-Studio

![Wan 2.2 5B Video Studio V3.0](assets/banner_wan22_video_studio.png)

An integrated, beginner-friendly all-in-one ComfyUI studio rig and custom node pack for **Wan 2.2 5B** in a **single unified V3.0.0 workflow** ([`workflows/Wan22_Video_Studio_v3.0.json`](workflows/Wan22_Video_Studio_v3.0.json)) — **1:1 layout and full-speed default parity** with our production studio rig: **Interactive 1-Click LED Cockpit with Live Safety Guards**, **Built-in Audio & BGM Studio (`lazy=True`: Silent / `ACE-Step 1.5` MIT AI BGM / External MP3-WAV / Mode 2 Source Audio)**, **Core Native ComfyUI 0.49+ Upgrades (`FrameInterpolate` RIFE 4.26, `BlockSparseAttention` Spark-Attn, `VideoDeflicker` RAFT)**, **First-Last Frame & 1-Click Loop (`LoopSeamMaster` + `ShotHandoff`)**, **`FastWan 10-step` + `WanVideoNAG` + `SageAttention 2`**, **Option D Face Lock (`ReActor + CodeFormer + SmartFaceBlend`)**, **Stage 3 `SeedVR2 3B INT8 2x`**, and **Mode 2 FunControl (`GGUF Q8_0` + GPU `DWPose` + optional `Depth Anything V2 Small`)**.

> **Zero-Error First Run:** Supports FP16, FP8, and GGUF Q4–Q8 Wan 2.2 5B models (lower `target_megapixels` in `[2-8]` to `0.50` for lighter runs). Mode 2 (`FunControl` GGUF Q8_0), Options A/B/C/E/F/G, and Stage 3 (`SeedVR2 3B INT8 2x`) ship **muted/bypassed by default**, while **Stage 1 (`24fps TAEW Preview`)**, **Stage 2 (`48fps Full VAE + MKL + Core RIFE 4.26`)**, and **Option D (`ReActor + CodeFormer + SmartFaceBlend`)** start **enabled**.

## Visual Quick-Start (Zero-Error Setup in 3 Clicks)

![Visual Quick-Start Cheat Sheet](assets/showcase_3_visual_quickstart.png)

---

## What's New in V3.0.0 (1-Click LED Cockpit, Audio Studio & Core 0.49+ Upgrades)

1. **Interactive 1-Click LED Cockpit (`[2-0]`, `[2-3b]`, `[M1-3]`, `[3-7b]`) + Runtime Safety Guards**
   - **`[2-0]` Preset Deck (`Wan22StudioPresetDeck`)**: One click automatically toggles `FastWan` LoRA, `Option A` (`EasyCache + CFGZeroStar*`), `Option B` (`RifleX RoPE`), `WanVideoNAG`, and `KSampler` between **⚡ Fast 10-Step**, **💎 High Quality (20st)**, **🎞️ Long 6s+**, and **🔧 Custom** (auto-revealing manual sliders).
   - **`[M1-3]` Input Mode Cards (`Wan22StudioFirstLastFrameLatent`)**: Switch seamlessly between **🖼️ Standard I2V**, **🔁 1-Click Loop (`loop_to_start=True`)**, and **🔀 Start->End FLF** (automatically enables `[M1-4]` End Photo).
   - **Live Runtime Safety Guards**: Automatically disables Mode 1-only `Option C (FETA)` when switching to Mode 2, dims/blocks `Source Audio` while Mode 2 is OFF (preventing skipped video outputs), and auto-reverts to `Silent` when leaving Mode 2. *(Includes a built-in compatibility shim for ComfyUI 0.49+ `is_directml_enabled` removal so `ApplyRifleXRoPE_WanVideo` runs smoothly out of the box.)*

2. **Built-in Audio & BGM Studio (`[2-3b] Wan22StudioAudioRouter`, `lazy=True`)**
   - Zero overhead when idle! Choose directly from 4 LED cards:
     - **🔇 Silent** *(default, 0s overhead)*
     - **🎵 AI BGM** *(auto-enables **Option G `ACE-Step 1.5 Turbo AIO`**, MIT license, synced to video duration)*
     - **📂 My Audio** *(auto-enables `[G-8] LoadAudio` for MP3/WAV muxing with dB gain & fade-out)*
     - **🎥 Source Audio** *(Mode 2 driving videos with audio track only; silent-safe `try/except` fallback)*

3. **Core Native ComfyUI 0.49+ Upgrades (Drops External RIFE Pack!)**
   - **Core `FrameInterpolate` (`rife_v4.26.safetensors`, official Comfy-Org)**: Stage 2 & Stage 3 migrate to native core frame interpolation — **zero `ComfyUI-Frame-Interpolation` dependency required**!
   - **Option E — `BlockSparseAttention` (`spark-attn`)**: Training-free sparse attention option for longer clips (default OFF).
   - **Option F — `VideoDeflicker` (`raft_large_C_T_SKHT_V2-ff5fadd5.safetensors`)**: Bidirectional optical-flow flicker stabilization (default OFF).
   - **Mode 2 — `Depth Anything V2 Small` (`Apache-2.0`)**: Added muted as `[M2-3d]` alongside GPU `DWPose` and `Canny`.

4. **Loop Seam & Multi-Shot Chaining (`Wan22StudioLoopSeamMaster` & `Wan22StudioShotHandoff`)**
   - **`[3-7b]` / `[3-21b]` Loop Seam & End-Card CTA**: One-click `Off` / `Smooth Loop (Crossfade Seam)` / `Ping-Pong` *(doubles clip length)*, tail trim, and optional end-card CTA text overlay (default OFF = lossless pass-through).
   - **`[3-7c]` / `[3-21c]` Shot Handoff**: Exports the final frame PNG + metadata JSON to `output/shot_handoff/` for effortless multi-shot chaining.

5. **10 Registered `Wan22Studio*` Custom Nodes (100% Backward-Compatible)**
   - Preserves all 5 `v2.x` nodes (`AutoSize`, `ModeSwitch`, `ColorMatch`, `SmartFaceBlend`, `VRAMCleanup`) plus 5 new `v3.0` nodes (`FirstLastFrameLatent`, `PresetDeck`, `LoopSeamMaster`, `ShotHandoff`, `AudioRouter`).
   - Exact **91-node, 14-group, 120-link** layout with 0 overlaps, dynamic expansion headroom for `Custom` and audio sliders, and 5 top Markdown Scrollbooks.

![Option D Face Identity Lock & SeedVR2 3B 2x Restore](assets/showcase_1_stage_pipeline.png)

![0.90MP Wide Auto-Ratio + SeedVR2 2x & GPU DWPose FunControl](assets/showcase_2_autoratio_and_funcontrol.png)

---

## 1. Installation

### Step 1 — Install This Pack
* **Option A (1-Click via ComfyUI-Manager / Comfy Registry — Recommended):**  
  Search for **`Wan 2.2 5B Video Studio`** in **ComfyUI-Manager** (or click **`Install Missing Custom Nodes`** after dropping [`workflows/Wan22_Video_Studio_v3.0.json`](workflows/Wan22_Video_Studio_v3.0.json) onto ComfyUI), or install via Comfy CLI:
  ```bash
  comfy node install wan22-5b-video-studio
  ```
* **Option B (Inside ComfyUI Manager → `Install via Git URL`):**  
  ```text
  https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio
  ```
* **Option C (Terminal `git clone`):**
  ```bash
  cd ComfyUI/custom_nodes
  git clone https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio.git
  cd ComfyUI-Wan22-5B-Video-Studio
  pip install -r requirements.txt
  ```

### Step 2 — Install Required & Optional Community Node Packs
*(ComfyUI **0.49.0+** recommended for native `FrameInterpolate`, `BlockSparseAttention`, and `VideoDeflicker`.)*

| Custom Node Pack | Repository | Required? | Purpose in V3.0.0 Workflow |
| :--- | :--- | :---: | :--- |
| **rgthree-comfy** | https://github.com/rgthree/rgthree-comfy | **Yes** | `Power Lora Loader`, `Fast Groups Muter`, `Fast Groups Bypasser`, `Any Switch` |
| **ComfyUI-VideoHelperSuite** | https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite | **Yes** | `VHS_VideoCombine`, `VHS_LoadVideo` |
| **ComfyUI-KJNodes** | https://github.com/kijai/ComfyUI-KJNodes | **Yes** | `ModelPatchTorchSettings`, `WanChunkFeedForward`, `PathchSageAttentionKJ`, `WanVideoNAG`, `CFGZeroStar*`, `RifleX RoPE`, `FETA` |
| **ComfyUI-Easy-Use** | https://github.com/yolain/ComfyUI-Easy-Use | **Yes** | `easy seed`, `easy int`, `easy cleanGpuUsed`, `easy imageColorMatch` (MKL) |
| **ComfyUI-bleh** | https://github.com/blepping/ComfyUI-bleh | **Yes** | `BlehTAEVideoDecode` (Stage 1 `taew2_2.pth` preview), `BlehModelPatchFastTerminate` |
| **ComfyUI-Custom-Scripts** | https://github.com/pythongosssss/ComfyUI-Custom-Scripts | **Yes** | `MathExpression\|pysssss` (`4n+1` frame count & audio duration sync) |
| **ComfyUI_essentials** | https://github.com/cubiq/ComfyUI_essentials | **Yes** | `GetImageSize`, `ImageFromBatch+` |
| **ComfyUI-ReActor** | https://github.com/Gourieff/ComfyUI-ReActor | **Yes** *(Option D)* | `ReActorFaceSwap` + `CodeFormer` face identity lock (ON by default) |
| **comfyui_controlnet_aux** | https://github.com/Fannovel16/comfyui_controlnet_aux | Optional *(Mode 2)* | `DWPreprocessor` GPU skeleton & `DepthAnythingV2Preprocessor` (muted by default) |
| **ComfyUI-GGUF** | https://github.com/city96/ComfyUI-GGUF | Optional *(Mode 2 / GGUF)* | `UnetLoaderGGUF` (`Wan2.2-Fun-5B-Control-Q8_0.gguf`, muted by default) |

*(Note: `ComfyUI-Frame-Interpolation` is **no longer required** in V3.0.0 thanks to ComfyUI core `FrameInterpolate`!)*

Restart ComfyUI completely after installing custom nodes, then drag and drop [`workflows/Wan22_Video_Studio_v3.0.json`](workflows/Wan22_Video_Studio_v3.0.json) onto the ComfyUI canvas.

---

## 2. Models & 1-Command Downloader

### A. 1-Command Helper Script (from GitHub)
```bash
# Interactive menu
python download_optional_models.py

# Download default Mode 1 + Stage 1/2 + Option D starter set (8 models)
python download_optional_models.py --group required

# Or download individually by group
python download_optional_models.py --group encoders
python download_optional_models.py --group base
python download_optional_models.py --group fastwan
python download_optional_models.py --group preview
python download_optional_models.py --group interpolation
python download_optional_models.py --group facerestore
python download_optional_models.py --group deflicker
python download_optional_models.py --group audio
python download_optional_models.py --group funcontrol
python download_optional_models.py --group seedvr2
python download_optional_models.py --group upscaler
python download_optional_models.py --group all
```
*(Pass `--models-dir /path/to/ComfyUI/models` if your `models` folder is in a non-standard location. `download_optional_models.py` is excluded from the Comfy Registry archive for offline security compliance — grab it directly from GitHub.)*

### B. Verified Official Sources (Embedded for 1-Click Missing Models Popup)
| Role / Group | Model | Size | Target Folder (`ComfyUI/models/...`) | Verified Official Source |
| :--- | :--- | :---: | :--- | :--- |
| **Shared (`encoders`)** | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.4 GB | `text_encoders/` | [Comfy-Org / Wan 2.1 Text Encoder](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors) |
| **Shared (`encoders`)** | `wan2.2_vae.safetensors` | 1.3 GB | `vae/` | [Comfy-Org / Wan 2.2 VAE](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors) |
| **Shared (`preview`)** | `taew2_2.pth` | 22 MB | `vae_approx/` | [lightx2v / Autoencoders TAEW 2.2](https://huggingface.co/lightx2v/Autoencoders/resolve/main/taew2_2.pth) |
| **Shared (`interpolation`)** | `rife_v4.26.safetensors` | 22 MB | `frame_interpolation/` | [Comfy-Org / Frame Interpolation RIFE 4.26](https://huggingface.co/Comfy-Org/frame_interpolation/resolve/main/frame_interpolation/rife_v4.26.safetensors) |
| **Default (`base`)** | `wan2.2_ti2v_5B_fp16.safetensors` | 9.5 GB | `diffusion_models/` | [Comfy-Org / Wan 2.2 TI2V 5B FP16](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors) |
| **Default (`fastwan`)** | `Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors` | 630 MB | `loras/wan5b/` | [Kijai / WanVideo_comfy FastWan](https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors) |
| **Option D (`facerestore`)** | `inswapper_128.onnx` | 529 MB | `insightface/` | [Gourieff / ReActor inswapper_128](https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx) |
| **Option D (`facerestore`)** | `codeformer-v0.1.0.pth` | 359 MB | `facerestore_models/` | [sczhou / CodeFormer v0.1.0](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth) |
| **Option F (`deflicker`)** | `raft_large_C_T_SKHT_V2-ff5fadd5.safetensors` | 21 MB | `optical_flow/` | [Comfy-Org / VOID RAFT Large](https://huggingface.co/Comfy-Org/void-model/resolve/main/optical_flow/raft_large_C_T_SKHT_V2-ff5fadd5.safetensors) |
| **Option G (`audio`, MIT)** | `ace_step_1.5_turbo_aio.safetensors` | 9.3 GB | `checkpoints/` | [Comfy-Org / ACE-Step 1.5 Turbo AIO](https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files/resolve/main/checkpoints/ace_step_1.5_turbo_aio.safetensors) |
| **Mode 2 (`funcontrol`)** | `Wan2.2-Fun-5B-Control-Q8_0.gguf` | 5.2 GB | `unet/` | [QuantStack / Fun-5B-Control Q8_0](https://huggingface.co/QuantStack/Wan2.2-Fun-5B-Control-GGUF/resolve/main/Wan2.2-Fun-5B-Control-Q8_0.gguf) |
| **Stage 3 (`seedvr2`)** | `seedvr2_3b_int8_convrot.safetensors` | 3.3 GB | `diffusion_models/` | [Comfy-Org / SeedVR2 3B INT8](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) |
| **Stage 3 (`seedvr2`)** | `seedvr2_ema_vae_fp16.safetensors` | 478 MB | `vae/` | [Comfy-Org / SeedVR2 EMA VAE](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors) |
| **Fallback (`upscaler`)** | `RealESRGAN_x2.pth` | 64 MB | `upscale_models/` | [ai-forever / Real-ESRGAN](https://huggingface.co/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth) |

> **Using Your Own Model or LoRA?** Main checkpoints (`[M1-1]`, `[M2-1]`) and LoRAs (`[1-4]`) are recommended defaults, **NOT mandatory** — close (`X`) the Missing Models popup and swap freely (use `UnetLoaderGGUF` for GGUF Q4–Q8 in Mode 1, or click **💎 High Quality** on `[2-0]` when running without FastWan).

---

## 3. Quick Guide & Verified Reference Timings

### A. 3-Click Studio Workflow
1. **Pick Preset (`[2-0]`)**: Start with **⚡ Fast 10-Step** (default). Switch to **💎 High Quality** (20st, no FastWan, Option A ON) or **🎞️ Long 6s+** (Option B RifleX ON) anytime with one click.
2. **Pick Audio (`[2-3b]`)**: Keep **🔇 Silent** (0s overhead), click **🎵 AI BGM** for instant MIT soundtrack generation (`ACE-Step 1.5`), **📂 My Audio** for your own MP3/WAV, or **🎥 Source Audio** when Mode 2 is active.
3. **Pick Mode (`[M1-3]`) & Queue**: Keep **🖼️ Standard**, toggle **🔁 1-Click Loop**, or switch to **🔀 Start->End FLF** (`[M1-4]` auto-enables). Lock your winning seed (`fixed` in `[2-4]`) and toggle **only Stage 3 ON** in `[2-2]` for cached `SeedVR2 3B 2x` restoration.

> **Black-Frame Caution (`SeedVR2 3B INT8`):** Per official ComfyUI documentation, pairing `SeedVR2 3B INT8` with FlashAttention can produce black frames. Keep default SDPA/SageAttention or switch to FP16 weights if affected.

### B. V3.0.0 Verified Reference Benchmarks (0 Errors, 0 Black Frames)
| Test Case | Resolution / Length | Output | Elapsed |
| :--- | :--- | :--- | :---: |
| **Baseline Stage 1+2 (`Fast 10-Step` + Core RIFE 4.26)** | `1280×736` · `3s` (`73f`) | `145f @ 48fps` | `99.0s` |
| **1-Click Loop + Crossfade Seam `8f` + ShotHandoff** | `1280×736` · `3s` | `137f @ 48fps` + PNG/JSON | `96.8s` |
| **Option E (`BlockSparse spark-attn`) + Option F (`VideoDeflicker`)** | `1280×736` · `3s` | `145f @ 48fps` | `105.3s` |
| **Stage 3 `SeedVR2 3B INT8 2x` (Core RIFE 4.26)** | `2560×1472` · `1s` | `49f @ 48fps` | `212.7s` |
| **Option G AI BGM (`ACE-Step 1.5` MIT, min 15s + Auto-Norm)** | `1280×736` · `3s` | `aac 48kHz 2ch 3.01s` (`-14.6 / -1.5 dB`) | `108.1s` |
| **Option G External WAV Mux (Cached Video)** | `1280×736` · `3s` | `aac 44.1kHz 2ch 3.02s` | `4.1s` |
| **Portrait + Option D (`ReActor + SmartFaceBlend`)** | `960×960` · `2s` | `97f @ 48fps` | `105.6s` |
| **Mode 2 (`FunControl GGUF Q8_0` + GPU `DWPose` + Option D)** | `960×960` · `2s` | `97f @ 48fps` | `125.5s` |
| **Full-Option Stress Test (Preset 2 + Opt A–G + Loop ALL ON)** | `960×960` · `3s` | `137f @ 48fps` + `aac 2.84s` | `200.0s` |

---

## Credits & Attribution

Integrated workflow rig and controller nodes built upon open-source work by **Alibaba Wan Team** (Wan 2.2 5B & Fun-Control), **ACE Studio / StepFun** (`ACE-Step 1.5`, MIT), **ByteDance Seed & Comfy-Org** (`SeedVR2`, official `frame_interpolation` & `void-model` weights), **comfyanonymous** (ComfyUI 0.49+ native `FrameInterpolate`, `BlockSparseAttention`, `VideoDeflicker`), **city96** (`ComfyUI-GGUF`), **rgthree** (`rgthree-comfy`), **Kosinkadink** (`ComfyUI-VideoHelperSuite`), **Fannovel16** (`comfyui_controlnet_aux`), **kijai** (`ComfyUI-KJNodes` & `FastWan`), **yolain** (`ComfyUI-Easy-Use`), **blepping** (`ComfyUI-bleh`), **pythongosssss** (`ComfyUI-Custom-Scripts`), **cubiq** (`ComfyUI_essentials`), **lightx2v** (`taew2_2`), **Gourieff & sczhou** (`ComfyUI-ReActor` & `CodeFormer`), and **xinntao / ai-forever** (`RealESRGAN`).

MIT License — see [`LICENSE`](LICENSE).

---

## Official Gallery & Community - Kama Pro Studio
> 🏛️ **Official 2K Artbook Gallery:** Browse and download 2K visual artbooks and wallpapers directly at [**kama0630-cmyk.github.io**](https://kama0630-cmyk.github.io/)
>
> 📣 **Follow Updates:** [**@kamaprostudio**](https://x.com/kamaprostudio) on X · [Instagram](https://www.instagram.com/kamaprostudio) · [Pinterest](https://www.pinterest.com/kamaprostudio)  
> ☕ **Optional Support:** If these open-source workflows save you time, you can optionally support the studio at [**ko-fi.com/kamaprostudio**](https://ko-fi.com/kamaprostudio).
