# ComfyUI-Wan22-5B-Video-Studio

![Wan 2.2 5B Video Studio V2.0](assets/banner_wan22_video_studio.png)

An integrated, model-agnostic ComfyUI studio rig and custom node pack for **Wan 2.2 5B** in a **single unified V2.0 workflow** ([`workflows/Wan22_Video_Studio_v2.0.json`](workflows/Wan22_Video_Studio_v2.0.json)) — combining **`0.90MP` Area Auto-Ratio TI2V (Portrait / Square / 16:9 Widescreen)**, **Lazy FunControl Motion Transfer with PyTorch GPU DWPose (`~18.2ms/frame`) & Silent-Safe Audio**, **Optional `ReActor + CodeFormer + SmartFaceBlend` Anti-Ghosting Face Identity Lock**, **Stage 3 `SeedVR2 3B INT8 2x` Temporal AI Restoration**, **`RifleX RoPE` 5s+ Motion Extension**, and a **Horizontal 3-Column Monitor Wall** where previews never overlap controls.

> **Hardware Compatibility:** Runs on **any Wan 2.2 5B-capable GPU** (**8GB–12GB+ VRAM**; FP16, FP8, and GGUF Q4–Q8 supported; lower `target_megapixels` to `0.50` on 8GB cards). Mode 2 (`FunControl`), Options A–D (`EasyCache`, `RifleX RoPE`, `NAG+FETA`, `ReActor`), Stage 2/3, and `SageAttention` ship **muted/bypassed by default** so first-time runs start cleanly with **zero missing-file validation errors**.  
> **Verification Environment:** Tested and verified on **NVIDIA RTX 3080 Ti (12GB VRAM)**.

## Visual Quick-Start (Zero-Error Setup in 3 Clicks)

![Visual Quick-Start Cheat Sheet](assets/showcase_3_visual_quickstart.png)

---

## What's New in V2.0

1. **`0.90MP` Area Auto-Ratio & `4n+1` Frame Calculator (`Wan22StudioAutoSize`)**
   - With `max_size = 0` and `target_megapixels = 0.90` (`align_step = 32`), any input aspect ratio automatically scales to a consistent ~720p pixel area (`1440×2160 → 800×1184`, `16:9 → 1280×736`, `4:3 → 1088×864`, `1:1 → 960×960`) while rounding `duration_sec × fps` to Wan 2.2's strict **`4n + 1`** frame count (`2s=49f`, `3s=73f`, `5s=121f`).
   - Still supports v1.0 longest-edge mode anytime by setting `max_size > 0`, or pure Text-to-Video by unlinking `start_image` on `[M1-3] Wan22ImageToVideoLatent`.

2. **Optional Face Identity Lock + Anti-Ghosting (`Option D: ReActor + SmartFaceBlend`, updated in `v2.0.1`)**
   - Small full-body faces naturally lose facial fidelity in native 5B latent space. Toggle **`Option D`** ON inside **`[2-3] Optional Modules`** to lock facial identity across every frame at `24fps` (`inswapper_128.onnx` + `codeformer-v0.1.0.pth`) *before* RIFE `48fps` interpolation or Stage 3 `SeedVR2` upscaling.
   - **Built-in `Wan22StudioSmartFaceBlend` (`v2.0.1`)**: Evaluates per-frame 3D head pose (`Yaw/Pitch/Roll`), eye-blink (`EAR`), and detection confidence against the original decoded frames with temporal Gaussian smoothing (`CPUExecutionProvider`, `stride=2` isolated from `ReActor`'s DirectML cache; reuses existing `buffalo_l` with zero extra downloads). Automatically fades ReActor smoothly back to the native frame during sharp head turns, eye blinks, or hair occlusion so face ghosting never appears.
   - Bypassed by default so users without `ComfyUI-ReActor` encounter zero errors on first launch.

3. **Stage 3 Upgrade: `SeedVR2 3B INT8` 2x Temporal AI Restoration (`48fps`)**
   - Replaces basic spatial upscaling with ComfyUI's native **SeedVR2 3B INT8** temporal-consistent diffusion restoration (`2.0x` scale, e.g., `1280×736 → 2560×1472`, `800×1184 → 1600×2368`), CIELAB color alignment (`SeedVR2PostProcessing`), and single-pass `RIFE 4.9` (`24fps → 48fps`, exact `1.0x` playback speed).
   - Shared `VAEDecodeTiled` + `Wan22StudioVRAMCleanup` + `Wan22StudioColorMatch` sit upstream of all three output columns, so keeping your seed `fixed` and toggling **Stage 3 ON alone** reuses cached frames and jumps straight into `SeedVR2` restoration.

4. **Mode 2 Upgrade: PyTorch GPU `DWPose` (`~18ms/f`) + Silent-Safe Audio**
   - Switches `DWPreprocessor` `bbox_detector` from CPU OpenCV DNN (`yolox_l.onnx`, `~4,150ms/frame`) to **`yolox_l.torchscript.pt`** (`~18.2ms/frame` steady on RTX 3080 Ti — **73 frames in `20.1s`**, >200x per-frame speedup) with zero `onnxruntime-gpu` setup.
   - `VHS_LoadVideo.audio` is unlinked by default so silent AI-generated driving MP4s never crash `ffmpeg`. Connect `VHS_LoadVideo.audio → [2-5] Mode Switch fun_audio` whenever your driving clip has audio.

5. **Horizontal 3-Column Monitor Wall & Precision Guards**
   - Stage 1 (`24fps`), Stage 2 (`48fps`), and Stage 3 (`SeedVR2 2x 48fps`) sit side-by-side with every `VHS_VideoCombine` anchored at the bottom of its column so tall vertical previews never cover controls.
   - Zone 1 enables `ModelPatchTorchSettings (fp16_accum=False)` and `WanChunkFeedForward (chunks=2)` by default to preserve facial precision and prevent 12GB VRAM OOM, alongside **Option A (`EasyCache + CFGZeroStar*`)**, **Option B (`RifleX RoPE`, k=6 for 5s–10s)**, and **Option C (`WanVideoNAG + FETA` for Fast LoRAs)**.

![Option D Face Identity Lock & SeedVR2 3B 2x Restore](assets/showcase_1_stage_pipeline.png)

![0.90MP Wide Auto-Ratio + SeedVR2 2x & GPU DWPose FunControl](assets/showcase_2_autoratio_and_funcontrol.png)

---

## 1. Installation

### Step 1 — Install This Pack
* **Option A (1-Click via ComfyUI-Manager / Comfy Registry — Recommended):**  
  Search for **`Wan 2.2 5B Video Studio`** in **ComfyUI-Manager** (or click **`Install Missing Custom Nodes`** after dropping [`workflows/Wan22_Video_Studio_v2.0.json`](workflows/Wan22_Video_Studio_v2.0.json) onto ComfyUI), or install via Comfy CLI:
  ```bash
  comfy node install wan22-5b-video-studio
  ```
* **Option B (Inside ComfyUI Manager → `Install via Git URL`):**  
  Paste the URL below and restart ComfyUI:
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
Install via **ComfyUI Manager** or `git clone` inside `ComfyUI/custom_nodes/`:

| Custom Node Pack | Repository | Required? | Purpose in V2.0 Workflow |
| :--- | :--- | :---: | :--- |
| **rgthree-comfy** | https://github.com/rgthree/rgthree-comfy | **Yes** | `Power Lora Loader`, `Fast Groups Muter`, `Fast Groups Bypasser`, `Any Switch` |
| **ComfyUI-VideoHelperSuite** | https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite | **Yes** | `VHS_VideoCombine`, `VHS_LoadVideo` |
| **ComfyUI-KJNodes** | https://github.com/kijai/ComfyUI-KJNodes | **Yes** | Zone 1 `ModelPatchTorchSettings` / `WanChunkFeedForward` + Options A/B/C & `SageAttention` |
| **ComfyUI-Frame-Interpolation** | https://github.com/Fannovel16/ComfyUI-Frame-Interpolation | Optional *(Stage 2/3)* | `RIFE VFI` (`rife49.pth`, `24fps → 48fps`, bypassed by default) |
| **comfyui_controlnet_aux** | https://github.com/Fannovel16/comfyui_controlnet_aux | Optional *(Mode 2)* | `DWPreprocessor` PyTorch GPU skeleton (`yolox_l.torchscript.pt`, muted by default) |
| **ComfyUI-ReActor** | https://github.com/Gourieff/ComfyUI-ReActor | Optional *(Option D)* | `ReActorFaceSwap` + `CodeFormer` face identity lock (bypassed by default) |
| **ComfyUI-GGUF** | https://github.com/city96/ComfyUI-GGUF | Optional *(GGUF users)* | `UnetLoaderGGUF` if you prefer `.gguf` Q4–Q8 checkpoints |

Restart ComfyUI completely after installing custom nodes, then drag and drop [`workflows/Wan22_Video_Studio_v2.0.json`](workflows/Wan22_Video_Studio_v2.0.json) onto the ComfyUI canvas.

---

## 2. Models & 1-Command Downloader

### Required Base Models
1. **Shared Text Encoder & Wan 2.2 VAE**: `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (`models/text_encoders/`) and `wan2.2_vae.safetensors` (`models/vae/`) — download both in one command using `--group encoders` below.
2. **Any Wan 2.2 5B TI2V Diffusion Model** (`.safetensors` in `models/diffusion_models/` or `unet/`, or `.gguf` in `models/unet/` if swapping to `UnetLoaderGGUF`) selected in **`[M1-1]`**.
3. *(Optional for Mode 2)* **Any Wan 2.2 Fun-Control 5B Model** (`.safetensors` or `.gguf`) selected in **`[M2-1]`**.
4. `Power Lora Loader` ships **100% empty** — add your own Wan 2.2 LoRAs if desired.

### 1-Command Helper Script (Encoders + Optional SeedVR2 / Face Lock / Upscaler)
```bash
# Interactive menu
python download_optional_models.py

# Or download by group
python download_optional_models.py --list
python download_optional_models.py --group encoders
python download_optional_models.py --group seedvr2
python download_optional_models.py --group facerestore
python download_optional_models.py --group upscaler
python download_optional_models.py --group all
```
*(Pass `--models-dir /path/to/ComfyUI/models` if your `models` folder is in a non-standard location. `rife49.pth` and `DWPreprocessor` TorchScript checkpoints auto-download on first use. Note: `download_optional_models.py` is excluded from the Comfy Registry archive for offline security compliance — grab it directly from GitHub.)*

| Group | Model | Target Folder (`ComfyUI/models/...`) | Official Source |
| :---: | :--- | :--- | :--- |
| **encoders** | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `text_encoders/` | [Comfy-Org / Wan 2.1 Text Encoder](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors) |
| **encoders** | `wan2.2_vae.safetensors` | `vae/` | [Comfy-Org / Wan 2.2 VAE](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors) |
| **seedvr2** | `seedvr2_3b_int8_convrot.safetensors` | `diffusion_models/` | [Comfy-Org / SeedVR2 3B INT8](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) |
| **seedvr2** | `seedvr2_ema_vae_fp16.safetensors` | `vae/` | [Comfy-Org / SeedVR2 EMA VAE](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors) |
| **facerestore** | `codeformer-v0.1.0.pth` | `facerestore_models/` | [sczhou / CodeFormer v0.1.0](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth) |
| **facerestore** | `inswapper_128.onnx` | `insightface/` | [Gourieff / ReActor inswapper_128](https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx) |
| **upscaler** | `RealESRGAN_x2.pth` | `upscale_models/` | [ai-forever / Real-ESRGAN](https://huggingface.co/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth) |

---

## 3. Beginner Step-by-Step Guide

### A. Mode 1 — Standard TI2V (`0.90MP` Auto-Ratio)
1. **Pick Your Model (`[M1-1]`)**: Select your Wan 2.2 5B TI2V `.safetensors` (or replace with `UnetLoaderGGUF` for `.gguf`). Leave Mode 2 untouched.
2. **Load Photo & Length (`[M1-2]`, `[2-4]`)**: Load any photo (portrait, square, or 16:9). Keep `max_size = 0`, `target_megapixels = 0.90`, `align_step = 32` (`0.50` for 8GB VRAM), and set `duration_sec` (`1–10s`). Unlink `start_image` on `[M1-3]` anytime for pure Text-to-Video.
3. **Stage 1 Draft (`24fps`)**: Keep **Stage 1 ON** and **Stage 2 / 3 OFF** in **`[2-2] Stage Toggle`**, then click **Queue Prompt**.
4. **Upgrade Winner (`48fps` / `SeedVR2 2x`)**: Fix your seed in `[2-8]`, enable **Stage 2** (with **Option D** if full-body face lock is needed) or jump straight to **Stage 3 ON** (`SeedVR2 3B INT8 2x` + `48fps`) — cached upstream outputs are reused automatically.

### B. Base Model vs. Fast LoRA Sampler Presets (`[2-8] KSampler`)
| Setup | Steps | CFG | Sampler | Scheduler | Optional Switches |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Base Wan 2.2 5B (Default, No LoRA)** | `20` | `5.0` | `uni_pc` | `simple` | Optional **Option A** (`EasyCache + CFGZeroStar*`) |
| **With Fast / Acceleration LoRA** | `8–10` | `1.0` | `euler` | `simple` | Enable **Option C** (`WanVideoNAG`) to keep negative prompt active |
| **Long 5s–10s Clips (`121f+`)** | `8–20` | `1.0` / `5.0` | `euler` / `uni_pc` | `simple` | Enable **Option B** (`RifleX RoPE`, `k=6`) to prevent drift |

### C. Mode 2 — FunControl Motion Transfer (`GPU DWPose`)
1. Inside **`[2-1] Mode Switch`**, toggle **Mode 1 OFF** and **Mode 2 ON**.
2. In **`[2-5] Unified Lazy Mode Switch`**, switch `mode` to `2: [FunControl] Motion & Dance Transfer`.
3. Select your Fun-Control 5B model in `[M2-1]`, load your driving MP4 in `[M2-2]`, and load your target character photo in `[M2-4]`.
4. **`DWPreprocessor` (`[M2-3a]`)** runs on PyTorch GPU (`yolox_l.torchscript.pt` + `dw-ll_ucoco_384_bs5.torchscript.pt`). Mute `[M2-3a]` (`Ctrl+M`) to fall back to `Canny`.
5. **Audio**: Left unlinked by default so silent MP4s never fail; wire `[M2-2] audio → [2-5] fun_audio` if your driving video has an audio track.

### D. Verified Timings on Reference Hardware (`RTX 3080 Ti 12GB VRAM`)
* **Public V2.0 Mode 1 E2E (`16:9 1280×736`, Base 20 steps, 1s `25f` → Stage 2 `48fps` `49f`)**: `70.3s`
* **Mode 1 Full-Body Portrait (`800×1184`, Fast 10 steps, `2s` `49f → 97f @ 48fps`, Option D Face Lock)**: `81.3s` (Base) / `+43.0s` (cached ReActor compare) / `402.6s` (Stage 3 `SeedVR2 3B 2x → 1600×2368 @ 48fps`)
* **Mode 1 Wide `16:9` + `SeedVR2 3B 2x` (`1280×736 → 2560×1472 @ 48fps`, `97f`, Option D + SmartFaceBlend)**: `518.3s` (0 OOM)
* **Mode 1 Wide `4:3` + `SeedVR2 3B 2x` (`1088×864 → 2176×1728 @ 48fps`, `97f`, Option D + SmartFaceBlend)**: `524.1s` (0 OOM)
* **Mode 1 `RifleX RoPE` 5s Long Clip (`1088×864 @ 48fps`, `241f`, Option D + SmartFaceBlend)**: `272.5s` (0 OOM, zero drift)
* **Mode 2 FunControl Wave + `DWPreprocessor` PyTorch GPU (`800×1184 @ 48fps`, `145f`, Option D + SmartFaceBlend)**: `171.4s` E2E (`DWPreprocessor` `yolox_l.torchscript.pt` `73f` in `20.1s`, `~18.2ms/frame` bbox vs `~4,150ms/frame` CPU OpenCV DNN)

---

## Credits & Attribution

Integrated workflow rig and controller nodes built upon open-source work by **Alibaba Wan Team** (Wan 2.2 5B & Fun-Control), **ByteDance Seed & Comfy-Org** (`SeedVR2`), **comfyanonymous** (ComfyUI & native SeedVR2 / EasyCache / tiled encoders), **city96** (`ComfyUI-GGUF`), **rgthree** (`rgthree-comfy`), **Kosinkadink** (`ComfyUI-VideoHelperSuite`), **Fannovel16** (`ComfyUI-Frame-Interpolation` & `comfyui_controlnet_aux`), **kijai** (`ComfyUI-KJNodes`), **Gourieff & sczhou** (`ComfyUI-ReActor` & `CodeFormer`), and **xinntao / ai-forever** (`RealESRGAN`).

MIT License — see [`LICENSE`](LICENSE).
