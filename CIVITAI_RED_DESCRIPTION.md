# Wan 2.2 5B Video Studio — Auto-Ratio TI2V, FunControl Motion Transfer & 3-Stage 2x 48fps Master

> **v1.0.2 Release** — Works on **any Wan 2.2 5B-capable GPU** (**8GB–12GB+ VRAM**; FP16, FP8, and GGUF Q4–Q8 supported). Ships as **one unified workflow (`Wan22_5B_Video_Studio.json`)** with **beginner-friendly sticky-note guides on every Zone**. Mode 2 (`Zone 3B` FunControl) ships **muted by default** and Stage 2/3 & SageAttention ship **bypassed by default** for true **zero missing-file validation errors** on Mode 1 first runs.  
> **Verification Environment:** Tested and verified on **NVIDIA RTX 3080 Ti (12GB VRAM)**.

![Wan 2.2 5B Video Studio](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/banner_wan22_video_studio.png)

---

## Visual Quick-Start (Zero-Error Setup in 3 Clicks)

Select **any Wan 2.2 5B model** (`.safetensors` out-of-the-box, or swap `UNETLoader` for `UnetLoaderGGUF` for GGUF Q4–Q8), install the custom node pack via ComfyUI-Manager / Registry or GitHub, load [`Wan22_5B_Video_Studio.json`](https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/blob/main/workflows/Wan22_5B_Video_Studio.json), and click **Queue Prompt**:

![Visual Quick-Start Cheat Sheet](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_3_visual_quickstart.png)

* **No specific checkpoint or LoRA promoted or required** — `Power Lora Loader` ships 100% empty (0 missing-LoRA errors).
* **Sticky-note guides on every Zone** — clear step-by-step instructions inside the canvas covering GGUF swapping, Base vs. Fast LoRA sampler settings, T2V vs. I2I, and Stage 2+3 speed sync.
* **Built-in VRAM cleanup & SageAttention safe fallback** — systems without `sageattention` never crash if the node is enabled.

---

## Key Features

### 1. 3-Stage Preview-to-2x-48fps Master Pipeline & Temporal MKL Color Lock
1. **Stage 1 (`24fps` Native Preview — Active by Default)**: Uses ComfyUI's built-in `VAEDecodeTiled` (no extra decoder downloads needed) so you can iterate motion and seeds rapidly.
2. **Stage 2 (`48fps` + MKL Color Match — Bypassed by Default)**: `Wan22StudioColorMatch` (pure PyTorch MKL / Mean-Std) locks skin tones and contrast across every frame back to Frame 1 of your input photo, followed by `RIFE VFI` (`2x` → `48fps`).
3. **Stage 3 (`2x` RealESRGAN + `48fps` Master — Bypassed by Default)**: Upscales frames `2x` with `RealESRGAN_x2.pth` at true **`48fps`** (eliminating the common double-RIFE `96fps`-at-`60fps` 1.6x slow-motion drift). **Always toggle Stage 2 + Stage 3 ON together** for crisp 2x resolution and exact 1.0x speed.

> **Base Model vs. Fast LoRA Presets (`Zone 4 KSampler`):** Ships with Base Wan 2.2 5B defaults (`20 steps`, `CFG 5.0`, `uni_pc / simple`). If you add a Fast/Acceleration LoRA in `Power Lora Loader`, drop to `6–8 steps`, `CFG 1.0`, `euler / beta`.

![Stage 1 Preview vs Stage 2+3 Master](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_1_stage_pipeline.png)

### 2. Zero-Crop Auto-Ratio (`Wan22StudioAutoSize`) & Lazy FunControl Mode (`Wan22StudioModeSwitch`)
* **Mode 1 (`Standard TI2V`)**: Automatically detects portrait, square, or widescreen photo aspect ratios (16px-aligned up to `max_size = 720 / 1024`) and calculates strict Wan 2.2 **`4n + 1`** frame counts — zero center-crop distortion. Unlink `start_image` anytime for pure Text-to-Video.
* **Mode 2 (`FunControl Motion & Dance Transfer`)**: Ships **muted (`mode=2`)** by default in `Zone 3B` so Mode 1 has zero validation errors if you haven't downloaded a Fun-Control checkpoint yet. To run Mode 2: toggle `Zone 3B` ON in **Mode 2 Muter Switch**, switch **Unified Mode Switch** to `2: [FunControl]`, and Queue — Canny motion skeletons + reference audio are routed cleanly onto your target character image.

> **FunControl Quality Tip (`Canny` vs. `DWPose`):** The built-in `Canny` node also extracts background lines, which can clash with your target character's background if the driving clip has a busy scene. For noticeably cleaner motion transfer, use a clean/simple-background driving video, or swap `Canny` for a human-skeleton preprocessor (`DWPose` / `OpenPose` from `comfyui_controlnet_aux`).

![Auto-Ratio Portrait TI2V & FunControl Motion Transfer](https://raw.githubusercontent.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio/main/assets/showcase_2_autoratio_and_funcontrol.png)

---

## Installation

### Option 1 — ComfyUI-Manager / Comfy Registry (1-Click, Recommended)
* **ComfyUI-Manager**: Search for **`Wan 2.2 5B Video Studio`** (or click **`Install Missing Custom Nodes`** after dropping `Wan22_5B_Video_Studio.json` onto ComfyUI).
* **Comfy CLI**: `comfy node install wan22-5b-video-studio`

### Option 2 — Manual `git clone`
1. **Install This Custom Node Pack (Required)**:  
   https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio.git
   cd ComfyUI-Wan22-5B-Video-Studio
   pip install -r requirements.txt
   ```
2. **Community Node Packs (via ComfyUI Manager)**:
   * **Required**: `rgthree-comfy`, `ComfyUI-VideoHelperSuite`
   * **Optional**: `ComfyUI-Frame-Interpolation` (Stage 2 RIFE), `ComfyUI-KJNodes` (SageAttention, bypassed by default), `ComfyUI-GGUF` (only if swapping `UNETLoader` to `UnetLoaderGGUF`)

---

## Shared Encoders & Optional Upscaler (1-Command Downloader on GitHub)

Grab `download_optional_models.py` from the GitHub repository to fetch shared Wan 2.2 encoders (`umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `wan2.2_vae.safetensors`) or the optional Stage 3 upscaler (`RealESRGAN_x2.pth`):

```bash
python download_optional_models.py --group encoders
python download_optional_models.py --group upscaler
# Or interactive menu:
python download_optional_models.py
```

---

## Credits & Attribution
Integrated workflow rig and controller nodes built upon open-source work by **Alibaba Wan Team** (Wan 2.2 5B & Fun-Control), **comfyanonymous** (ComfyUI & split text encoders/VAE), **city96** (`ComfyUI-GGUF`), **rgthree**, **Kosinkadink**, **Fannovel16**, **kijai**, and **xinntao / ai-forever**.

MIT License — full source, node documentation, and official download table at:  
https://github.com/kama0630-cmyk/ComfyUI-Wan22-5B-Video-Studio
