# ComfyUI-Wan22-5B-Video-Studio

![Wan 2.2 5B Video Studio V2.1](assets/banner_wan22_video_studio.png)

An integrated, full-spec ComfyUI studio rig and custom node pack for **Wan 2.2 5B** in a **single unified V2.1.0 workflow** ([`workflows/Wan22_Video_Studio_v2.1.json`](workflows/Wan22_Video_Studio_v2.1.json)) — **1:1 layout and full-speed default parity** with our production studio rig: **`FastWan 10-step` + `WanVideoNAG` + `SageAttention 2`**, **`0.90MP` Area Auto-Ratio (5s / 121f default, Portrait / Square / 16:9 Widescreen)**, **Instant `TAEW` Stage 1 Preview + Full VAE / MKL Color Match / `ReActor + CodeFormer + SmartFaceBlend` / `RIFE 4.9 48fps` Stage 2 (ON by default)**, **Mode 2 FunControl Motion Transfer (`GGUF Q8_0` + PyTorch GPU `DWPose ~18.2ms/frame` + Silent-Safe Audio)**, **Stage 3 `SeedVR2 3B INT8 2x` Temporal AI Restoration**, **`RifleX RoPE` 6s+ Motion Extension**, and a **Horizontal 3-Column Monitor Wall** where previews never overlap controls.

> **Zero-Error First Run:** Supports FP16, FP8, and GGUF Q4–Q8 Wan 2.2 5B models (lower `target_megapixels` in `[2-8]` to `0.50` for lighter runs). Mode 2 (`FunControl` GGUF Q8_0), Options A/B/C (`EasyCache`, `RifleX RoPE`, `FETA`), and Stage 3 (`SeedVR2 3B INT8 2x`) ship **muted/bypassed by default**, while **Stage 1 (`24fps TAEW Preview`)**, **Stage 2 (`48fps Full VAE + MKL`)**, and **Option D (`ReActor + CodeFormer + SmartFaceBlend`)** start **enabled**.  

## Visual Quick-Start (Zero-Error Setup in 3 Clicks)

![Visual Quick-Start Cheat Sheet](assets/showcase_3_visual_quickstart.png)

---

## What's New in V2.1.0 (Full-Spec 1:1 Studio Master)

1. **`FastWan` 10-Step Core Boost + `WanVideoNAG` + `SageAttention 2` (ON by Default)**
   - Restores **1:1 full-speed studio parity** (`[1-4] FastWan 0.70` + `10 steps / CFG 1.0 / euler / simple` + `[1-7] SageAttention 2` + `[1-9] WanVideoNAG 4.0` + `[1-10] BlehModelPatchFastTerminate`) so negative prompts work at `CFG 1.0` with fast 10-step generation right out of the box.

2. **`0.90MP` Area Auto-Ratio (`ImageScaleToTotalPixels`) & `5s` (`121f`) Default**
   - `[2-8] ImageScaleToTotalPixels` (`0.90MP`, `align=32`) + `[2-9] easy int` (`5s`) + `[2-15] MathExpression` (`a * 24 + 1`) scale any portrait, square, or `16:9` photo cleanly to ~720p pixel area (`9:16 → 704×1280`, `1:1 → 960×960`, `16:9 → 1280×736`) with strict `4n + 1` frames (`3s=73f`, `5s=121f`). Unlink `start_image` on `[M1-3]` anytime for pure Text-to-Video.

3. **3-Column Monitor Wall: `TAEW` Stage 1 Preview + Stage 2 (`MKL` + `Option D` Face Lock @ `48fps`) + Stage 3 (`SeedVR2 3B 2x`)**
   - **Stage 1 (`24fps`)**: Dedicated `BlehTAEVideoDecode` (`taew2_2.pth`) delivers instant motion/framing previews while rolling seeds.
   - **Stage 2 (`48fps`, ON by default)**: Full `VAEDecodeTiled` → `easy imageColorMatch` (`mkl` skin tone lock) → **Option D (`ReActorFaceSwap` + `CodeFormer` + `Wan22StudioSmartFaceBlend`)** → `RIFE 4.9` (`24→48fps`).
   - **Built-in `Wan22StudioSmartFaceBlend`**: Evaluates per-frame 3D head pose (`Yaw/Pitch/Roll`), eye-blink (`EAR`), and detection confidence against the original decoded frames with temporal Gaussian smoothing (`stride=2`, reuses `buffalo_l`). Automatically fades ReActor smoothly back to the native frame during sharp head turns, eye blinks, or hair occlusion so face ghosting never appears. *(Toggle Option D OFF in `[2-3]` for non-human subjects.)*
   - **Stage 3 (`SeedVR2 3B INT8 2x @ 48fps`, OFF by default)**: Keep your winning seed `fixed` and toggle **Stage 3 ON alone** in `[2-2]` to skip upstream steps via RAM cache and run `2.0x` temporal diffusion restoration + CIELAB color alignment + single-pass `RIFE 4.9`.
   - *(Note: Legacy controller nodes from `v2.0.x` remain registered in `__init__.py` for 100% backward compatibility with `v2.0.x` workflows.)*

4. **Mode 2 Upgrade: `GGUF Q8_0` FunControl + PyTorch GPU `DWPose` (`~18ms/f`) + Silent-Safe Audio**
   - Uses `UnetLoaderGGUF` (`Wan2.2-Fun-5B-Control-Q8_0.gguf`, 5.41 GB) for lightweight headroom, switches `DWPreprocessor` `bbox_detector` to **`yolox_l.torchscript.pt`** (`~18.2ms/frame` steady on CUDA GPU — **73 frames in `20.1s`**, >200x faster than CPU OpenCV DNN), and leaves `VHS_LoadVideo.audio` unlinked by default so silent driving MP4s never crash `ffmpeg`.

5. **Full-Spacing Studio Canvas (`6460 × 3470`, 0 Overlaps) & Zone 1 Precision Guards**
   - Ships with the exact 69-node, 11-group studio layout (`40–60px` spacing, zero overlapping nodes or overflowing groups), Zone 1 `ModelPatchTorchSettings (fp16_accum=False)` and `WanChunkFeedForward (chunks=2)`, **Option A (`EasyCache + CFGZeroStar*`)**, **Option B (`RifleX RoPE`, `k=6` for `6s+`)**, and **Option C (`Enhance-A-Video FETA` for Mode 1)** — all documented in 5 top Scrollbook `MarkdownNote` guides.

![Option D Face Identity Lock & SeedVR2 3B 2x Restore](assets/showcase_1_stage_pipeline.png)

![0.90MP Wide Auto-Ratio + SeedVR2 2x & GPU DWPose FunControl](assets/showcase_2_autoratio_and_funcontrol.png)

---

## 1. Installation

### Step 1 — Install This Pack
* **Option A (1-Click via ComfyUI-Manager / Comfy Registry — Recommended):**  
  Search for **`Wan 2.2 5B Video Studio`** in **ComfyUI-Manager** (or click **`Install Missing Custom Nodes`** after dropping [`workflows/Wan22_Video_Studio_v2.1.json`](workflows/Wan22_Video_Studio_v2.1.json) onto ComfyUI), or install via Comfy CLI:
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

| Custom Node Pack | Repository | Required? | Purpose in V2.1.0 Workflow |
| :--- | :--- | :---: | :--- |
| **rgthree-comfy** | https://github.com/rgthree/rgthree-comfy | **Yes** | `Power Lora Loader`, `Fast Groups Muter`, `Fast Groups Bypasser`, `Any Switch` |
| **ComfyUI-VideoHelperSuite** | https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite | **Yes** | `VHS_VideoCombine`, `VHS_LoadVideo` |
| **ComfyUI-KJNodes** | https://github.com/kijai/ComfyUI-KJNodes | **Yes** | `ModelPatchTorchSettings`, `WanChunkFeedForward`, `PathchSageAttentionKJ`, `WanVideoNAG`, `CFGZeroStar*`, `RifleX RoPE`, `FETA` |
| **ComfyUI-Easy-Use** | https://github.com/yolain/ComfyUI-Easy-Use | **Yes** | `easy seed`, `easy int`, `easy cleanGpuUsed`, `easy imageColorMatch` (MKL) |
| **ComfyUI-bleh** | https://github.com/blepping/ComfyUI-bleh | **Yes** | `BlehTAEVideoDecode` (Stage 1 `taew2_2.pth` preview), `BlehModelPatchFastTerminate` |
| **ComfyUI-Custom-Scripts** | https://github.com/pythongosssss/ComfyUI-Custom-Scripts | **Yes** | `MathExpression\|pysssss` (`4n+1` frame count formula) |
| **ComfyUI_essentials** | https://github.com/cubiq/ComfyUI_essentials | **Yes** | `GetImageSize`, `ImageFromBatch+` |
| **ComfyUI-Frame-Interpolation** | https://github.com/Fannovel16/ComfyUI-Frame-Interpolation | **Yes** *(Stage 2/3)* | `RIFE VFI` (`rife49.pth`, `24fps → 48fps`, Stage 2 ON by default) |
| **ComfyUI-ReActor** | https://github.com/Gourieff/ComfyUI-ReActor | **Yes** *(Option D)* | `ReActorFaceSwap` + `CodeFormer` face identity lock (ON by default) |
| **comfyui_controlnet_aux** | https://github.com/Fannovel16/comfyui_controlnet_aux | Optional *(Mode 2)* | `DWPreprocessor` PyTorch GPU skeleton (`yolox_l.torchscript.pt`, muted by default) |
| **ComfyUI-GGUF** | https://github.com/city96/ComfyUI-GGUF | Optional *(Mode 2 / GGUF)* | `UnetLoaderGGUF` (`Wan2.2-Fun-5B-Control-Q8_0.gguf`, muted by default) |

*(Every pack above is searchable directly via ComfyUI-Manager's **`Install Missing Custom Nodes`** button after dropping the workflow onto the canvas.)*

Restart ComfyUI completely after installing custom nodes, then drag and drop [`workflows/Wan22_Video_Studio_v2.1.json`](workflows/Wan22_Video_Studio_v2.1.json) onto the ComfyUI canvas.

---

## 2. Models & 1-Command Downloader

### A. Shared Architecture Components vs. Reference Defaults
* **Shared Wan 2.2 Architecture Components** *(keep across all Wan 2.2 5B checkpoints)*:
  - **`umt5_xxl_fp8_e4m3fn_scaled.safetensors`** (`6.4 GB`, `models/text_encoders/`)
  - **`wan2.2_vae.safetensors`** (`1.3 GB`, `models/vae/`)
  - **`taew2_2.pth`** (`22 MB`, `models/vae_approx/`) — instant Stage 1 preview decoder
* **Recommended Reference Defaults *(Freely Swappable — NOT Mandatory)***:
  - **`[M1-1]` Mode 1 Checkpoint**: `wan2.2_ti2v_5B_fp16.safetensors` (`9.5 GB`, `models/diffusion_models/`)
  - **`[1-4]` Speed LoRA**: `Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors` (`630 MB`, `models/loras/wan5b/`)
  - **`[D-1]` Option D Face Lock**: `inswapper_128.onnx` (`529 MB`, `models/insightface/`) + `codeformer-v0.1.0.pth` (`359 MB`, `models/facerestore_models/`) *(disable Option D in `[2-3]` if not needed)*
  - **`[M2-1]` Mode 2 FunControl *(Optional)***: `Wan2.2-Fun-5B-Control-Q8_0.gguf` (`5.2 GB`, `models/unet/`)
  - **`[3-9]` / `[3-10]` Stage 3 SeedVR2 *(Optional)***: `seedvr2_3b_int8_convrot.safetensors` (`3.3 GB`, `models/diffusion_models/`) + `seedvr2_ema_vae_fp16.safetensors` (`478 MB`, `models/vae/`)

> ### 🔄 Using Your Own Model or LoRA?
> * **1-Click Missing Models Popup**: The workflow embeds `properties.models` metadata on every loader so new users can download missing files in 1 click inside ComfyUI. **If you already own other Wan 2.2 5B models or LoRAs, simply close (`X`) the popup and swap freely:**
>   1. **Other `.safetensors` (FP16 / FP8 / Community Fine-tunes)**: Pick your checkpoint directly in **`[M1-1]`** (`UNETLoader`).
>   2. **GGUF (Q4–Q8) Checkpoints**: Replace **`[M1-1]`** with `UnetLoaderGGUF` (already used by `[M2-1]`).
>   3. **Custom LoRA or Base No-LoRA Mode**: Toggle `FastWan` OFF or load your own LoRA in **`[1-4] Power Lora Loader`**. If running **without FastWan**, set `[2-13] KSampler` to **`20 steps / CFG 5.0 / uni_pc`** and enable **Option A (`EasyCache + CFGZeroStar*`)**.

### B. 1-Command Helper Script & Verified Direct Links
```bash
# Interactive menu
python download_optional_models.py

# Download default Mode 1 + Stage 1/2 + Option D starter set (7 models)
python download_optional_models.py --group required

# Or download individually by group
python download_optional_models.py --list
python download_optional_models.py --group encoders
python download_optional_models.py --group base
python download_optional_models.py --group fastwan
python download_optional_models.py --group preview
python download_optional_models.py --group facerestore
python download_optional_models.py --group funcontrol
python download_optional_models.py --group seedvr2
python download_optional_models.py --group upscaler
python download_optional_models.py --group all
```
*(Pass `--models-dir /path/to/ComfyUI/models` if your `models` folder is in a non-standard location. `rife49.pth` and `DWPreprocessor` TorchScript checkpoints auto-download on first use. Note: `download_optional_models.py` is excluded from the Comfy Registry archive for offline security compliance — grab it directly from GitHub.)*

| Role / Group | Model | Size | Target Folder (`ComfyUI/models/...`) | Verified Official Source |
| :--- | :--- | :---: | :--- | :--- |
| **Shared (`encoders`)** | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.4 GB | `text_encoders/` | [Comfy-Org / Wan 2.1 Text Encoder](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors) |
| **Shared (`encoders`)** | `wan2.2_vae.safetensors` | 1.3 GB | `vae/` | [Comfy-Org / Wan 2.2 VAE](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors) |
| **Shared (`preview`)** | `taew2_2.pth` | 22 MB | `vae_approx/` | [lightx2v / Autoencoders TAEW 2.2](https://huggingface.co/lightx2v/Autoencoders/resolve/main/taew2_2.pth) |
| **Default (`base`)** | `wan2.2_ti2v_5B_fp16.safetensors` | 9.5 GB | `diffusion_models/` | [Comfy-Org / Wan 2.2 TI2V 5B FP16](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors) |
| **Default (`fastwan`)** | `Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors` | 630 MB | `loras/wan5b/` | [Kijai / WanVideo_comfy FastWan](https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors) |
| **Option D (`facerestore`)** | `inswapper_128.onnx` | 529 MB | `insightface/` | [Gourieff / ReActor inswapper_128](https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx) |
| **Option D (`facerestore`)** | `codeformer-v0.1.0.pth` | 359 MB | `facerestore_models/` | [sczhou / CodeFormer v0.1.0](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth) |
| **Mode 2 (`funcontrol`)** | `Wan2.2-Fun-5B-Control-Q8_0.gguf` | 5.2 GB | `unet/` | [QuantStack / Fun-5B-Control Q8_0](https://huggingface.co/QuantStack/Wan2.2-Fun-5B-Control-GGUF/resolve/main/Wan2.2-Fun-5B-Control-Q8_0.gguf) |
| **Stage 3 (`seedvr2`)** | `seedvr2_3b_int8_convrot.safetensors` | 3.3 GB | `diffusion_models/` | [Comfy-Org / SeedVR2 3B INT8](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors) |
| **Stage 3 (`seedvr2`)** | `seedvr2_ema_vae_fp16.safetensors` | 478 MB | `vae/` | [Comfy-Org / SeedVR2 EMA VAE](https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors) |
| **Fallback (`upscaler`)** | `RealESRGAN_x2.pth` | 64 MB | `upscale_models/` | [ai-forever / Real-ESRGAN](https://huggingface.co/ai-forever/Real-ESRGAN/resolve/main/RealESRGAN_x2.pth) |

---

## 3. Beginner Step-by-Step Guide

### A. Mode 1 — Standard TI2V (`0.90MP` Auto-Ratio)
1. **Pick Your Model (`[M1-1]`)**: Keep `wan2.2_ti2v_5B_fp16.safetensors` (or replace with `UnetLoaderGGUF` for `.gguf`). Leave Mode 2 muted.
2. **Load Photo & Length (`[M1-2]`, `[2-8]`, `[2-9]`)**: Load any photo (portrait, square, or `16:9`). `[2-8]` defaults to `0.90MP / align 32` (`0.50` for lighter runs) and `[2-9]` defaults to `5s` (`121f`). Unlink `start_image` on `[M1-3]` anytime for pure Text-to-Video.
3. **Stage 1 + Stage 2 Default Run**: Keep **Stage 1 & Stage 2 ON** and **Stage 3 OFF** in **`[2-2] Stage Switch`**, then click **Queue Prompt** to get both an instant `24fps TAEW` preview and the `48fps` face-locked master.
4. **Upgrade Winner (`Stage 3 SeedVR2 2x`)**: Fix your seed in `[2-4]` and toggle **only Stage 3 ON** in `[2-2]` — ComfyUI skips upstream steps in `0s` from RAM cache and runs `SeedVR2 3B INT8 2x` directly.

### B. FastWan (Default) vs. Base Model Sampler Presets (`[2-13] KSampler`)
| Setup | Steps | CFG | Sampler | Scheduler | Notes |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **FastWan LoRA `0.70` (Default ON)** | `10` | `1.0` | `euler` | `simple` | `[1-9] WanVideoNAG` keeps negative prompt active at `CFG=1.0` |
| **Base Wan 2.2 5B (Bypass `[1-4]` LoRA)** | `20` | `5.0` | `uni_pc` | `simple` | Enable **Option A** (`EasyCache + CFGZeroStar*`) |
| **Long `6s+` Clips (`145f+`)** | `10` / `20` | `1.0` / `5.0` | `euler` / `uni_pc` | `simple` | Enable **Option B** (`RifleX RoPE`, `k=6`) to prevent drift |

### C. Mode 2 — FunControl Motion Transfer (`GGUF Q8_0` + GPU `DWPose`)
1. Inside **`[2-1] Active Mode`**, switch **Mode 1 OFF → Mode 2 ON**. *(All `Any Switch` selectors switch automatically.)*
2. Select `Wan2.2-Fun-5B-Control-Q8_0.gguf` in `[M2-1]`, load your driving MP4 in `[M2-2]`, and load your target character photo in `[M2-4]`.
3. **`DWPreprocessor` (`[M2-3a]`)** runs on PyTorch GPU (`yolox_l.torchscript.pt` + `dw-ll_ucoco_384_bs5.torchscript.pt`). Mute `[M2-3a]` (`Ctrl+M`) to fall back to `Canny` (`[M2-3b]`).
4. **Audio**: Left unlinked by default so silent MP4s never fail `ffmpeg`; wire `[M2-2] audio` → `[3-8]` (Stage 2) / `[3-22]` (Stage 3) `audio` if your driving clip has an audio track.

### D. Verified Benchmark Timings (Reference Run)
* **Public V2.0 Mode 1 E2E (`16:9 1280×736`, Base 20 steps, 1s `25f` → Stage 2 `48fps` `49f`)**: `70.3s`
* **Mode 1 Full-Body Portrait (`800×1184`, Fast 10 steps, `2s` `49f → 97f @ 48fps`, Option D Face Lock)**: `81.3s` (Base) / `+43.0s` (cached ReActor compare) / `402.6s` (Stage 3 `SeedVR2 3B 2x → 1600×2368 @ 48fps`)
* **Mode 1 Wide `16:9` + `SeedVR2 3B 2x` (`1280×736 → 2560×1472 @ 48fps`, `97f`, Option D + SmartFaceBlend)**: `518.3s` (0 OOM)
* **Mode 1 Wide `4:3` + `SeedVR2 3B 2x` (`1088×864 → 2176×1728 @ 48fps`, `97f`, Option D + SmartFaceBlend)**: `524.1s` (0 OOM)
* **Mode 1 `RifleX RoPE` 5s Long Clip (`1088×864 @ 48fps`, `241f`, Option D + SmartFaceBlend)**: `272.5s` (0 OOM, zero drift)
* **Mode 2 FunControl Wave + `DWPreprocessor` PyTorch GPU (`800×1184 @ 48fps`, `145f`, Option D + SmartFaceBlend)**: `171.4s` E2E (`DWPreprocessor` `yolox_l.torchscript.pt` `73f` in `20.1s`, `~18.2ms/frame` bbox vs `~4,150ms/frame` CPU OpenCV DNN)

---

## Credits & Attribution

Integrated workflow rig and controller nodes built upon open-source work by **Alibaba Wan Team** (Wan 2.2 5B & Fun-Control), **ByteDance Seed & Comfy-Org** (`SeedVR2`), **comfyanonymous** (ComfyUI & native SeedVR2 / EasyCache / tiled encoders), **city96** (`ComfyUI-GGUF`), **rgthree** (`rgthree-comfy`), **Kosinkadink** (`ComfyUI-VideoHelperSuite`), **Fannovel16** (`ComfyUI-Frame-Interpolation` & `comfyui_controlnet_aux`), **kijai** (`ComfyUI-KJNodes` & `FastWan`), **yolain** (`ComfyUI-Easy-Use`), **blepping** (`ComfyUI-bleh`), **pythongosssss** (`ComfyUI-Custom-Scripts`), **cubiq** (`ComfyUI_essentials`), **lightx2v** (`taew2_2`), **Gourieff & sczhou** (`ComfyUI-ReActor` & `CodeFormer`), and **xinntao / ai-forever** (`RealESRGAN`).

MIT License — see [`LICENSE`](LICENSE).

---

## Official Gallery & Community - Kama Pro Studio
> 🏛️ **Official 2K Artbook Gallery:** Browse and download 2K visual artbooks and wallpapers directly at [**kama0630-cmyk.github.io**](https://kama0630-cmyk.github.io/)
>
> 📣 **Follow Updates:** [**@kamaprostudio**](https://x.com/kamaprostudio) on X · [Instagram](https://www.instagram.com/kamaprostudio) · [Pinterest](https://www.pinterest.com/kamaprostudio)  
> ☕ **Optional Support:** If these open-source workflows save you time, you can optionally support the studio at [**ko-fi.com/kamaprostudio**](https://ko-fi.com/kamaprostudio).
