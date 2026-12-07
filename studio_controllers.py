"""Core studio controllers for ComfyUI-Wan22-5B-Video-Studio.

Provides:
- Wan22StudioAutoSize: Automatic aspect-ratio scaling (16px/32px aligned) and Wan 2.2 4n+1 frame calculation.
- Wan22StudioModeSwitch: Lazy-evaluated unified mode router (Standard TI2V vs FunControl Motion Transfer).
- Wan22StudioColorMatch: Temporally consistent PyTorch MKL / Mean-Std color & skin-tone matcher.
- Wan22StudioSmartFaceBlend: Per-frame 3D pose + eye-blink EAR + detection confidence face swap blender.
- Wan22StudioVRAMCleanup: Lightweight built-in pass-through VRAM cleanup between video stages.
"""

from __future__ import annotations

import gc
import logging
import os
import time

import torch

LOGGER = logging.getLogger("Wan22VideoStudio")


class Wan22StudioAutoSize:
    """Computes aligned output dimensions preserving input aspect ratio and Wan 2.2 4n+1 frame count."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "max_size": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 16}),
                "duration_sec": ("INT", {"default": 5, "min": 1, "max": 10, "step": 1}),
                "fps": ("INT", {"default": 24, "min": 8, "max": 60, "step": 1}),
                "fallback_width": ("INT", {"default": 1280, "min": 256, "max": 2048, "step": 16}),
                "fallback_height": ("INT", {"default": 720, "min": 256, "max": 2048, "step": 16}),
            },
            "optional": {
                "image": ("IMAGE",),
                "target_megapixels": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 2.5, "step": 0.05}),
                "align_step": ("INT", {"default": 32, "min": 16, "max": 64, "step": 16}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT")
    RETURN_NAMES = ("width", "height", "frame_count")
    FUNCTION = "compute"
    CATEGORY = "Wan 2.2 Video Studio"

    @staticmethod
    def _align_step(value: float, step: int = 16, mode: str = "floor") -> int:
        step = max(16, int(step))
        if mode == "round":
            return max(64, int(round(value / float(step))) * step)
        return max(64, (int(value) // step) * step)

    def compute(
        self,
        max_size: int,
        duration_sec: int,
        fps: int,
        fallback_width: int,
        fallback_height: int,
        image=None,
        target_megapixels: float = 0.90,
        align_step: int = 32,
    ):
        step = max(16, int(align_step))
        if image is not None and hasattr(image, "shape") and len(image.shape) >= 3:
            src_h = int(image.shape[1])
            src_w = int(image.shape[2])
            if int(max_size) == 0 and float(target_megapixels) > 0.0:
                total_px = float(target_megapixels) * 1024.0 * 1024.0
                scale = (total_px / float(max(1, src_w * src_h))) ** 0.5
                width = self._align_step(src_w * scale, step=step, mode="round")
                height = self._align_step(src_h * scale, step=step, mode="round")
            else:
                longest = max(1, src_w, src_h)
                eff_max = int(max_size) if int(max_size) > 0 else 1024
                scale = min(1.0, float(eff_max) / float(longest))
                width = self._align_step(src_w * scale, step=16, mode="floor")
                height = self._align_step(src_h * scale, step=16, mode="floor")
        else:
            width = self._align_step(fallback_width, step=step if int(max_size) == 0 else 16, mode="floor")
            height = self._align_step(fallback_height, step=step if int(max_size) == 0 else 16, mode="floor")

        raw_frames = max(4, int(duration_sec) * int(fps))
        frame_count = max(5, (raw_frames // 4) * 4 + 1)
        return (width, height, frame_count)


class Wan22StudioModeSwitch:
    """Lazy-evaluation router switching cleanly between Standard TI2V and FunControl Motion Transfer."""

    MODE_TI2V = "1: [Standard TI2V] Photo-to-Video / Text-to-Video"
    MODE_FUN = "2: [FunControl] Motion & Dance Transfer"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": ([cls.MODE_TI2V, cls.MODE_FUN], {"default": cls.MODE_TI2V}),
            },
            "optional": {
                "ti2v_model": ("MODEL", {"lazy": True}),
                "ti2v_positive": ("CONDITIONING", {"lazy": True}),
                "ti2v_negative": ("CONDITIONING", {"lazy": True}),
                "ti2v_latent": ("LATENT", {"lazy": True}),
                "ti2v_ref_image": ("IMAGE", {"lazy": True}),
                "fun_model": ("MODEL", {"lazy": True}),
                "fun_positive": ("CONDITIONING", {"lazy": True}),
                "fun_negative": ("CONDITIONING", {"lazy": True}),
                "fun_latent": ("LATENT", {"lazy": True}),
                "fun_ref_image": ("IMAGE", {"lazy": True}),
                "fun_audio": ("AUDIO", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "color_ref_image", "audio")
    FUNCTION = "route"
    CATEGORY = "Wan 2.2 Video Studio"

    def check_lazy_status(self, mode, **kwargs):
        if str(mode).startswith("1:"):
            active_keys = (
                "ti2v_model",
                "ti2v_positive",
                "ti2v_negative",
                "ti2v_latent",
                "ti2v_ref_image",
            )
        else:
            active_keys = (
                "fun_model",
                "fun_positive",
                "fun_negative",
                "fun_latent",
                "fun_ref_image",
            )
        return [key for key in active_keys if kwargs.get(key) is None]

    def route(
        self,
        mode,
        ti2v_model=None,
        ti2v_positive=None,
        ti2v_negative=None,
        ti2v_latent=None,
        ti2v_ref_image=None,
        fun_model=None,
        fun_positive=None,
        fun_negative=None,
        fun_latent=None,
        fun_ref_image=None,
        fun_audio=None,
    ):
        if str(mode).startswith("1:"):
            if ti2v_model is None or ti2v_positive is None or ti2v_negative is None or ti2v_latent is None:
                raise ValueError(
                    "[Wan22StudioModeSwitch] Standard TI2V mode requires ti2v_model, ti2v_positive, "
                    "ti2v_negative, and ti2v_latent to be connected."
                )
            ref = ti2v_ref_image[:1] if ti2v_ref_image is not None else None
            return (ti2v_model, ti2v_positive, ti2v_negative, ti2v_latent, ref, None)

        if fun_model is None or fun_positive is None or fun_negative is None or fun_latent is None:
            raise ValueError(
                "[Wan22StudioModeSwitch] FunControl mode requires fun_model, fun_positive, "
                "fun_negative, and fun_latent to be connected."
            )
        ref = fun_ref_image[:1] if fun_ref_image is not None else None
        return (fun_model, fun_positive, fun_negative, fun_latent, ref, fun_audio)


class Wan22StudioColorMatch:
    """Temporally consistent PyTorch color & skin-tone matcher (MKL / Mean-Std) against reference frame 1."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_target": ("IMAGE",),
                "method": (["mkl", "mean_std", "none"], {"default": "mkl"}),
                "strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "image_ref": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "match"
    CATEGORY = "Wan 2.2 Video Studio"

    @staticmethod
    def _sample_pixels(tensor_bhwc: torch.Tensor, max_samples: int = 500_000) -> torch.Tensor:
        flat = tensor_bhwc[..., :3].reshape(-1, 3).to(dtype=torch.float64)
        total = flat.shape[0]
        if total > max_samples:
            step = max(1, total // max_samples)
            flat = flat[::step]
        return flat

    @staticmethod
    def _mkl_transform(src_samples: torch.Tensor, ref_samples: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = 1e-5
        mu_src = src_samples.mean(dim=0, keepdim=True)
        mu_ref = ref_samples.mean(dim=0, keepdim=True)

        src_c = src_samples - mu_src
        ref_c = ref_samples - mu_ref
        n_src = max(1, src_c.shape[0] - 1)
        n_ref = max(1, ref_c.shape[0] - 1)

        eye = torch.eye(3, dtype=torch.float64, device=src_samples.device)
        cov_src = (src_c.T @ src_c) / float(n_src) + eps * eye
        cov_ref = (ref_c.T @ ref_c) / float(n_ref) + eps * eye

        eig_vals, eig_vecs = torch.linalg.eigh(cov_src)
        eig_vals = torch.clamp(eig_vals, min=eps)
        cov_src_sqrt = (eig_vecs * torch.sqrt(eig_vals)) @ eig_vecs.T
        cov_src_inv_sqrt = (eig_vecs / torch.sqrt(eig_vals)) @ eig_vecs.T

        mid = cov_src_sqrt @ cov_ref @ cov_src_sqrt
        mid = 0.5 * (mid + mid.T)
        m_vals, m_vecs = torch.linalg.eigh(mid)
        m_vals = torch.clamp(m_vals, min=eps)
        mid_sqrt = (m_vecs * torch.sqrt(m_vals)) @ m_vecs.T

        transform = cov_src_inv_sqrt @ mid_sqrt @ cov_src_inv_sqrt
        return mu_src.to(torch.float32), mu_ref.to(torch.float32), transform.to(torch.float32)

    def match(self, image_target, method: str, strength: float, image_ref=None):
        if image_ref is None or method == "none" or float(strength) <= 0.0:
            return (image_target,)

        ref_first = image_ref[:1]
        tgt_float = image_target.to(dtype=torch.float32)
        src_rgb = tgt_float[..., :3]

        ref_samples = self._sample_pixels(ref_first.to(device=tgt_float.device))
        src_samples = self._sample_pixels(src_rgb)

        if method == "mean_std":
            mu_src = src_samples.mean(dim=0).to(torch.float32)
            mu_ref = ref_samples.mean(dim=0).to(torch.float32)
            std_src = torch.clamp(src_samples.std(dim=0, unbiased=False), min=1e-5).to(torch.float32)
            std_ref = torch.clamp(ref_samples.std(dim=0, unbiased=False), min=1e-5).to(torch.float32)
            matched_rgb = (src_rgb - mu_src) * (std_ref / std_src) + mu_ref
        else:
            mu_src, mu_ref, transform = self._mkl_transform(src_samples, ref_samples)
            flat_rgb = src_rgb.reshape(-1, 3)
            matched_rgb = ((flat_rgb - mu_src) @ transform + mu_ref).reshape_as(src_rgb)

        blended_rgb = torch.lerp(src_rgb, matched_rgb, float(strength)).clamp(0.0, 1.0)
        if tgt_float.shape[-1] > 3:
            out = torch.cat([blended_rgb, tgt_float[..., 3:]], dim=-1)
        else:
            out = blended_rgb
        return (out.to(dtype=image_target.dtype),)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    """C1 cubic Hermite interpolation clamped to [0, 1]."""
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _eye_aspect_ratio_106(lm106) -> float:
    """Compute mean left+right 3-pair Eye Aspect Ratio from InsightFace 2d106det landmarks."""
    import numpy as np

    rw = float(np.linalg.norm(lm106[39] - lm106[35]))
    rv = (
        float(np.linalg.norm(lm106[41] - lm106[36]))
        + float(np.linalg.norm(lm106[40] - lm106[33]))
        + float(np.linalg.norm(lm106[42] - lm106[37]))
    ) / 3.0
    r_ear = rv / max(rw, 1e-6)

    lw = float(np.linalg.norm(lm106[93] - lm106[89]))
    lv = (
        float(np.linalg.norm(lm106[95] - lm106[90]))
        + float(np.linalg.norm(lm106[94] - lm106[87]))
        + float(np.linalg.norm(lm106[96] - lm106[91]))
    ) / 3.0
    l_ear = lv / max(lw, 1e-6)
    return 0.5 * (r_ear + l_ear)


def _gaussian_smooth_1d(vals: list[float], sigma: float) -> list[float]:
    """Smooth per-frame alpha weights along time with edge padding to prevent flicker."""
    import numpy as np

    if len(vals) <= 1 or sigma <= 0.0:
        return list(vals)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    arr = np.asarray(vals, dtype=np.float32)
    padded = np.pad(arr, radius, mode="edge")
    smoothed = np.clip(np.convolve(padded, kernel, mode="valid"), 0.0, 1.0)
    return smoothed.tolist()


def _select_onnx_providers() -> list[tuple[list[str], int]]:
    """Return ordered (providers, ctx_id) candidates.

    Avoids DmlExecutionProvider because creating/tearing down a secondary DirectML
    session corrupts ComfyUI-ReActor's globally cached DirectML D3D12 device state
    across consecutive prompts on Windows.
    """
    candidates: list[tuple[list[str], int]] = []
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        if "CUDAExecutionProvider" in avail:
            candidates.append((["CUDAExecutionProvider", "CPUExecutionProvider"], 0))
    except Exception:
        pass
    candidates.append((["CPUExecutionProvider"], -1))
    return candidates


class Wan22StudioSmartFaceBlend:
    """Fades swapped faces smoothly back to original frames on head turns, blinks, or occlusion."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "swapped_images": ("IMAGE",),
                "enabled": ("BOOLEAN", {"default": True}),
                "max_yaw": ("FLOAT", {"default": 38.0, "min": 15.0, "max": 75.0, "step": 1.0}),
                "max_pitch": ("FLOAT", {"default": 38.0, "min": 15.0, "max": 75.0, "step": 1.0}),
                "max_roll": ("FLOAT", {"default": 85.0, "min": 30.0, "max": 120.0, "step": 5.0}),
                "blink_ear_min": ("FLOAT", {"default": 0.21, "min": 0.10, "max": 0.30, "step": 0.01}),
                "min_det_score": ("FLOAT", {"default": 0.68, "min": 0.30, "max": 0.95, "step": 0.02}),
                "temporal_smooth": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 5.0, "step": 0.25}),
            },
            "optional": {
                "original_images": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "blend"
    CATEGORY = "Wan 2.2 Video Studio"

    @staticmethod
    def _resolve_insightface_root() -> str | None:
        try:
            import folder_paths  # type: ignore

            candidate = os.path.join(folder_paths.models_dir, "insightface")
            if os.path.isdir(os.path.join(candidate, "models", "buffalo_l")):
                return candidate
        except Exception:
            pass
        return None

    def blend(
        self,
        swapped_images: torch.Tensor,
        enabled: bool,
        max_yaw: float,
        max_pitch: float,
        max_roll: float,
        blink_ear_min: float,
        min_det_score: float,
        temporal_smooth: float,
        original_images: torch.Tensor | None = None,
    ):
        if not enabled or original_images is None:
            return (swapped_images,)
        if tuple(swapped_images.shape) != tuple(original_images.shape):
            LOGGER.warning(
                "[Wan22StudioSmartFaceBlend] Shape mismatch swapped=%s vs original=%s; skipping.",
                tuple(swapped_images.shape),
                tuple(original_images.shape),
            )
            return (swapped_images,)

        swap_f = swapped_images.to(dtype=torch.float32)
        orig_f = original_images.to(device=swap_f.device, dtype=torch.float32)
        if float((swap_f - orig_f).abs().max().item()) < 1e-4:
            return (swapped_images,)

        root = self._resolve_insightface_root()
        if root is None:
            LOGGER.warning("[Wan22StudioSmartFaceBlend] insightface buffalo_l models not found; passing swapped frames through.")
            return (swapped_images,)

        try:
            import cv2
            import numpy as np
            from insightface.app import FaceAnalysis
        except Exception as exc:
            LOGGER.warning("[Wan22StudioSmartFaceBlend] InsightFace/OpenCV unavailable (%s); passing swapped frames through.", exc)
            return (swapped_images,)

        app = None
        active_provider = "CPUExecutionProvider"
        t0 = time.perf_counter()
        try:
            for providers, ctx_id in _select_onnx_providers():
                try:
                    cand = FaceAnalysis(
                        name="buffalo_l",
                        root=root,
                        allowed_modules=["detection", "landmark_3d_68", "landmark_2d_106"],
                        providers=providers,
                    )
                    cand.prepare(ctx_id=ctx_id, det_size=(640, 640))
                    app = cand
                    active_provider = providers[0]
                    break
                except Exception as exc:
                    LOGGER.debug("[Wan22StudioSmartFaceBlend] Provider %s failed (%s); trying next.", providers[0], exc)

            if app is None:
                LOGGER.warning("[Wan22StudioSmartFaceBlend] Could not initialize FaceAnalysis; passing swapped frames through.")
                return (swapped_images,)

            # Inspect original_images because swapped_images may already contain pasted artifacts or forced-open eyes.
            orig_rgb_u8 = (
                (orig_f[..., :3].detach().cpu().numpy().clip(0.0, 1.0) * 255.0)
                .round()
                .astype(np.uint8)
            )
            num_frames = int(orig_rgb_u8.shape[0])
            yaw_low = max(5.0, float(max_yaw) - 18.0)
            pitch_low = max(5.0, float(max_pitch) - 18.0)
            roll_low = max(15.0, float(max_roll) - 20.0)
            ear_high = min(0.35, float(blink_ear_min) + 0.06)
            det_high = min(0.98, float(min_det_score) + 0.14)

            stride = 2 if (active_provider == "CPUExecutionProvider" and num_frames > 16) else 1
            sample_idxs = sorted(set(range(0, num_frames, stride)) | {num_frames - 1})
            sampled_alphas: list[float] = []
            for idx in sample_idxs:
                bgr = cv2.cvtColor(orig_rgb_u8[idx], cv2.COLOR_RGB2BGR)
                faces = app.get(bgr)
                if not faces:
                    sampled_alphas.append(0.0)
                    continue
                face = max(
                    faces,
                    key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]),
                )
                pose = getattr(face, "pose", None)
                if pose is not None and len(pose) >= 3:
                    pitch, yaw, roll = float(pose[0]), float(pose[1]), float(pose[2])
                    w_yaw = 1.0 - _smoothstep(yaw_low, float(max_yaw), abs(yaw))
                    w_pitch = 1.0 - _smoothstep(pitch_low, float(max_pitch), abs(pitch))
                    w_roll = 1.0 - _smoothstep(roll_low, float(max_roll), abs(roll))
                else:
                    w_yaw = w_pitch = w_roll = 1.0

                lm106 = getattr(face, "landmark_2d_106", None)
                if lm106 is not None and len(lm106) >= 97:
                    ear = _eye_aspect_ratio_106(lm106)
                    w_ear = _smoothstep(float(blink_ear_min), ear_high, ear)
                else:
                    w_ear = 1.0

                det = float(getattr(face, "det_score", 1.0))
                w_det = _smoothstep(float(min_det_score), det_high, det)
                sampled_alphas.append(w_yaw * w_pitch * w_roll * w_ear * w_det)

            if len(sample_idxs) < num_frames:
                raw_alphas = np.interp(np.arange(num_frames), sample_idxs, sampled_alphas).tolist()
            else:
                raw_alphas = sampled_alphas

            alphas = _gaussian_smooth_1d(raw_alphas, float(temporal_smooth))
            alpha_t = torch.tensor(alphas, dtype=torch.float32, device=swap_f.device).view(-1, 1, 1, 1)
            blended_rgb = torch.lerp(orig_f[..., :3], swap_f[..., :3], alpha_t).clamp(0.0, 1.0)
            out = torch.cat([blended_rgb, swap_f[..., 3:]], dim=-1) if swap_f.shape[-1] > 3 else blended_rgb

            elapsed = time.perf_counter() - t0
            LOGGER.info(
                "[Wan22StudioSmartFaceBlend] %d frames (stride=%d) via %s in %.2fs | alpha min=%.2f mean=%.2f max=%.2f",
                num_frames,
                stride,
                active_provider,
                elapsed,
                min(alphas),
                sum(alphas) / max(1, len(alphas)),
                max(alphas),
            )
            return (out.to(dtype=swapped_images.dtype),)
        finally:
            if app is not None:
                del app
            gc.collect()


class Wan22StudioVRAMCleanup:
    """Lightweight pass-through VRAM cleanup node between heavy video decoding/upscaling stages."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "images": ("IMAGE",),
                "latent": ("LATENT",),
            },
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("images", "latent")
    FUNCTION = "cleanup"
    CATEGORY = "Wan 2.2 Video Studio"

    def cleanup(self, images=None, latent=None):
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception as exc:
                LOGGER.debug("cuda.empty_cache skipped: %s", exc)
        try:
            import comfy.model_management as mm  # type: ignore

            mm.soft_empty_cache()
        except Exception:
            pass
        return (images, latent)
