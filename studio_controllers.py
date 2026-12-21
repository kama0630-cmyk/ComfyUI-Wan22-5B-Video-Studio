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


def _sanitize_shot_name(raw_name: str) -> str:
    """Strip Windows-forbidden characters and path separators from shot names."""
    import re

    cleaned = re.sub(r'[:/\\*?"<>|\r\n\t]+', "_", str(raw_name or "").strip())
    cleaned = cleaned.strip(" ._")
    return cleaned or "shot_01"


class Wan22StudioFirstLastFrameLatent:
    """48-channel Wan 2.2 5B TI2V latent builder with optional end_image and 1-click loop_to_start."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "width": ("INT", {"default": 1280, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 704, "min": 32, "max": 8192, "step": 32}),
                "length": ("INT", {"default": 121, "min": 1, "max": 8192, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
                "loop_to_start": ("BOOLEAN", {"default": False}),
                "end_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "start_image": ("IMAGE",),
                "end_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "generate"
    CATEGORY = "Wan 2.2 Video Studio"

    def generate(
        self,
        vae,
        width: int,
        height: int,
        length: int,
        batch_size: int,
        loop_to_start: bool = False,
        end_strength: float = 1.0,
        start_image=None,
        end_image=None,
    ):
        import comfy.latent_formats  # type: ignore
        import comfy.model_management as mm  # type: ignore
        import comfy.utils  # type: ignore

        t_len = ((int(length) - 1) // 4) + 1
        latent = torch.zeros(
            [1, 48, t_len, int(height) // 16, int(width) // 16],
            device=mm.intermediate_device(),
        )

        target_end = end_image if end_image is not None else (
            start_image[:1] if (loop_to_start and start_image is not None) else None
        )

        if start_image is None and target_end is None:
            out_latent = {"samples": latent.repeat((int(batch_size),) + (1,) * (latent.ndim - 1))}
            return (out_latent,)

        mask = torch.ones(
            [1, 1, t_len, latent.shape[-2], latent.shape[-1]],
            device=mm.intermediate_device(),
        )

        if start_image is not None:
            s_img = comfy.utils.common_upscale(
                start_image[: int(length)].movedim(-1, 1),
                int(width),
                int(height),
                "bilinear",
                "center",
            ).movedim(1, -1)
            latent_temp = vae.encode(s_img)
            t_write = min(int(latent_temp.shape[-3]), t_len)
            latent[:, :, :t_write] = latent_temp[:, :, :t_write]
            mask[:, :, :t_write] = 0.0

        eff_end_strength = max(0.0, min(1.0, float(end_strength)))
        if target_end is not None and eff_end_strength > 0.0 and t_len >= 2:
            e_img = comfy.utils.common_upscale(
                target_end[:1].movedim(-1, 1),
                int(width),
                int(height),
                "bilinear",
                "center",
            ).movedim(1, -1)
            end_latent = vae.encode(e_img)
            latent[:, :, -1:] = end_latent[:, :, :1]
            mask[:, :, -1:] = 1.0 - eff_end_strength

        latent_format = comfy.latent_formats.Wan22()
        latent = latent_format.process_out(latent) * mask + latent * (1.0 - mask)
        rep = (int(batch_size),) + (1,) * (latent.ndim - 1)
        out_latent = {
            "samples": latent.repeat(rep),
            "noise_mask": mask.repeat(rep),
        }
        return (out_latent,)


class Wan22StudioPresetDeck:
    """1-Click sampler and engine profile selector for Wan 2.2 5B workflows."""

    PRESET_FAST = "1: FastWan 10-Step (Default — Fast & Sharp)"
    PRESET_BASE = "2: Base 20-Step (High Quality — No Speed LoRA)"
    PRESET_LONG = "3: Long 6s+ Safe (FastWan + RifleX)"
    PRESET_CUSTOM = "4: Custom (Manual)"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (
                    [cls.PRESET_FAST, cls.PRESET_BASE, cls.PRESET_LONG, cls.PRESET_CUSTOM],
                    {"default": cls.PRESET_FAST},
                ),
                "manual_steps": ("INT", {"default": 10, "min": 1, "max": 60, "step": 1}),
                "manual_cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 12.0, "step": 0.1}),
                "manual_shift": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 12.0, "step": 0.5}),
                "manual_nag": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 10.0, "step": 0.5}),
            },
        }

    RETURN_TYPES = ("INT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("steps", "cfg", "shift", "nag_scale", "preset_info")
    FUNCTION = "select"
    CATEGORY = "Wan 2.2 Video Studio"

    def select(
        self,
        preset: str,
        manual_steps: int,
        manual_cfg: float,
        manual_shift: float,
        manual_nag: float,
    ):
        p = str(preset or "")
        if p.startswith("1:"):
            return (10, 1.0, 5.0, 4.0, "FastWan 10-step | CFG 1.0 | euler/simple | NAG 4.0")
        if p.startswith("2:"):
            return (20, 5.0, 5.0, 0.0, "Base 20-step | CFG 5.0 | uni_pc/simple | Bypass FastWan LoRA + Option A")
        if p.startswith("3:"):
            return (10, 1.0, 6.0, 4.0, "Long 6s+ Safe | FastWan 10-step | euler/simple | Enable Option B (RifleX)")
        return (
            int(manual_steps),
            float(manual_cfg),
            float(manual_shift),
            float(manual_nag),
            f"Custom | {int(manual_steps)} steps | CFG {float(manual_cfg):.1f} | Shift {float(manual_shift):.1f} | NAG {float(manual_nag):.1f}",
        )


class Wan22StudioLoopSeamMaster:
    """Seamless loop post-processor (crossfade / ping-pong / tail trim) and subtle bottom CTA overlay."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "loop_mode": (["Off", "Crossfade Seam", "Ping-Pong Smooth"], {"default": "Off"}),
                "seam_frames": ("INT", {"default": 8, "min": 0, "max": 32, "step": 1}),
                "trim_tail_frames": ("INT", {"default": 0, "min": 0, "max": 24, "step": 1}),
                "end_card_mode": (["Off", "Subtle Bottom CTA"], {"default": "Off"}),
                "end_card_text": ("STRING", {"default": "", "multiline": False}),
                "end_card_frames": ("INT", {"default": 36, "min": 12, "max": 96, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "process"
    CATEGORY = "Wan 2.2 Video Studio"

    @staticmethod
    def _apply_bottom_cta(frames: torch.Tensor, text: str, card_frames: int) -> torch.Tensor:
        import math
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        n, h, w, c = frames.shape
        if n <= 0 or not text:
            return frames
        k = min(max(1, int(card_frames)), n)
        fade_len = max(1, min(12, k // 2))

        bar_h = max(36, int(round(h * 0.085)))
        overlay_rgba = Image.new("RGBA", (w, bar_h), (10, 12, 18, 178))
        draw = ImageDraw.Draw(overlay_rgba)

        font_size = max(16, int(round(bar_h * 0.42)))
        font = None
        for font_path in (
            "DejaVuSans-Bold.ttf",
            "C:\\Windows\\Fonts\\malgunbd.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
        ):
            try:
                font = ImageFont.truetype(font_path, font_size)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = max(12, (w - tw) // 2)
        ty = max(4, (bar_h - th) // 2 - bbox[1])
        draw.text((tx, ty), text, fill=(255, 255, 255, 242), font=font)

        ov_np = np.asarray(overlay_rgba, dtype=np.float32) / 255.0
        ov_rgb = torch.from_numpy(ov_np[..., :3]).to(device=frames.device, dtype=torch.float32)
        ov_alpha_base = torch.from_numpy(ov_np[..., 3:4]).to(device=frames.device, dtype=torch.float32)

        out = frames.clone()
        start_idx = n - k
        y0 = h - bar_h
        for i in range(k):
            t_fade = min(1.0, float(i + 1) / float(fade_len))
            smooth_fade = 0.5 - 0.5 * math.cos(math.pi * t_fade)
            a = ov_alpha_base * smooth_fade
            region = out[start_idx + i, y0:h, :, :3].to(dtype=torch.float32)
            out[start_idx + i, y0:h, :, :3] = (region * (1.0 - a) + ov_rgb * a).clamp(0.0, 1.0).to(dtype=out.dtype)
        return out

    def process(
        self,
        images: torch.Tensor,
        loop_mode: str = "Off",
        seam_frames: int = 8,
        trim_tail_frames: int = 0,
        end_card_mode: str = "Off",
        end_card_text: str = "",
        end_card_frames: int = 36,
    ):
        trim = max(0, int(trim_tail_frames))
        if loop_mode == "Off" and trim == 0 and (end_card_mode == "Off" or not str(end_card_text or "").strip()):
            return (images,)

        out = images
        if trim > 0 and out.shape[0] > trim + 4:
            out = out[:-trim]

        n = int(out.shape[0])
        if loop_mode == "Crossfade Seam" and n >= 8:
            k = min(max(0, int(seam_frames)), n // 4)
            if k >= 2:
                head = out[:k].to(dtype=torch.float32)
                tail = out[-k:].to(dtype=torch.float32)
                idx = torch.linspace(0.0, 1.0, steps=k, device=out.device, dtype=torch.float32)
                # Cosine crossfade: frame 0 starts blended from tail and smoothly settles into head
                w_head = (0.5 - 0.5 * torch.cos(torch.pi * idx)).view(k, 1, 1, 1)
                blended = (tail * (1.0 - w_head) + head * w_head).clamp(0.0, 1.0).to(dtype=out.dtype)
                out = torch.cat([blended, out[k:-k]], dim=0)
        elif loop_mode == "Ping-Pong Smooth" and n >= 3:
            rev_interior = torch.flip(out[1:-1], dims=[0])
            out = torch.cat([out, rev_interior], dim=0)

        text_clean = str(end_card_text or "").strip()
        if end_card_mode == "Subtle Bottom CTA" and text_clean:
            out = self._apply_bottom_cta(out, text_clean, int(end_card_frames))

        return (out,)


class Wan22StudioShotHandoff:
    """Extracts last frame for multi-shot chaining and optionally saves PNG + metadata JSON."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "save_handoff": ("BOOLEAN", {"default": False}),
                "shot_name": ("STRING", {"default": "shot_01", "multiline": False}),
                "fps": ("INT", {"default": 48, "min": 1, "max": 240, "step": 1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "prompt_note": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("images", "last_frame", "handoff_json")
    FUNCTION = "handoff"
    CATEGORY = "Wan 2.2 Video Studio"

    def handoff(
        self,
        images: torch.Tensor,
        save_handoff: bool = False,
        shot_name: str = "shot_01",
        fps: int = 48,
        seed: int = 42,
        prompt_note: str = "",
    ):
        import json
        import numpy as np
        from PIL import Image

        last_frame = images[-1:]
        safe_name = _sanitize_shot_name(shot_name)
        meta = {
            "shot_name": safe_name,
            "frame_count": int(images.shape[0]),
            "width": int(images.shape[2]),
            "height": int(images.shape[1]),
            "fps": int(fps),
            "duration_sec": round(float(images.shape[0]) / float(max(1, int(fps))), 3),
            "seed": int(seed),
            "prompt_note": str(prompt_note or ""),
            "saved": False,
        }

        if save_handoff:
            try:
                import folder_paths  # type: ignore

                out_dir = os.path.join(folder_paths.get_output_directory(), "shot_handoff")
            except Exception:
                out_dir = os.path.join(os.getcwd(), "output", "shot_handoff")
            os.makedirs(out_dir, exist_ok=True)
            img_path = os.path.join(out_dir, f"{safe_name}_last.png")
            meta_path = os.path.join(out_dir, f"{safe_name}_meta.json")

            arr = (
                (last_frame[0, ..., :3].detach().cpu().numpy().clip(0.0, 1.0) * 255.0)
                .round()
                .astype(np.uint8)
            )
            Image.fromarray(arr).save(img_path)
            meta["saved"] = True
            meta["last_frame_file"] = os.path.basename(img_path)
            meta["meta_file"] = os.path.basename(meta_path)
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2, ensure_ascii=False)
            LOGGER.info("[Wan22StudioShotHandoff] Saved %s & %s", img_path, meta_path)

        return (images, last_frame, json.dumps(meta, ensure_ascii=False))


class Wan22StudioAudioRouter:
    """Lazy-evaluated 4-mode audio router (Silent / ACE-Step 1.5 AI BGM / External Audio / Mode 2 Driving Audio)."""

    MODE_SILENT = "1: 🔇 Silent (Off — Default)"
    MODE_AI_BGM = "2: 🎵 AI BGM (ACE-Step 1.5 MIT)"
    MODE_EXTERNAL = "3: 📂 External Audio (MP3 / WAV)"
    MODE_MODE2 = "4: 🎥 Driving Video Audio (Mode 2)"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_mode": (
                    [cls.MODE_SILENT, cls.MODE_AI_BGM, cls.MODE_EXTERNAL, cls.MODE_MODE2],
                    {"default": cls.MODE_SILENT},
                ),
                "duration_sec": ("INT", {"default": 5, "min": 1, "max": 60, "step": 1}),
                "volume_db": ("FLOAT", {"default": 0.0, "min": -24.0, "max": 12.0, "step": 0.5}),
                "fade_out_sec": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 3.0, "step": 0.1}),
            },
            "optional": {
                "ai_bgm_audio": ("AUDIO", {"lazy": True}),
                "external_audio": ("AUDIO", {"lazy": True}),
                "mode2_audio": ("AUDIO", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("audio", "duration_float", "audio_info")
    FUNCTION = "route"
    CATEGORY = "Wan 2.2 Video Studio"

    def check_lazy_status(self, audio_mode, **kwargs):
        m = str(audio_mode or "")
        if m.startswith("2:"):
            return ["ai_bgm_audio"] if kwargs.get("ai_bgm_audio") is None else []
        if m.startswith("3:"):
            return ["external_audio"] if kwargs.get("external_audio") is None else []
        if m.startswith("4:"):
            return ["mode2_audio"] if kwargs.get("mode2_audio") is None else []
        return []

    @staticmethod
    def _process_audio(
        audio_dict: dict | None,
        duration_sec: int,
        volume_db: float,
        fade_out_sec: float,
        auto_normalize: bool = False,
        pick_active_window: bool = False,
    ) -> tuple[dict | None, str]:
        if audio_dict is None or not isinstance(audio_dict, dict):
            return (None, "no audio")
        try:
            wf = audio_dict.get("waveform")
            sr = int(audio_dict.get("sample_rate", 44100) or 44100)
        except Exception as exc:
            LOGGER.warning("[Wan22StudioAudioRouter] Audio input unreadable (%s); falling back to silent.", exc)
            return (None, "silent fallback (unreadable audio)")
        if wf is None or not hasattr(wf, "shape") or wf.numel() == 0 or int(wf.shape[-1]) == 0:
            return (None, "empty waveform")

        out = wf.clone().to(dtype=torch.float32)
        target_samples = max(1, int(round(float(duration_sec) * float(sr))))
        orig_len = int(out.shape[-1])
        best_start = 0

        if orig_len > target_samples:
            if pick_active_window:
                # Slide a window across AI-generated tracks (e.g. 15s+) to skip quiet intros
                # and extract the highest-energy musical phrase matching the video length.
                stride = max(1, sr // 4)
                flat_sq = out.pow(2)
                reduce_dims = tuple(range(flat_sq.ndim - 1))
                mono_sq = flat_sq.mean(dim=reduce_dims) if reduce_dims else flat_sq
                best_energy = -1.0
                for start in range(0, orig_len - target_samples + 1, stride):
                    e = float(mono_sq[start : start + target_samples].mean().item())
                    if e > best_energy:
                        best_energy = e
                        best_start = start
                out = out[..., best_start : best_start + target_samples]
                if best_start > 0:
                    fi_samples = min(max(2, int(round(0.08 * float(sr)))), int(out.shape[-1]))
                    t_fi = torch.linspace(0.0, 1.0, steps=fi_samples, device=out.device, dtype=torch.float32)
                    fi_curve = 0.5 * (1.0 - torch.cos(torch.pi * t_fi))
                    out[..., :fi_samples] = out[..., :fi_samples] * fi_curve
            else:
                out = out[..., :target_samples]

        norm_tag = ""
        if auto_normalize:
            peak = float(out.abs().max().item())
            if peak > 1e-4:
                target_peak = 0.8414  # -1.5 dBFS
                norm_gain = min(target_peak / peak, 63.1)  # cap at +36 dB
                out = out * norm_gain
                import math as _math
                norm_tag = f" | norm {20.0 * _math.log10(max(norm_gain, 1e-6)):+.1f}dB"

        gain = float(10.0 ** (float(volume_db) / 20.0))
        if abs(gain - 1.0) > 1e-4:
            out = out * gain

        total_samples = int(out.shape[-1])
        fade_samples = min(max(0, int(round(float(fade_out_sec) * float(sr)))), total_samples)
        if fade_samples >= 2:
            t = torch.linspace(0.0, 1.0, steps=fade_samples, device=out.device, dtype=torch.float32)
            curve = 0.5 * (1.0 + torch.cos(torch.pi * t))
            out[..., -fade_samples:] = out[..., -fade_samples:] * curve

        out = out.clamp(-1.0, 1.0).to(dtype=wf.dtype)
        dur = float(out.shape[-1]) / float(max(1, sr))
        win_tag = f" | crop@{best_start / float(max(1, sr)):.2f}s" if best_start > 0 else ""
        return (
            {"waveform": out, "sample_rate": sr},
            f"{dur:.2f}s @ {sr}Hz{win_tag}{norm_tag} | {float(volume_db):+.1f}dB | fade {float(fade_out_sec):.1f}s",
        )

    def route(
        self,
        audio_mode: str,
        duration_sec: int,
        volume_db: float = 0.0,
        fade_out_sec: float = 0.4,
        ai_bgm_audio=None,
        external_audio=None,
        mode2_audio=None,
    ):
        m = str(audio_mode or "")
        dur_f = float(duration_sec)
        if m.startswith("1:"):
            return (None, dur_f, "Silent (no audio track)")
        if m.startswith("2:"):
            processed, info = self._process_audio(
                ai_bgm_audio,
                int(duration_sec),
                float(volume_db),
                float(fade_out_sec),
                auto_normalize=True,
                pick_active_window=True,
            )
            return (processed, dur_f, f"AI BGM (ACE-Step 1.5) | {info}")
        if m.startswith("3:"):
            processed, info = self._process_audio(
                external_audio,
                int(duration_sec),
                float(volume_db),
                float(fade_out_sec),
                auto_normalize=False,
                pick_active_window=False,
            )
            return (processed, dur_f, f"External Audio | {info}")
        processed, info = self._process_audio(
            mode2_audio,
            int(duration_sec),
            float(volume_db),
            float(fade_out_sec),
            auto_normalize=False,
            pick_active_window=False,
        )
        return (processed, dur_f, f"Mode 2 Driving Audio | {info}")
