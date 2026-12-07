"""Core studio controllers for ComfyUI-Wan22-5B-Video-Studio.

Provides:
- Wan22StudioAutoSize: Automatic aspect-ratio scaling (16px aligned) and Wan 2.2 4n+1 frame calculation.
- Wan22StudioModeSwitch: Lazy-evaluated unified mode router (Standard TI2V vs FunControl Motion Transfer).
- Wan22StudioColorMatch: Temporally consistent PyTorch MKL / Mean-Std color & skin-tone matcher.
- Wan22StudioVRAMCleanup: Lightweight built-in pass-through VRAM cleanup between video stages.
"""

from __future__ import annotations

import gc
import logging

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
