"""Safe runtime fallback for KJNodes SageAttention when sageattention is not installed."""

from __future__ import annotations

import logging
import sys

LOGGER = logging.getLogger("Wan22VideoStudio")


def ensure_sageattention_safe_fallback() -> bool:
    """Wrap PathchSageAttentionKJ.patch so systems without sageattention fall back cleanly."""
    cls = None
    core_nodes = sys.modules.get("nodes")
    if core_nodes is not None:
        cls = getattr(core_nodes, "NODE_CLASS_MAPPINGS", {}).get("PathchSageAttentionKJ")
    if cls is None:
        for mod in list(sys.modules.values()):
            if mod is None:
                continue
            cand = getattr(mod, "PathchSageAttentionKJ", None)
            if isinstance(cand, type) and hasattr(cand, "patch"):
                cls = cand
                break
    if cls is None or getattr(cls, "_wan22_studio_safe_wrapped", False):
        return cls is not None

    orig_patch = cls.patch

    def _safe_patch(self, model, *args, **kwargs):
        try:
            return orig_patch(self, model, *args, **kwargs)
        except Exception as exc:
            LOGGER.warning(
                "[Wan22VideoStudio] SageAttention unavailable (%s); falling back to default PyTorch attention.",
                exc,
            )
            return (model,)

    _safe_patch._wan22_studio_safe_wrapped = True
    cls.patch = _safe_patch
    cls._wan22_studio_safe_wrapped = True
    return True
