from .sage_fallback import ensure_sageattention_safe_fallback
from .studio_controllers import (
    Wan22StudioAudioRouter,
    Wan22StudioAutoSize,
    Wan22StudioColorMatch,
    Wan22StudioFirstLastFrameLatent,
    Wan22StudioLoopSeamMaster,
    Wan22StudioModeSwitch,
    Wan22StudioPresetDeck,
    Wan22StudioShotHandoff,
    Wan22StudioSmartFaceBlend,
    Wan22StudioVRAMCleanup,
)

try:
    ensure_sageattention_safe_fallback()
except Exception:
    pass

# ComfyUI 0.49.0+ removed comfy.model_management.is_directml_enabled, which
# third-party nodes such as ApplyRifleXRoPE_WanVideo (ComfyUI-KJNodes) still call.
try:
    import comfy.model_management as _comfy_mm
    if not hasattr(_comfy_mm, "is_directml_enabled"):
        _comfy_mm.is_directml_enabled = lambda: False
except Exception:
    pass

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "Wan22StudioAutoSize": Wan22StudioAutoSize,
    "Wan22StudioModeSwitch": Wan22StudioModeSwitch,
    "Wan22StudioColorMatch": Wan22StudioColorMatch,
    "Wan22StudioSmartFaceBlend": Wan22StudioSmartFaceBlend,
    "Wan22StudioVRAMCleanup": Wan22StudioVRAMCleanup,
    "Wan22StudioFirstLastFrameLatent": Wan22StudioFirstLastFrameLatent,
    "Wan22StudioPresetDeck": Wan22StudioPresetDeck,
    "Wan22StudioLoopSeamMaster": Wan22StudioLoopSeamMaster,
    "Wan22StudioShotHandoff": Wan22StudioShotHandoff,
    "Wan22StudioAudioRouter": Wan22StudioAudioRouter,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Wan22StudioAutoSize": "Wan 2.2 Studio Auto-Ratio & Frame Calculator",
    "Wan22StudioModeSwitch": "Wan 2.2 Studio Unified Mode Switch (TI2V / FunControl)",
    "Wan22StudioColorMatch": "Wan 2.2 Studio Temporal Color Match (MKL)",
    "Wan22StudioSmartFaceBlend": "Wan 2.2 Studio Smart Face Blend (Pose & Blink Anti-Ghosting)",
    "Wan22StudioVRAMCleanup": "Wan 2.2 Studio VRAM Cleanup Pass-Through",
    "Wan22StudioFirstLastFrameLatent": "Wan 2.2 Studio First-Last Frame & Loop Latent",
    "Wan22StudioPresetDeck": "Wan 2.2 Studio 1-Click Preset Deck (LED Cockpit)",
    "Wan22StudioLoopSeamMaster": "Wan 2.2 Studio Loop Seam & End-Card Master",
    "Wan22StudioShotHandoff": "Wan 2.2 Studio Shot Handoff (Last Frame + Meta)",
    "Wan22StudioAudioRouter": "Wan 2.2 Studio Audio & BGM Router (Silent / AI BGM / External / Mode 2)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
