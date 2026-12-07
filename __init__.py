from .sage_fallback import ensure_sageattention_safe_fallback
from .studio_controllers import (
    Wan22StudioAutoSize,
    Wan22StudioColorMatch,
    Wan22StudioModeSwitch,
    Wan22StudioSmartFaceBlend,
    Wan22StudioVRAMCleanup,
)

try:
    ensure_sageattention_safe_fallback()
except Exception:
    pass

NODE_CLASS_MAPPINGS = {
    "Wan22StudioAutoSize": Wan22StudioAutoSize,
    "Wan22StudioModeSwitch": Wan22StudioModeSwitch,
    "Wan22StudioColorMatch": Wan22StudioColorMatch,
    "Wan22StudioSmartFaceBlend": Wan22StudioSmartFaceBlend,
    "Wan22StudioVRAMCleanup": Wan22StudioVRAMCleanup,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Wan22StudioAutoSize": "Wan 2.2 Studio Auto-Ratio & Frame Calculator",
    "Wan22StudioModeSwitch": "Wan 2.2 Studio Unified Mode Switch (TI2V / FunControl)",
    "Wan22StudioColorMatch": "Wan 2.2 Studio Temporal Color Match (MKL)",
    "Wan22StudioSmartFaceBlend": "Wan 2.2 Studio Smart Face Blend (Pose & Blink Anti-Ghosting)",
    "Wan22StudioVRAMCleanup": "Wan 2.2 Studio VRAM Cleanup Pass-Through",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
