"""ComfyUI custom node: save a POSE_KEYPOINT (list of per-frame dicts) as JSON (Face Groove data generation)."""
import json, os
class FGSavePose:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"keypoints": ("POSE_KEYPOINT",), "path": ("STRING", {"default": "/root/out/pose.json"})}}
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "fg"
    def save(self, keypoints, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        def conv(o):
            try:
                import numpy as np
                if isinstance(o, np.ndarray): return o.tolist()
                if isinstance(o, (np.floating, np.integer)): return o.item()
            except Exception: pass
            return str(o)
        with open(path, "w") as f: json.dump(keypoints, f, default=conv)
        return {}
NODE_CLASS_MAPPINGS = {"FGSavePose": FGSavePose}
