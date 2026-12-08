"""Shared by run_teacher.py / run_data.py: ComfyUI API helpers, UI->API workflow converter, SYSTMS prompt hints."""

import json, sys, time, urllib.request, urllib.error, os, shutil, copy, random
API = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
def get(p): return json.load(urllib.request.urlopen(API + p))
def post(p, d):
    r = urllib.request.Request(API + p, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    try: return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e: print("HTTP", e.code, e.read().decode()[:3000]); raise
WIDGET_TYPES = ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
def convert(wf, info):
    links = {l[0]: l for l in wf["links"]}
    api = {}
    for n in wf["nodes"]:
        t = n["type"]
        if t in ("MarkdownNote", "Note") or t not in info: continue
        spec = info[t]["input"]
        order = list(spec.get("required", {}).items()) + list(spec.get("optional", {}).items())
        linked = {i["name"]: links[i["link"]] for i in n.get("inputs", []) if i.get("link") is not None}
        wv = list(n.get("widgets_values") or []); k = 0; inputs = {}
        for name, s in order:
            typ = s[0]; opts = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            is_w = isinstance(typ, list) or typ in WIDGET_TYPES
            ctl = 1 if (typ == "INT" and (name in ("seed", "noise_seed") or opts.get("control_after_generate"))) else 0
            if name in linked:
                l = linked[name]; inputs[name] = [str(l[1]), l[2]]
                if is_w and not opts.get("forceInput"): k += 1 + ctl
                continue
            if is_w and not opts.get("forceInput"):
                if k < len(wv): inputs[name] = wv[k]
                k += 1 + ctl
        api[str(n["id"])] = {"class_type": t, "inputs": inputs}
    return api
sys.path.insert(0, "/root/ComfyUI/custom_nodes/ComfyUI-SYSTMS-Pose")
HINTS = {}
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("fx", "/root/ComfyUI/custom_nodes/ComfyUI-SYSTMS-Pose/engine_face_fx.py")
    src = open(spec.origin).read(); i0 = src.index("PROMPT_HINTS"); i1 = src.index("}\n", i0) + 1
    ns = {}; exec(src[i0:i1], ns); HINTS = ns["PROMPT_HINTS"]
except Exception as e: print("hints", e)
BASE = "Close-up selfie portrait video of the same person, locked camera, photorealistic skin texture, natural light, expressive natural facial motion, "
