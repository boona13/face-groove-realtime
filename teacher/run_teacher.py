"""Teacher renders on the pod: SYSTMS-Pose workflow 04 (Sapiens2 -> Face Motion FX -> Wan 2.2 Fun VACE A14B fp8, 4-step
LightX2V), converted from the UI workflow with ComfyUI's /object_info, run on our faces with the moves locked to 120 BPM.
Also saves the pose-dot video of each clip (the student's future input).
python3 run_teacher.py <workflow.json> <out_dir> face_a.png,face_b.png motion1,motion2 [seed]"""
import json, sys, time, urllib.request, os, shutil, copy, random
API = "http://127.0.0.1:8188"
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
wf_path, out_dir, faces, motions = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(",")
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
os.makedirs(out_dir, exist_ok=True)
info = get("/object_info"); wf = json.load(open(wf_path)); base = convert(wf, info)
by_type = {}
for k, v in base.items(): by_type.setdefault(v["class_type"], []).append(k)
fx = by_type["SystmsPoseFaceFX"][0]; load = by_type["LoadImage"][0]; save = by_type["SaveVideo"][0]
draw = by_type["SystmsPoseDrawSapiens2"][0]
pos = [k for k in by_type["CLIPTextEncode"] if "blurry" not in base[k]["inputs"]["text"]][0]
ks = by_type["KSamplerAdvanced"]
print("converted", len(base), "nodes; fx", base[fx]["inputs"])
for face in faces:
    for motion in motions:
        p = copy.deepcopy(base)
        p[load]["inputs"]["image"] = face
        p[fx]["inputs"].update({"motion": motion, "bpm": 120.0, "fps": 16.0, "beats_per_cycle": 2.0, "total_frames": 81,
                                "playback": "ping_pong" if motion in ("strong_wink", "crossed_eyes_goofy") else "loop"})
        p[pos]["inputs"]["text"] = BASE + HINTS.get(motion, motion.replace("_", " ")) + "."
        for k in ks:
            if "noise_seed" in p[k]["inputs"]: p[k]["inputs"]["noise_seed"] = seed
        tag = f"{os.path.splitext(face)[0]}_{motion}"
        p[save]["inputs"].update({"filename_prefix": f"fg/{tag}", "format": "auto", "codec": "auto"})
        # the pose-dot video as well
        p["900"] = {"class_type": "CreateVideo", "inputs": {"images": [draw, 0], "fps": 16.0}}
        p["901"] = {"class_type": "SaveVideo", "inputs": {"video": ["900", 0], "filename_prefix": f"fg/{tag}_dots", "format": "auto", "codec": "auto"}}
        t0 = time.time(); pid = post("/prompt", {"prompt": p})["prompt_id"]
        while True:
            time.sleep(3); h = get("/history/" + pid)
            if pid in h:
                st = h[pid].get("status", {})
                if st.get("completed") or st.get("status_str") in ("success", "error"): break
        ok = h[pid].get("status", {}).get("status_str")
        outs = []
        for nid, o in h[pid].get("outputs", {}).items():
            for key in ("images", "videos", "gifs"):
                for f in o.get(key, []):
                    src = os.path.join("/root/ComfyUI/output", f.get("subfolder", ""), f["filename"])
                    if os.path.exists(src): shutil.copy(src, out_dir); outs.append(f["filename"])
        print(f"{tag}: {ok} in {time.time() - t0:.0f} s -> {outs}", flush=True)
        if ok == "error": print(json.dumps(h[pid].get("status", {}))[:2000])
print("ALL_DONE")
