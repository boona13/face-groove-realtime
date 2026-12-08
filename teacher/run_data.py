"""Teacher data generation (one shard of the face list): SYSTMS-Pose workflow 04 per face x move, saving the Wan 2.2
VACE video, the pose-dot video, the per-frame target keypoints and the base (reference) keypoints. Resumable.
python3 run_data.py <workflow.json> <out_dir> <faces.txt> <shard_k> <n_shards> move:amp,move:amp,..."""
import json, sys, time, urllib.request, os, shutil, copy
sys.path.insert(0, "/root")
from fg_common import convert, get, post, HINTS, BASE  # same converter as the check run
wf_path, out_dir, faces_txt, k, n, moves = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
moves = [(m.split(":")[0], float(m.split(":")[1]) if ":" in m else 1.0) for m in moves.split(",")]
faces = [l.strip() for l in open(faces_txt) if l.strip()][k::n]
os.makedirs(out_dir, exist_ok=True)
OUTROOT = "/root/cout" + str(k)    # this shard's ComfyUI --output-directory
info = get("/object_info"); base = convert(json.load(open(wf_path)), info)
T = {}
for key, v in base.items(): T.setdefault(v["class_type"], []).append(key)
fx = T["SystmsPoseFaceFX"][0]; load = T["LoadImage"][0]; save = T["SaveVideo"][0]; draw = T["SystmsPoseDrawSapiens2"][0]; bank = T["SystmsPoseFaceBank"][0]
pos = [x for x in T["CLIPTextEncode"] if "blurry" not in base[x]["inputs"]["text"]][0]
done = 0; t_all = time.time()
for fi, face in enumerate(faces):
    for motion, amp in moves:
        tag = f"{os.path.splitext(face)[0]}_{motion}"
        if os.path.exists(os.path.join(out_dir, tag + ".mp4")): continue
        p = copy.deepcopy(base)
        p[load]["inputs"]["image"] = face
        p[fx]["inputs"].update({"motion": motion, "bpm": 120.0, "fps": 16.0, "beats_per_cycle": 2.0, "total_frames": 81, "amplitude": amp,
                                "playback": "ping_pong" if motion in ("strong_wink", "crossed_eyes_goofy") else "loop"})
        p[pos]["inputs"]["text"] = BASE + HINTS.get(motion, motion.replace("_", " ")) + "."
        p[save]["inputs"].update({"filename_prefix": f"fgd/{tag}", "format": "auto", "codec": "auto"})
        p["900"] = {"class_type": "CreateVideo", "inputs": {"images": [draw, 0], "fps": 16.0}}
        p["901"] = {"class_type": "SaveVideo", "inputs": {"video": ["900", 0], "filename_prefix": f"fgd/{tag}_dots", "format": "auto", "codec": "auto"}}
        p["902"] = {"class_type": "FGSavePose", "inputs": {"keypoints": [fx, 0], "path": os.path.join(out_dir, tag + "_kp.json")}}
        p["903"] = {"class_type": "FGSavePose", "inputs": {"keypoints": [bank, 1], "path": os.path.join(out_dir, tag + "_base.json")}}
        t0 = time.time()
        try: pid = post("/prompt", {"prompt": p})["prompt_id"]
        except Exception as e: print(f"{tag}: rejected {e}", flush=True); continue
        while True:
            time.sleep(2); h = get("/history/" + pid)
            if pid in h and (h[pid].get("status", {}).get("completed") or h[pid].get("status", {}).get("status_str") in ("success", "error")): break
        ok = h[pid].get("status", {}).get("status_str")
        for nid, o in h[pid].get("outputs", {}).items():
            for key in ("images", "videos", "gifs"):
                for f in o.get(key, []):
                    src = os.path.join(OUTROOT, f.get("subfolder", ""), f["filename"])
                    if os.path.exists(src):
                        dst = tag + ("_dots" if "_dots" in f["filename"] else "") + ".mp4"
                        shutil.move(src, os.path.join(out_dir, dst))
        done += 1
        msg = "" if ok == "success" else json.dumps(h[pid].get("status", {}).get("messages", [])[-1:])[:400]
        print(f"[{done}] {tag}: {ok} {time.time() - t0:.0f} s (avg {(time.time() - t_all) / done:.0f} s) {msg}", flush=True)
print("SHARD_DONE")
