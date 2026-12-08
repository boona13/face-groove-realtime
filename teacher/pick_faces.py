"""Pick N usable FFHQ faces from the extracted shard into ComfyUI/input as fq_XXXXX.png and write faces.txt.
Uses the shard's json metadata when it has face attributes (age, glasses); otherwise takes images in order."""
import os, sys, json, glob, shutil
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
src = "/root/ffhq/x"; dst = "/root/ComfyUI/input"
imgs = sorted(glob.glob(os.path.join(src, "*.png")) + glob.glob(os.path.join(src, "*.jpg")) + glob.glob(os.path.join(src, "*.webp")))
print("images in shard:", len(imgs))
picked = []
for p in imgs:
    stem = os.path.splitext(p)[0]; meta = {}
    for ext in (".json", ".cls", ".txt"):
        if os.path.exists(stem + ext):
            try: meta = json.load(open(stem + ext))
            except Exception: pass
    age = None; glasses = None
    try:
        fa = meta.get("faceAttributes") or (meta[0].get("faceAttributes") if isinstance(meta, list) and meta else None) or {}
        age = fa.get("age"); glasses = fa.get("glasses")
    except Exception: pass
    if age is not None and not (15 <= age <= 65): continue
    if glasses in ("Sunglasses", "SwimmingGoggles"): continue
    picked.append(p)
    if len(picked) >= N: break
names = []
for p in picked:
    name = "fq_" + os.path.basename(os.path.splitext(p)[0])[-5:] + ".png"
    if p.endswith(".png"): shutil.copy(p, os.path.join(dst, name))
    else:
        from PIL import Image; Image.open(p).convert("RGB").save(os.path.join(dst, name))
    names.append(name)
open("/root/faces.txt", "w").write("\n".join(names) + "\n")
print("picked", len(names), names[:5])
