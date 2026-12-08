"""Held-out check of a student the way the lens runs it (motion field + only the darkening part of the colour correction).
python3 -I eval_dark.py <ds_dir> <student.pt> [more.pt ...]
Per move: L1 and LPIPS against the teacher, and the share of face pixels where the field folds (a pixel takes its colour from
above where the pixel over it takes it: a copied band, e.g. a second brow). Brow rows: the band between the brows and the eyes."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["FG_DARK"] = "1"
import train_student as T
ds = sys.argv[1]
meta = json.load(open(os.path.join(ds, "meta.json")))
faces = sorted(set(m["face"] for m in meta)); val = set(faces[-max(1, len(faces) // 10):])
idx = [i for i, m in enumerate(meta) if m["face"] in val]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
import lpips
lp = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
data = T.Data(ds, idx, train=False)
for ck in sys.argv[2:]:
    net = T.FlowStudent(); net.load_state_dict(torch.load(ck, map_location="cpu")); net = net.to(dev).eval()
    stats = {}
    with torch.no_grad():
        for i in range(len(data)):
            photo, db, dt, tgt, m = [x[None].to(dev) for x in data[i]]
            out, flow, res = net(photo, db, dt, return_parts=True)
            mv = meta[idx[i // 8]]["move"]
            gy = 1 + flow[:, 1, 1:, :] - flow[:, 1, :-1, :]
            mk = m[:, 0, 1:, :] > 0.5
            band = torch.zeros_like(mk); band[:, 60:100, 40:216] = True    # crop rows between brows (~85) and eyes (108)
            s = stats.setdefault(mv, [[], [], [], []])
            s[0].append((out - tgt).abs().mean().item()); s[1].append(lp(out * 2 - 1, tgt * 2 - 1).mean().item())
            s[2].append(((gy < 0) & mk).float().sum().item() / max(1, mk.sum().item())); s[3].append(((gy < 0) & band).float().mean().item())
    print(os.path.basename(os.path.dirname(ck)) or ck)
    allv = [[], [], [], []]
    for mv, s in sorted(stats.items()):
        print(f"  {mv:22s} L1 {np.mean(s[0]):.4f}  LPIPS {np.mean(s[1]):.4f}  folds face {100 * np.mean(s[2]):.2f}%  brow band {100 * np.mean(s[3]):.2f}%")
        for a, b in zip(allv, s): a += b
    print(f"  {'ALL':22s} L1 {np.mean(allv[0]):.4f}  LPIPS {np.mean(allv[1]):.4f}  folds face {100 * np.mean(allv[2]):.2f}%  brow band {100 * np.mean(allv[3]):.2f}%", flush=True)
