"""Gate video: for held-out faces, the student vs the teacher on every frame of every move.
python3 -I eval_video.py <ds_dir> <student.pt> <out.mp4> [n_faces]
Columns: target dots | student (phone model) | teacher (Wan 2.2 VACE). The student sees only the real photo + dots."""
import json, os, sys, subprocess, tempfile
import numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_student as T
ds, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
nf = int(sys.argv[4]) if len(sys.argv) > 4 else 3
meta = json.load(open(os.path.join(ds, "meta.json")))
faces = sorted(set(m["face"] for m in meta)); val = faces[-max(1, len(faces) // 10):][:nf]
fr = np.load(os.path.join(ds, "frames.npy"), mmap_mode="r"); ref = np.load(os.path.join(ds, "refs.npy")); bc = np.load(os.path.join(ds, "basec.npy")); tc = np.load(os.path.join(ds, "tgtc.npy"))
dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
net = (T.FlowStudent() if T.FLOW else T.FaceStudent()); net.load_state_dict(torch.load(ckpt, map_location="cpu")); net = net.to(dev).eval()
tmp = tempfile.mkdtemp(); k = 0
font = cv2.FONT_HERSHEY_SIMPLEX
with torch.no_grad():
    for face in val:
        for n, m in enumerate(meta):
            if m["face"] != face: continue
            photo = torch.from_numpy(ref[n].astype(np.float32) / 255).permute(2, 0, 1)[None].to(dev)
            db = torch.from_numpy(T.render_dots(bc[n])).permute(2, 0, 1)[None].to(dev)
            for t in range(81):
                dt_ = T.render_dots(tc[n, t])
                o = net(photo, db, torch.from_numpy(dt_).permute(2, 0, 1)[None].to(dev))[0].permute(1, 2, 0).cpu().numpy()
                teach = np.clip(ref[n].astype(np.float32) + fr[n, t].astype(np.float32) - fr[n, 0].astype(np.float32), 0, 255) if T.DIFF_TARGET else fr[n, t].astype(np.float32)
                row = np.concatenate([(dt_ * 255).astype(np.uint8), (o * 255).astype(np.uint8), teach.astype(np.uint8)], 1)
                row = cv2.resize(row, (row.shape[1] * 2, row.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
                for x, lab in ((10, "target dots"), (522, "phone model"), (1034, "teacher")): cv2.putText(row, lab, (x, 30), font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(row, m["move"].replace("_", " "), (10, 500), font, 0.9, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.imwrite(os.path.join(tmp, f"f{k:06d}.jpg"), row[:, :, ::-1]); k += 1
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "16", "-i", os.path.join(tmp, "f%06d.jpg"), "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out], check=True)
print("wrote", out, k, "frames, faces", val)
