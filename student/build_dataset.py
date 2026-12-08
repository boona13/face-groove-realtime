"""Teacher clips -> student training arrays (runs on the pod).
For every clip: the real photo and the 81 Wan 2.2 VACE frames, cropped to an aligned 256 x 256 face (eyes and mouth at fixed
places, the same crop the lens makes from Snap's landmarks), plus the 54 shared points (C layout, below) for the base pose
and every target frame, in crop pixels.
python3 build_dataset.py /root/data /root/ComfyUI/input /root/ds
C layout (follows Snap's 93-landmark order so the lens needs no mapping):
  0-4 brow screen-left (outer->inner)   5-9 brow screen-right (inner->outer)   10-13 nose bridge (top->tip)
  14-18 nose base (left->right)   19-24 eye screen-left (Snap 36..41)   25-30 eye screen-right (Snap 42..47)
  31-42 outer lips (Snap 48..59)   43-50 inner lips (Snap 60..67)   51 iris screen-left (75)   52 iris screen-right (84)   53 chin (8)
Snap indices for the lens: [17..26, 27..30, 31..35, 36..47, 48..67, 75, 84, 8]."""
import json, os, sys, glob
import numpy as np, cv2

S = 256
# canonical places in the crop: eye centres and mouth centre
CANON = np.array([[87.0, 108.0], [169.0, 108.0], [128.0, 194.0]], np.float32)
G = {  # Goliath308 groups (core/goliath308.py); "l_" = subject's left = screen right
    "r_brow_upper": [78, 84, 81, 83, 80], "l_brow_upper": [87, 92, 90, 93, 89],
    "nose_bridge": [70, 71, 74, 73, 75, 72], "nose_base": list(range(178, 188)),
    "r_upper": list(range(122, 137)), "r_lower": list(range(163, 178)), "l_upper": list(range(98, 113)), "l_lower": list(range(146, 161)),
    "upper_outer": [190, 192, 193, 196, 197, 198, 199], "lower_outer": [191, 194, 195, 200, 201, 202, 203],
    "upper_inner": [206, 208, 209, 212, 213, 214, 215], "lower_inner": [207, 210, 211, 216, 217, 218, 219],
}

def along_x(P, xs):
    """y of the polyline P (sorted by x) at the given x positions"""
    P = P[np.argsort(P[:, 0])]
    return np.stack([xs, np.interp(xs, P[:, 0], P[:, 1])], 1)

def to_c(k):
    """308 points (x, y) -> the 54 shared points"""
    k = np.asarray(k, np.float32)[:, :2]
    out = []
    a = k[G["r_brow_upper"]]; out += list(a[np.argsort(a[:, 0])])
    a = k[G["l_brow_upper"]]; out += list(a[np.argsort(a[:, 0])])
    nb = k[G["nose_bridge"]]; nb = nb[np.argsort(nb[:, 1])]
    t = np.linspace(0, 1, len(nb)); tt = np.linspace(0, 1, 4)
    out += list(np.stack([np.interp(tt, t, nb[:, 0]), np.interp(tt, t, nb[:, 1])], 1))
    ns = k[G["nose_base"]]; xs = np.linspace(ns[:, 0].min(), ns[:, 0].max(), 5)
    low = ns[ns[:, 1] >= np.median(ns[:, 1])]
    out += list(along_x(low if len(low) >= 2 else ns, xs))
    # eye screen-left = subject's right: outer 121, inner 120
    o, i = k[121], k[120]
    up = along_x(k[G["r_upper"]], np.array([o[0] + (i[0] - o[0]) / 3, o[0] + 2 * (i[0] - o[0]) / 3]))
    lo = along_x(k[G["r_lower"]], np.array([i[0] + (o[0] - i[0]) / 3, i[0] + 2 * (o[0] - i[0]) / 3]))
    out += [o, up[0], up[1], i, lo[0], lo[1]]
    # eye screen-right = subject's left: inner 96, outer 97
    i, o = k[96], k[97]
    up = along_x(k[G["l_upper"]], np.array([i[0] + (o[0] - i[0]) / 3, i[0] + 2 * (o[0] - i[0]) / 3]))
    lo = along_x(k[G["l_lower"]], np.array([o[0] + (i[0] - o[0]) / 3, o[0] + 2 * (i[0] - o[0]) / 3]))
    out += [i, up[0], up[1], o, lo[0], lo[1]]
    # outer lips: left corner, upper left->right, right corner, lower right->left
    c1, c2 = k[188], k[189]
    L, R = (c1, c2) if c1[0] < c2[0] else (c2, c1)
    fr = np.array([0.17, 0.33, 0.5, 0.67, 0.83])
    xs = L[0] + (R[0] - L[0]) * fr
    out += [L] + list(along_x(np.vstack([k[G["upper_outer"]], L, R]), xs)) + [R] + list(along_x(np.vstack([k[G["lower_outer"]], L, R]), xs[::-1]))
    c1, c2 = k[204], k[205]
    L, R = (c1, c2) if c1[0] < c2[0] else (c2, c1)
    xs = L[0] + (R[0] - L[0]) * np.array([0.25, 0.5, 0.75])
    out += [L] + list(along_x(np.vstack([k[G["upper_inner"]], L, R]), xs)) + [R] + list(along_x(np.vstack([k[G["lower_inner"]], L, R]), xs[::-1]))
    out += [k[281], k[272]]
    out += [k[76] if k[76][1] > k[77][1] else k[77]]
    C = np.array(out, np.float32)
    assert C.shape == (54, 2), C.shape
    return C

def align(C):
    """similarity transform (2x3) taking eye centres + mouth centre of C to the canonical crop places"""
    src = np.array([C[19:25].mean(0), C[25:31].mean(0), (C[31] + C[37]) / 2], np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, CANON, method=cv2.LMEDS)
    return M.astype(np.float32)

def tx(P, M): return P @ M[:, :2].T + M[:, 2]

if __name__ == "__main__":
    data, inp, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    clips = sorted(p[:-4] for p in glob.glob(os.path.join(data, "*.mp4")) if not p.endswith("_dots.mp4"))
    clips = [c for c in clips if os.path.exists(c + "_kp.json") and os.path.exists(c + "_base.json")]
    N = len(clips); print("clips", N, flush=True)
    frames = np.lib.format.open_memmap(os.path.join(out, "frames.npy"), "w+", np.uint8, (N, 81, S, S, 3))
    refs = np.zeros((N, S, S, 3), np.uint8); basec = np.zeros((N, 54, 2), np.float32); tgtc = np.zeros((N, 81, 54, 2), np.float32)
    meta = []
    for n, c in enumerate(clips):
        name = os.path.basename(c); face = name[:8]; move = name[9:]
        kp = json.load(open(c + "_kp.json")); base = json.load(open(c + "_base.json"))[0]
        W, H = base["canvas_width"], base["canvas_height"]
        s = max(512 / W, 704 / H); off = np.array([(W * s - 512) / 2, (H * s - 704) / 2], np.float32)   # ImageScale "center"
        v = lambda P: P * s - off
        Cb = v(to_c(base["people"][0]["keypoints_2d"]))
        M = align(Cb)
        img = cv2.imread(os.path.join(inp, face + ".png"))[:, :, ::-1]
        img = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
        img = img[int(round(off[1])):int(round(off[1])) + 704, int(round(off[0])):int(round(off[0])) + 512]
        refs[n] = cv2.warpAffine(np.ascontiguousarray(img), M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
        basec[n] = tx(Cb, M)
        cap = cv2.VideoCapture(c + ".mp4"); t = 0
        while t < 81:
            ok, fr = cap.read()
            if not ok: break
            frames[n, t] = cv2.warpAffine(fr[:, :, ::-1].copy(), M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
            t += 1
        while t < 81: frames[n, t] = frames[n, t - 1]; t += 1
        for t in range(81):
            tgtc[n, t] = tx(v(to_c(kp[min(t, len(kp) - 1)]["people"][0]["keypoints_2d"])), M)
        meta.append({"clip": name, "face": face, "move": move})
        if n % 25 == 0: print(n, name, flush=True)
    frames.flush()
    np.save(os.path.join(out, "refs.npy"), refs); np.save(os.path.join(out, "basec.npy"), basec); np.save(os.path.join(out, "tgtc.npy"), tgtc)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    print("DATASET_DONE", N)
