"""Distil the teacher (SYSTMS-Pose + Wan 2.2 VACE) into the phone student.
torchrun --nproc_per_node 3 train_student.py /root/ds /root/run [steps]      (smoke test: python3 train_student.py ds run 20 --cpu)
Input: the real face crop (256 x 256, aligned by eyes + mouth) + two dot pictures of the 54 shared points (base pose, target
pose). Output: the face crop with the move applied = photo + learned correction. Loss: L1 + LPIPS (VGG), face region x2.
Export: ONNX with three 1x3x256x256 inputs (photo, dots_base, dots_target) and one output, for SnapML."""
import os, sys, json, math, time, random
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F

S = 256
# dot colours by group, the same on both sides (so a horizontal flip is a valid augmentation); the lens draws the same
GROUP = [0] * 10 + [1] * 4 + [2] * 5 + [3] * 12 + [4] * 12 + [5] * 8 + [6] * 2 + [7]
COLORS = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 0], [1, 0, 1], [1, .3, .3], [.3, 1, 1], [1, .6, 0], [.5, .5, 1]], np.float32)
DOT_R = 2.2
DIFF_TARGET = os.environ.get("FG_DIFF", "1") == "1"

def render_dots(P):
    """54 points (crop pixels) -> HxWx3 float32 dot picture (soft discs, radius DOT_R)"""
    img = np.zeros((S, S, 3), np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    for p, g in zip(P, GROUP):
        x0, y0 = int(p[0]) - 4, int(p[1]) - 4
        if x0 < -8 or y0 < -8 or x0 > S + 8 or y0 > S + 8: continue
        sl = (slice(max(0, y0), min(S, y0 + 9)), slice(max(0, x0), min(S, x0 + 9)))
        d = np.sqrt((xx[sl] - p[0]) ** 2 + (yy[sl] - p[1]) ** 2)
        a = np.clip(DOT_R + 0.5 - d, 0, 1)[..., None]
        img[sl] = np.maximum(img[sl], a * COLORS[g])
    return img

def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
class DW(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                               nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))
        self.r = nn.ReLU(inplace=True)
    def forward(self, x): return self.r(x + self.b(x))
class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.t = nn.ConvTranspose2d(i, o, 2, 2, bias=False); self.c = cbr(o + skip, o)
    def forward(self, x, s): return self.c(torch.cat([self.t(x), s], 1))
class FaceStudent(nn.Module):
    """2.42 M params (9.7 MB fp32, under the 10 MB SnapML limit; a 3.2 M random-weight version ran at 30 fps on a test phone), 9 input channels"""
    def __init__(self, w=(32, 64, 128, 192, 256), nres=4):
        super().__init__()
        c1, c2, c3, c4, c5 = w
        self.e1 = cbr(9, c1); self.e2 = cbr(c1, c2, 2); self.e3 = cbr(c2, c3, 2); self.e4 = cbr(c3, c4, 2); self.e5 = cbr(c4, c5, 2)
        self.mid = nn.Sequential(*[DW(c5) for _ in range(nres)])
        self.u4 = Up(c5, c4, c4); self.u3 = Up(c4, c3, c3); self.u2 = Up(c3, c2, c2); self.u1 = Up(c2, c1, c1)
        self.head = nn.Conv2d(c1, 3, 3, 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)     # starts as "copy the photo"
    def forward(self, photo, dots_b, dots_t):
        x = torch.cat([photo, dots_b, dots_t], 1)
        a = self.e1(x); b = self.e2(a); c = self.e3(b); d = self.e4(c); e = self.mid(self.e5(d))
        y = self.u1(self.u2(self.u3(self.u4(e, d), c), b), a)
        return (photo + torch.tanh(self.head(y))).clamp(0, 1)

FLOW = os.environ.get("FG_FLOW", "1") == "1"
FLOW_PX = 24.0                      # largest pixel shift the flow head can express (crop px)
# fine-tune options (v3.1, double brows): train the way the lens runs (only the darkening part of the colour correction, as the
# lens's resDarkOnly does) so the flow itself must erase the old brow; FG_FOLD = weight of a fold penalty (no pixel may take its
# colour from beyond where its neighbour above / left takes it: that copies a band, e.g. a second brow); FG_INIT = start weights
DARK_ONLY = os.environ.get("FG_DARK", "0") == "1"
FOLD_W = float(os.environ.get("FG_FOLD", "0"))
# FG_MS = box sizes of a blurred-warp loss (e.g. "4,8,16"): the photo is blurred BEFORE it is warped, so inside a flat region
# (a thick brow) the flow still gets a gradient towards where the colour changes (skin below the brow); the target gets the
# same blur. Without it the flow only learns from local edges and leaves the old brow behind (double brows, v3)
MS = [int(k) for k in os.environ.get("FG_MS", "").split(",") if k.strip()]
MS_W = float(os.environ.get("FG_MSW", "1.0"))
def box_blur(x, k):
    return F.interpolate(F.avg_pool2d(x, k, k), size=x.shape[-2:], mode="bilinear", align_corners=False)
def base_grid(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, S, device=dev), torch.linspace(-1, 1, S, device=dev), indexing="ij")
    return torch.stack([xs, ys], -1)[None].expand(n, S, S, 2)
class FlowStudent(FaceStudent):
    """predicts where each output pixel takes its colour from (flow, crop px) + a small colour correction; the lens
    samples the full-resolution camera along the flow, so texture stays sharp and moves like skin"""
    def __init__(self, w=(32, 64, 128, 192, 256), nres=4):
        super().__init__(w, nres)
        self.head = nn.Conv2d(w[0], 5, 3, 1, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def heads(self, photo, dots_b, dots_t):
        x = torch.cat([photo, dots_b, dots_t], 1)
        a = self.e1(x); b = self.e2(a); c = self.e3(b); d = self.e4(c); e = self.mid(self.e5(d))
        h = self.head(self.u1(self.u2(self.u3(self.u4(e, d), c), b), a))
        return torch.tanh(h[:, :2]) * FLOW_PX, torch.tanh(h[:, 2:]) * 0.5
    def forward(self, photo, dots_b, dots_t, return_parts=False):
        flow, res = self.heads(photo, dots_b, dots_t)
        g = base_grid(photo.shape[0], photo.device) + flow.permute(0, 2, 3, 1) * (2.0 / (S - 1))
        warped = F.grid_sample(photo, g, mode="bilinear", padding_mode="zeros" if photo.device.type == "mps" else "border", align_corners=True)
        out = (warped + (res.clamp(max=0) if DARK_ONLY else res)).clamp(0, 1)
        return (out, flow, res) if return_parts else out

def fold_loss(flow, m=None, margin=0.2):
    """source position must keep moving forward along each row and column: 1 + d(flow)/d(pos) >= margin (crop px per px)"""
    gy = 1 + flow[:, 1, 1:, :] - flow[:, 1, :-1, :]; gx = 1 + flow[:, 0, :, 1:] - flow[:, 0, :, :-1]
    py = F.relu(margin - gy); px = F.relu(margin - gx)
    if m is not None: py = py * m[:, 0, 1:, :]; px = px * m[:, 0, :, 1:]
    return py.mean() + px.mean()

class Data(torch.utils.data.Dataset):
    def __init__(self, ds, idx, train=True):
        self.fr = np.load(os.path.join(ds, "frames.npy"), mmap_mode="r"); self.ref = np.load(os.path.join(ds, "refs.npy"), mmap_mode="r")
        self.bc = np.load(os.path.join(ds, "basec.npy")); self.tc = np.load(os.path.join(ds, "tgtc.npy")); self.idx = idx; self.train = train
    def __len__(self): return len(self.idx) * 80 if self.train else len(self.idx) * 8
    def __getitem__(self, i):
        if self.train: n = self.idx[random.randrange(len(self.idx))]; t = random.randrange(81)
        else: n = self.idx[i // 8]; t = (i % 8) * 10 + 5
        photo = self.ref[n].astype(np.float32) / 255
        # target = the real photo + what the teacher changed since its own first frame: keeps the move, drops the teacher's
        # re-draw of the whole picture (measured: |photo - f0| 10 levels vs |f0 - f40| 8 levels on 61 clips)
        if DIFF_TARGET: tgt = np.clip(photo + (self.fr[n, t].astype(np.float32) - self.fr[n, 0].astype(np.float32)) / 255, 0, 1)
        else: tgt = self.fr[n, t].astype(np.float32) / 255
        pb = self.bc[n].copy(); pt = self.tc[n, t].copy()
        if self.train:
            # the landmark wobble and framing of a phone: one random similarity for everything
            ang = math.radians(random.uniform(-8, 8)); sc = random.uniform(0.9, 1.1); tx_, ty_ = random.uniform(-8, 8), random.uniform(-8, 8)
            M = cv2.getRotationMatrix2D((S / 2, S / 2), math.degrees(ang), sc); M[:, 2] += (tx_, ty_)
            if random.random() < 0.5: M = np.array([[-1, 0, S - 1], [0, 1, 0]], np.float64) @ np.vstack([M, [0, 0, 1]])
            w = lambda im: cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            photo, tgt = w(photo), w(tgt)
            pb = pb @ M[:, :2].T + M[:, 2]; pt = pt @ M[:, :2].T + M[:, 2]
            # the lens takes its points from Snap's tracker, the data from Sapiens: the same offset on base and target points
            # (the move unchanged), so the network follows the motion, not the exact place of each dot
            off = np.random.normal(0, 3.0, pb.shape) + np.random.normal(0, 1.5, (1, 2))
            pb = pb + off; pt = pt + off
            # small extra jitter of the target points only on half the samples (tracking noise)
            if random.random() < 0.5: pt = pt + np.random.normal(0, 0.6, pt.shape)
            # phone camera crops are softer than FFHQ: the same resolution loss on photo and target, a little noise on the photo
            if random.random() < 0.5:
                k = random.uniform(0.4, 0.85); sm = (max(32, int(S * k)), max(32, int(S * k)))
                photo = cv2.resize(cv2.resize(photo, sm, interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
                tgt = cv2.resize(cv2.resize(tgt, sm, interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_LINEAR)
            if random.random() < 0.5: photo = np.clip(photo + np.random.normal(0, random.uniform(0, 0.012), photo.shape).astype(np.float32), 0, 1)
            # colour: the same for photo and target
            g = random.uniform(0.75, 1.25); b = random.uniform(-0.08, 0.08); cs = np.array([random.uniform(0.9, 1.1) for _ in range(3)], np.float32)
            photo = np.clip((photo * cs) * g + b, 0, 1); tgt = np.clip((tgt * cs) * g + b, 0, 1)
        # face region weight: hull of the points, grown
        mask = np.zeros((S, S), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.concatenate([pb, pt]).astype(np.int32)), 1)
        mask = cv2.dilate(mask, np.ones((15, 15), np.uint8)).astype(np.float32)
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float()
        return T(photo), T(render_dots(pb)), T(render_dots(pt)), T(tgt), torch.from_numpy(mask)[None]

def main():
    ds, run = sys.argv[1], sys.argv[2]; steps = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 12000
    cpu = "--cpu" in sys.argv
    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        torch.distributed.init_process_group("nccl"); rank = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(rank); world = torch.distributed.get_world_size()
    else: rank, world = 0, 1
    dev = torch.device("cpu") if cpu else (torch.device("cuda", rank) if torch.cuda.is_available() else torch.device("mps"))
    os.makedirs(run, exist_ok=True)
    meta = json.load(open(os.path.join(ds, "meta.json")))
    faces = sorted(set(m["face"] for m in meta)); val_faces = set(faces[-max(1, len(faces) // 10):])
    tr = [i for i, m in enumerate(meta) if m["face"] not in val_faces]; va = [i for i, m in enumerate(meta) if m["face"] in val_faces]
    if not tr: tr = va
    if rank == 0: print(f"clips {len(meta)}, train {len(tr)}, val {len(va)} (faces {sorted(val_faces)})", flush=True)
    net = (FlowStudent() if FLOW else FaceStudent()).to(dev)
    if os.environ.get("FG_INIT"):
        net.load_state_dict(torch.load(os.environ["FG_INIT"], map_location="cpu"))
        if rank == 0: print("init from", os.environ["FG_INIT"], "dark only", DARK_ONLY, "fold", FOLD_W, flush=True)
    if ddp: net = nn.parallel.DistributedDataParallel(net, device_ids=[rank])
    try:
        import lpips; lp = lpips.LPIPS(net="vgg").to(dev).eval()
        for p in lp.parameters(): p.requires_grad = False
    except Exception as e:
        lp = None; print("no lpips:", e)
    bs = 4 if cpu else (24 if dev.type == "cuda" else 8)
    dl = torch.utils.data.DataLoader(Data(ds, tr), batch_size=bs, num_workers=0 if cpu else (10 if dev.type == "cuda" else 4), drop_last=True, persistent_workers=not cpu)
    opt = torch.optim.AdamW(net.parameters(), lr=float(os.environ.get("FG_LR", "3e-4")), weight_decay=1e-4)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    step, t0 = 0, time.time()
    it = iter(dl)
    while step < steps:
        try: photo, db, dt, tgt, m = next(it)
        except StopIteration: it = iter(dl); photo, db, dt, tgt, m = next(it)
        photo, db, dt, tgt, m = [x.to(dev, non_blocking=True) for x in (photo, db, dt, tgt, m)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            if FLOW:
                out, flow, res = net(photo, db, dt, return_parts=True)
                # the colour correction should stay small (moves come from the flow) and the flow smooth
                reg = 0.3 * res.abs().mean() + 0.002 * ((flow[:, :, 1:] - flow[:, :, :-1]).abs().mean() + (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean())
                if FOLD_W > 0: reg = reg + FOLD_W * fold_loss(flow, m)
                if MS:
                    g = base_grid(photo.shape[0], photo.device) + flow.permute(0, 2, 3, 1) * (2.0 / (S - 1))
                    rr = res.clamp(max=0) if DARK_ONLY else res
                    for k in MS:
                        ws = F.grid_sample(box_blur(photo, k), g, mode="bilinear", padding_mode="zeros" if photo.device.type == "mps" else "border", align_corners=True)
                        reg = reg + MS_W * ((1 + m) * ((ws + box_blur(rr, k)) - box_blur(tgt, k)).abs()).mean()
            else:
                out = net(photo, db, dt); reg = torch.zeros((), device=dev)
            w = 1 + m
            l1 = (w * (out - tgt).abs()).mean() + reg
            lpl = lp(out * 2 - 1, tgt * 2 - 1).mean() if lp is not None else torch.zeros((), device=dev)
            loss = l1 + 1.0 * lpl
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step += 1
        if rank == 0 and (step % 100 == 0 or step == 1):
            print(f"step {step} loss {loss.item():.4f} l1 {l1.item():.4f} lpips {lpl.item():.4f} {(time.time() - t0) / step:.3f} s/step", flush=True)
        if rank == 0 and (step % 2000 == 0 or step == steps):
            core = net.module if ddp else net
            torch.save(core.state_dict(), os.path.join(run, "student.pt"))
            evaluate(core, ds, va, run, step, dev, lp)
    if rank == 0: export(net.module if ddp else net, run)
    if ddp: torch.distributed.destroy_process_group()

@torch.no_grad()
def evaluate(net, ds, va, run, step, dev, lp):
    net.eval(); d = Data(ds, va, train=False); rows = []; l1s = []; lps = []
    for i in range(0, min(len(d), 64)):
        photo, db, dt, tgt, m = [x[None].to(dev) for x in d[i]]
        out = net(photo, db, dt); l1s.append((out - tgt).abs().mean().item())
        if lp is not None: lps.append(lp(out * 2 - 1, tgt * 2 - 1).mean().item())
        if i % 8 in (1, 4) and len(rows) < 12:
            row = torch.cat([photo, dt, out, tgt, (out - tgt).abs() * 4], 3)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            rows.append((row * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(run, f"val_{step:06d}.jpg"), np.concatenate(rows, 0)[:, :, ::-1])
    print(f"VAL step {step}: l1 {np.mean(l1s):.4f} lpips {np.mean(lps) if lps else -1:.4f} (photo | target dots | student | teacher | error x4)", flush=True)
    net.train()

class SnapWrap(nn.Module):
    """SnapML version: texture inputs arrive as 0..255 (folded into the first conv), output 0..255, no Clip op (the texture
    write clamps). Layers: Conv, BatchNorm, ReLU, ConvTranspose, Concat, Add, Tanh, Mul only (all on Snap's list)."""
    def __init__(self, net):
        super().__init__()
        import copy
        self.n = copy.deepcopy(net).float().cpu().eval()
        with torch.no_grad(): self.n.e1[0].weight.mul_(1.0 / 255.0)
        self.k = nn.Conv2d(3, 3, 1, bias=False)
        with torch.no_grad(): self.k.weight.copy_(torch.eye(3).view(3, 3, 1, 1) * 255.0)
    def forward(self, photo, dots_b, dots_t):
        n = self.n
        x = torch.cat([photo, dots_b, dots_t], 1)
        a = n.e1(x); b = n.e2(a); c = n.e3(b); d = n.e4(c); e = n.mid(n.e5(d))
        y = n.u1(n.u2(n.u3(n.u4(e, d), c), b), a)
        return photo + self.k(torch.tanh(n.head(y)))

class SnapFlowWrap(nn.Module):
    """SnapML version of FlowStudent: inputs 0..255; outputs two 0..255 textures:
    flow = (128 + 4 * fx, 128 + 4 * fy, 128) crop px, res = 128 + 255 * r. The lens warps the camera with them."""
    def __init__(self, net):
        super().__init__()
        import copy
        self.n = copy.deepcopy(net).float().cpu().eval()
        with torch.no_grad(): self.n.e1[0].weight.mul_(1.0 / 255.0)
        self.kf = nn.Conv2d(2, 3, 1, bias=True); self.kr = nn.Conv2d(3, 3, 1, bias=True)
        # two head convs instead of one 5-channel conv + Slice (Slice is not on the iPhone NPU list)
        h = self.n.head; c = h.in_channels
        self.hf = nn.Conv2d(c, 2, 3, 1, 1); self.hr = nn.Conv2d(c, 3, 3, 1, 1)
        with torch.no_grad():
            self.hf.weight.copy_(h.weight[:2]); self.hf.bias.copy_(h.bias[:2]); self.hr.weight.copy_(h.weight[2:]); self.hr.bias.copy_(h.bias[2:])
        with torch.no_grad():
            self.kf.weight.zero_(); self.kf.weight[0, 0] = 4.0 * FLOW_PX; self.kf.weight[1, 1] = 4.0 * FLOW_PX; self.kf.bias.fill_(128.0)
            self.kr.weight.copy_(torch.eye(3).view(3, 3, 1, 1) * 127.5); self.kr.bias.fill_(128.0)
    def forward(self, photo, dots_b, dots_t):
        n = self.n
        x = torch.cat([photo, dots_b, dots_t], 1)
        a = n.e1(x); b = n.e2(a); c = n.e3(b); d = n.e4(c); e = n.mid(n.e5(d))
        y = n.u1(n.u2(n.u3(n.u4(e, d), c), b), a)
        return self.kf(torch.tanh(self.hf(y))), self.kr(torch.tanh(self.hr(y)))

def export(net, run):
    p = os.path.join(run, "face_student.onnx"); z = torch.zeros(1, 3, S, S)
    if FLOW:
        w = SnapFlowWrap(net).eval()
        torch.onnx.export(w, (z, z, z), p, input_names=["photo", "dots_base", "dots_target"], output_names=["flow", "res"], opset_version=11, do_constant_folding=True)
        x = torch.rand(1, 3, S, S); db = torch.rand(1, 3, S, S); dt = torch.rand(1, 3, S, S)
        with torch.no_grad():
            fl, rs = net.float().cpu().eval().heads(x, db, dt); ef, er = w(x * 255, db * 255, dt * 255)
        print("EXPORTED", p, round(os.path.getsize(p) / 1e6, 1), "MB, flow max diff px", float((ef[:, :2] - (128 + 4 * fl)).abs().max() / 4), "res max diff", float((er - (128 + 255 * rs)).abs().max() / 255), flush=True)
        return
    w = SnapWrap(net).eval()
    torch.onnx.export(w, (z, z, z), p, input_names=["photo", "dots_base", "dots_target"], output_names=["face"], opset_version=11, do_constant_folding=True)
    x = torch.rand(1, 3, S, S); db = torch.rand(1, 3, S, S); dt = torch.rand(1, 3, S, S)
    with torch.no_grad():
        ref = net.float().cpu().eval()(x, db, dt) * 255; got = w(x * 255, db * 255, dt * 255).clamp(0, 255)
    print("EXPORTED", p, round(os.path.getsize(p) / 1e6, 1), "MB, max diff vs training graph", float((ref - got).abs().max()), flush=True)

if __name__ == "__main__":
    main()
