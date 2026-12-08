"""Candidate phone 'student' for distilling the SYSTMS-Pose + Wan 2.2 VACE teacher.
Input: aligned 256x256 face crop (RGB 0..1) + condition channels (move code / target landmark map) -> re-rendered face
(RGB) + blend mask. Plain conv / ReLU / ConvTranspose / concat / sigmoid only (SnapML-safe ops).
python3 -I ML/student.py  -> ML/student_{S,M,L}.onnx with random weights (speed test) + FLOP counts"""
import torch, torch.nn as nn, os
OUT = os.path.dirname(os.path.abspath(__file__))

def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
class DW(nn.Module):                      # depthwise-separable residual block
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
class Student(nn.Module):
    def __init__(self, w, cond=0, nres=4):
        super().__init__()
        c1, c2, c3, c4, c5 = w
        self.e1 = cbr(3 + cond, c1)            # 256
        self.e2 = cbr(c1, c2, 2)               # 128
        self.e3 = cbr(c2, c3, 2)               # 64
        self.e4 = cbr(c3, c4, 2)               # 32
        self.e5 = cbr(c4, c5, 2)               # 16
        self.mid = nn.Sequential(*[DW(c5) for _ in range(nres)])
        self.u4 = Up(c5, c4, c4); self.u3 = Up(c4, c3, c3); self.u2 = Up(c3, c2, c2); self.u1 = Up(c2, c1, c1)
        self.head = nn.Conv2d(c1, 4, 3, 1, 1)
    def forward(self, x):
        a = self.e1(x); b = self.e2(a); c = self.e3(b); d = self.e4(c); e = self.mid(self.e5(d))
        y = self.u1(self.u2(self.u3(self.u4(e, d), c), b), a)
        return torch.sigmoid(self.head(y))     # rgb + mask

def flops(m, shape):
    tot = [0]
    def hook(mod, i, o):
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
            k = mod.kernel_size[0] * mod.kernel_size[1] * (mod.in_channels // mod.groups)
            tot[0] += 2 * k * o.numel() if isinstance(mod, nn.Conv2d) else 2 * k * mod.out_channels * i[0].numel() // mod.in_channels * 0 + 2 * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1] * i[0].shape[2] * i[0].shape[3] * mod.out_channels
    hs = [x.register_forward_hook(hook) for x in m.modules()]
    with torch.no_grad(): m(torch.zeros(shape))
    for h in hs: h.remove()
    return tot[0]

SIZES = {"S": (16, 32, 64, 96, 128), "M": (24, 48, 96, 160, 224), "L": (32, 64, 128, 224, 320)}
for name, w in SIZES.items():
    m = Student(w).eval()
    n = sum(p.numel() for p in m.parameters())
    f = flops(m, (1, 3, 256, 256))
    p = os.path.join(OUT, f"student_{name}.onnx")
    torch.onnx.export(m, torch.rand(1, 3, 256, 256), p, input_names=["face"], output_names=["out"], opset_version=11, do_constant_folding=True)
    print(f"{name}: {n/1e6:.2f} M params, {f/1e9:.2f} GFLOPs @256, onnx {os.path.getsize(p)/1e6:.1f} MB (fp32; ~{n*2/1e6:.1f} MB fp16)")
