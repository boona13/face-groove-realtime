"""Face Groove shaders.  python3 -I Tools/make_shaders.py "Lens Project/Assets/Shaders" [Name ...]
Framework copied from Ice Statue (Tools/shader_framework.py). Parameters: textures t0..t1, vec4 p0..p25.

FGWarp: the whole screen. Every output pixel works out where on the camera picture its colour comes from (an inverse
warp), so nothing can tear or leave a hole. No painted shading: only the person's own pixels move (v1's fold shading and
drawn lash line showed as black smudges). Each move is written directly as an inverse map whose slope stays below 1, so no
iteration is needed and nothing folds. The moves follow SYSTMS-Pose's engine_face_fx.py (same units: 1 = eye distance).
Face units: origin between the eyes, x towards the eye on screen right, y down towards the mouth.
  p0  aspect (w/h), time, radius of the area that can move (face units), debug view
  p1  face origin (screen q: x = (u - 0.5) * aspect, y = screen v, top = 0), x axis (unit, in q)
  p2  eye distance (q), head groove angle (rad), groove shift x, y (face units)
  p3  groove pivot y, face half width, face top y, chin y
  p4/p6  eye at -x / +x: centre x, y, half width, axis angle;  p5/p7: lid top height, bottom height (half widths),
         shut (+) / widen (-), skew
  p8  gaze shift of each eye (x, y in half widths), eye -x then eye +x
  p9/p10 brow at -x / +x: inner x, outer x, inner y, outer y;  p11: arch -x, arch +x, lid zone below, forehead above
  p12/p13 brow lift at inner, middle, outer (face units, up = +); p12.w wave amplitude, p13.w wave phase (one full
         wave across both brows, left to right on screen, as in the repo)
  p14 mouth centre x, y, half width, axis angle;  p15 upper lip top, lower lip bottom, nose base, chin (mouth units)
  p16 smile, pucker width scale (1 = none), shift, wave amplitude (mouth units, up = +)
  p17 lip height scale (1 = none), wave phase, orbit x, orbit y (down = +)
  p18 nose tip x, y, twitch x, y
  p19 swirl centre x, y, gaussian sigma, angle (rad);  p20 pinch centre x, y, radius, amount (+ in, - out)
  p21 ring centre x, y, ring radius, push;  p22 eye pop -x, eye pop +x, pop radius, ring width
  p23 brow hair thickness (face units), -, -, lid zone height (half widths);  p24 corner yank side (-1 / +1, 0 off), up, out, lateral wave
  p26/p27 pushes: centre x, y, offset x, y;  p28 push radii;  p25, p29 spare
"""
import os, sys, re
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
exec(open(os.path.join(HERE, "shader_framework.py")).read())
SHADERS.clear()
NT, NV = 4, 30   # t3 since v3.1 (FGPaste: brow ramp); shaders made before keep 3 (their materials were built with 3)
TEX = [(f"t{i}", "tex", None) for i in range(NT)]
VEC = [(f"p{i}", "vec4", (0.0, 0.0, 0.0, 0.0)) for i in range(NV)]
HEAD = "".join(f"input_texture_2d t{i};\n" for i in range(NT)) + "".join(f"input_vec4 p{i};\n" for i in range(NV))
# every parameter must be read or the compiler drops it and the material never shows it
KEEP = "\n    if (p29.w > 1.0e8) {\n        result += " + " + ".join(f"p{i}" for i in range(NV - 1)) + \
       "".join(f" + t{i}.sampleLod(vec2(0.5), 0.0)" for i in range(NT)) + ";\n    }\n"


def pixel(name, body, lib="", vertex=None, vfeeds=None):
    src = HEAD + "output_vec4 result;\n" + lib + "\nvoid main()\n{\n    result = vec4(0.0);\n" + body + KEEP + "}\n"
    code = [{"title": name, "stage": "pixel", "feeds": {"result": "FinalColor"}, "glsl": src}]
    if vertex:
        code.insert(0, {"title": name + " V", "stage": "vertex", "feeds": vfeeds or {"wpos": "WorldPosition"}, "glsl": vertex})
    SHADERS[name] = {"params": TEX + VEC, "code": code}


WARP = r"""
float sst(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
float bump2(float t) { float u = 1.0 - min(t * t, 1.0); return u * u; }
vec2 rot(vec2 v, float a) { float c = cos(a); float s = sin(a); return vec2(c * v.x - s * v.y, s * v.x + c * v.y); }
vec2 toQ(vec2 s) { return vec2((s.x - 0.5) * p0.x, s.y); }
vec2 fromQ(vec2 q) { return vec2(q.x / p0.x + 0.5, q.y); }
vec2 toF(vec2 q) { vec2 d = q - p1.xy; return vec2(dot(d, p1.zw), dot(d, vec2(-p1.w, p1.z))) / p2.x; }
vec2 fromF(vec2 f) { return p1.xy + (f.x * p1.zw + f.y * vec2(-p1.w, p1.z)) * p2.x; }
// how far inside the head outline a point is (0 centre, 1 outline)
float headR(vec2 f) { float cy = 0.5 * (p3.z + p3.w); float hy = 0.5 * (p3.w - p3.z); return length(vec2(f.x / p3.y, (f.y - cy) / hy)); }

// ---- head groove: the face area turns about the neck and shifts, fading out at the edge of the head
vec2 invGroove(vec2 f) {
    float w = 1.0 - sst(0.9, 1.45, headR(f));
    vec2 P = vec2(0.0, p3.x);
    return P + rot(f - P - p2.zw * w, -p2.y * w);
}
// ---- whole-face moves: vortex (repo: 32 deg, gaussian, outline locked), squash / bulge, eye pops, shock ring
vec2 invGlobal(vec2 f) {
    vec2 d = f - p19.xy;
    if (abs(p19.w) > 1.0e-4) {
        float th = p19.w * exp(-dot(d, d) / (2.0 * p19.z * p19.z)) * (1.0 - sst(0.62, 1.0, headR(f)));
        f = p19.xy + rot(d, -th);
    }
    d = f - p20.xy; float t = length(d) / max(p20.z, 1.0e-3);
    if (t < 1.0) f = p20.xy + d * (1.0 + p20.w * bump2(t));
    d = f - p4.xy; t = length(d) / max(p22.z, 1.0e-3);
    if (t < 1.0) f = p4.xy + d * (1.0 - p22.x * bump2(t));
    d = f - p6.xy; t = length(d) / max(p22.z, 1.0e-3);
    if (t < 1.0) f = p6.xy + d * (1.0 - p22.y * bump2(t));
    // shock ring (repo: gaussian pulse pushing every point outward), kept inside the head
    d = f - p21.xy; float r = length(d); float x = (r - p21.z) / max(p22.w, 1.0e-3);
    if (p21.w > 1.0e-5 && abs(x) < 3.5 && r > 1.0e-4) {
        float push = p21.w * exp(-0.5 * x * x) * (1.0 - sst(0.7, 1.05, headR(f))) * (r / (r + 0.12));
        f = p21.xy + d / r * (r - push);
    }
    return f;
}
// ---- brows, as a direct inverse: the brow line moves to yb - L; the lid below stretches / squeezes down to the eye top,
// the forehead above squeezes / stretches up to the forehead line. Nothing outside those two zones moves.
float browInv(vec2 f, vec4 g, float arch, vec4 dl) {
    // g: brow landmark line (its upper edge); the brow hair = a rigid band of thickness p23.x below it.
    // p11.z = landmark line to the top of the eye; p11.w = forehead zone above the line.
    float t = (f.x - g.x) / (g.y - g.x);
    float tc = clamp(t, 0.0, 1.0);
    float yb = mix(g.z, g.w, tc) + arch * 4.0 * tc * (1.0 - tc);
    float taper = sst(-0.5, 0.0, t) * (1.0 - sst(1.0, 1.55, t));
    float tq = clamp(t, -0.2, 1.2);
    float L = dl.x * (1.0 - tq) * (1.0 - 2.0 * tq) + dl.y * 4.0 * tq * (1.0 - tq) + dl.z * tq * (2.0 * tq - 1.0);
    float sp = clamp((f.x - p9.y) / (p10.y - p9.y), 0.0, 1.0);
    L += p12.w * sin(p13.w - 6.28318 * sp);
    float lid = max(p11.z - p23.x, 0.03);                       // skin between the brow hair and the eye
    L = clamp(L, -0.55 * lid, 1.0 * lid) * taper;
    float yB = yb - L;
    float gh;
    if (f.y > yB + p23.x) gh = 1.0 - sst(yB + p23.x, yb + p11.z, f.y);
    else if (f.y > yB - 0.02) gh = 1.0;
    else gh = sst(yb - p11.w, yB - 0.02, f.y);
    return L * gh;
}
vec2 invBrows(vec2 f) { return vec2(f.x, f.y + browInv(f, p9, p11.x, p12) + browInv(f, p10, p11.y, p13)); }
// ---- mouth, direct inverse in mouth units (u along the lips, v down): the lip block lifts by `lift` (repo mouth_wave:
// travelling sine, one wave across the lips, 0.45 at the corners), with smile, wink-side corner yank, orbit, pucker
vec2 invMouthL(vec2 m) {
    float uc = clamp(m.x, -1.0, 1.0);
    float xn = 0.5 * (uc + 1.0);
    float taper = 0.45 + 0.55 * sin(xn * 3.14159);
    float H = 1.0 - sst(1.05, 1.85, abs(m.x));
    float ph = p17.y - 6.28318 * xn;
    float tw = clamp((m.x * p24.x + 0.45) / 1.45, 0.0, 1.0);
    float wy = abs(p24.x) > 0.5 ? pow(tw, 1.45) : 0.0;
    float lift = (p16.w * sin(ph) * taper + p16.x * uc * uc + p24.y * wy - p17.w) * H;
    // the moved lip block must stay clear of the nose base and the chin, or the fall-off zones flip
    lift = clamp(lift, (p15.y - p15.w) * 0.6, (-p15.x - p15.z) * 0.6);
    float a0 = -p15.x - lift; float a1 = p15.y - lift;
    float G = m.y < a0 ? sst(p15.z, a0, m.y) : (m.y > a1 ? 1.0 - sst(a1, p15.w, m.y) : 1.0);
    float vs = m.y + lift * G;
    float dx = (p16.z + p17.z + p24.x * p24.z * wy + p24.w * cos(ph) * taper) * G * H;
    float us = m.x - dx;
    us += m.x * (1.0 / max(p16.y, 0.3) - 1.0) * (1.0 - sst(0.0, 1.75, abs(m.x))) * G;
    vs += (m.y + lift) * (1.0 / max(p17.x, 0.3) - 1.0) * G * H;
    return vec2(us, vs);
}
vec2 invMouth(vec2 f) {
    vec2 m = rot(f - p14.xy, -p14.w) / p14.z;
    return p14.xy + rot(invMouthL(m) * p14.z, p14.w);
}
vec2 invPush(vec2 f, vec4 P, float r) {
    if (dot(P.zw, P.zw) < 1.0e-8) return f;
    return f - P.zw * bump2(length(f - P.xy) / max(r, 1.0e-3));
}
// ---- eyes: shut = the upper lid slides down over the eye and its skin stretches from the crease (the real lashes ride
// on the lid edge); widen = the lid retracts into the crease and the upper half of the eye opens up
float lidProf(float u, float sk) { return sqrt(max(0.0, 1.0 - u * u)) * (1.0 + sk * u); }
vec2 invShut(vec2 f, vec4 A, vec4 B) {
    if (abs(B.z) < 0.002) return f;
    vec2 e = rot(f - A.xy, -A.w) / A.z;
    if (abs(e.x) > 1.6) return f;
    float pr = lidProf(e.x, B.w);
    float top = -B.x * pr; float bot = B.y * pr;
    float taper = 1.0 - sst(1.0, 1.5, abs(e.x));
    float U = top - p23.w * taper;
    if (B.z > 0.0) {
        float L = mix(top, bot, min(B.z, 1.0));
        if (e.y >= U && e.y < L) e.y = top + (e.y - L) * (U - top) / min(U - L, -1.0e-4);
    } else {
        float Lw = top - min(-B.z, 1.0) * 0.3 * pr;
        if (e.y >= U && e.y < Lw) e.y = U + (e.y - U) * (top - U) / max(Lw - U, 1.0e-4);
        else if (e.y >= Lw && e.y < 0.0) e.y = top + (e.y - Lw) * (0.0 - top) / max(0.0 - Lw, 1.0e-4);
    }
    return A.xy + rot(e * A.z, A.w);
}
// ---- gaze: what is inside the eye opening slides along it (the opening keeps its shape)
vec2 invGaze(vec2 f, vec4 A, vec4 B, vec2 g) {
    if (dot(g, g) < 1.0e-6) return f;
    vec2 e = rot(f - A.xy, -A.w) / A.z;
    if (abs(e.x) >= 1.0) return f;
    float pr = lidProf(e.x, B.w);
    float top = -B.x * pr; float bot = B.y * pr;
    if (e.y <= top || e.y >= bot) return f;
    float a = (e.y - top) / max(bot - top, 1.0e-4);
    float bu = 1.0 - e.x * e.x; bu *= bu;
    float us = e.x - g.x * bu;
    float pr2 = lidProf(us, B.w);
    float vs = mix(-B.x * pr2, B.y * pr2, clamp(a - g.y * bu * 0.35, 0.0, 1.0));
    e = vec2(us, vs);
    return A.xy + rot(e * A.z, A.w);
}
vec2 mapF(vec2 f) {
    f = invGroove(f);
    f = invGlobal(f);
    f = invBrows(f);
    f = invMouth(f);
    f = invPush(f, vec4(p18.xy, p18.zw), 0.34);
    f = invPush(f, p26, p28.x);
    f = invPush(f, p27, p28.y);
    f = invShut(f, p4, p5);
    f = invShut(f, p6, p7);
    f = invGaze(f, p4, p5, p8.xy);
    f = invGaze(f, p6, p7, p8.zw);
    return f;
}
vec2 mapS(vec2 s) { return fromQ(fromF(mapF(toF(toQ(s))))); }
"""

pixel("FGWarp", """
    vec2 uv = system.getScreenUVCoord();
    vec2 s = vec2(uv.x, 1.0 - uv.y);
    vec2 f = toF(toQ(s));
    vec3 cam = t0.sampleLod(uv, 0.0).rgb;
    if (p2.x < 1.0e-4 || length(f - vec2(0.0, 0.55)) > p0.z) {
        result = vec4(cam, 1.0);
    } else {
        vec2 src = clamp(mapS(s), vec2(0.0), vec2(1.0));
        vec3 col = t0.sampleLod(vec2(src.x, 1.0 - src.y), 0.0).rgb;
        if (p0.w > 0.5) {
            vec2 g = abs(fract(toF(toQ(src)) * 4.0 + 0.5) - 0.5);
            float line = 1.0 - sst(0.0, 0.06, min(g.x, g.y));
            col = mix(col, vec3(1.0, 0.9, 0.2), line * 0.6);
        }
        result = vec4(col, 1.0);
    }
""", lib=WARP)

# rig dots (the original's colour code): one quad per landmark, colour per vertex, soft round dot with a dark rim
pixel("FGDots", """
    vec2 c = system.getSurfaceUVCoord0() * 2.0 - 1.0;
    float r = length(c);
    vec4 col = system.getSurfaceColor();
    float core = 1.0 - sst(0.55, 0.75, r);
    float glow = (1.0 - sst(0.4, 1.0, r)) * 0.35;
    float a = max(core, glow) * col.a;
    result = vec4(col.rgb * (core + glow) * col.a, a);
    if (p25.z > 0.5) result = vec4(core, 0.0, 0.0, core);
""", lib="float sst(float a, float b, float x) { float t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }\n")


# ---------------------------------------------------------------- student pipeline (distilled SYSTMS-Pose + Wan 2.2 VACE)
# FGCrop: camera -> aligned 256 x 256 face crop. p0 = inverse similarity row 0 (a, b, c), p1 = row 1 (d, e, f): crop px ->
# screen px (y down); p2 = screen size in px (w, h).
pixel("FGCrop", """
    vec2 uv = system.getScreenUVCoord();
    vec2 c = vec2(uv.x, 1.0 - uv.y) * 256.0;
    vec2 sp = vec2(dot(p0.xy, c) + p0.z, dot(p1.xy, c) + p1.z);
    vec2 s = sp / p2.xy;
    result = vec4(t0.sampleLod(vec2(s.x, 1.0 - s.y), 0.0).rgb, 1.0);
""")
# FGDotPic: the 54 shared points as the student's dot picture (same colours / radius as training). t1 = 64 x 2 RGBA8 data
# texture: point i at texel (i, row), x = (r * 256 + g) / 65535 * 512 - 128, y the same from b, a. p3.x = row (0 base, 1 target).
pixel("FGDotPic", """
    vec2 uv = system.getScreenUVCoord();
    vec2 c = vec2(uv.x, 1.0 - uv.y) * 256.0;
    float row = p3.x;
    vec3 col = vec3(0.0);
    for (int i = 0; i < 54; i++) {
        vec4 d = t1.sampleLod(vec2((float(i) + 0.5) / 64.0, (row + 0.5) / 2.0), 0.0);
        vec2 q = vec2((d.r * 255.0 * 256.0 + d.g * 255.0) / 65535.0, (d.b * 255.0 * 256.0 + d.a * 255.0) / 65535.0) * 512.0 - 128.0;
        float a = clamp(2.7 - length(c - q), 0.0, 1.0);
        if (a > 0.0) {
            vec3 k = i < 10 ? vec3(1.0) : (i < 14 ? vec3(1.0, 1.0, 0.0) : (i < 19 ? vec3(0.0, 1.0, 0.0) : (i < 31 ? vec3(1.0, 0.0, 1.0) :
                     (i < 43 ? vec3(1.0, 0.3, 0.3) : (i < 51 ? vec3(0.3, 1.0, 1.0) : (i < 53 ? vec3(1.0, 0.6, 0.0) : vec3(0.5, 0.5, 1.0)))))));
            col = max(col, a * k);
        }
    }
    result = vec4(col, 1.0);
""")
# FGPaste: the student's face crop back onto the camera picture. p0/p1 = forward similarity rows (screen px -> crop px),
# p2 = screen size px, p3 = (strength 0..1, feather px, debug, -). t0 camera, t1 student output (crop layout, row 0 = top).
pixel("FGPaste", """
    vec2 uv = system.getScreenUVCoord();
    vec2 sp = vec2(uv.x, 1.0 - uv.y) * p2.xy;
    vec2 c = vec2(dot(p0.xy, sp) + p0.z, dot(p1.xy, sp) + p1.z);
    vec3 cam = t0.sampleLod(uv, 0.0).rgb;
    float f = max(p3.y, 1.0);
    float w = clamp(min(min(c.x, 256.0 - c.x), min(c.y, 256.0 - c.y)) / f, 0.0, 1.0) * p3.x;
    vec3 col = cam;
    if (w > 0.0) {
        vec3 st = t1.sampleLod(vec2(c.x / 256.0, p3.w > 0.5 ? c.y / 256.0 : 1.0 - c.y / 256.0), 0.0).rgb;
        col = mix(cam, st, w);
        if (p3.z > 0.5) col = mix(col, vec3(1.0, 0.2, 0.2), 0.25 * (1.0 - step(0.02, w)));
    }
    result = vec4(col, 1.0);
    // flow mode (p4.z = 1): t1 = motion field (128 + 4 px), t2 = colour correction (128 + 255 r, times p4.w): pull each pixel from the
    // full-resolution camera along the field, add the correction. p5/p6 = inverse similarity rows (crop px -> screen px).
    if (p4.z > 0.5 && w > 0.0) {
        vec2 tuv = vec2(c.x / 256.0, 1.0 - c.y / 256.0);
        vec2 fl = (t1.sampleLod(tuv, 0.0).rg * 255.0 - 128.0) / 4.0;
        vec3 rs = (t2.sampleLod(tuv, 0.0).rgb * 255.0 - 128.0) / 255.0;
        // p8.x > 0: add the brow ramp (t3 = FGRamp, extra motion up the face under a raised brow; no second brow); the model's
        // darkening there was made for the old motion, so it fades out over p8.y px of extra motion
        float rfade = 1.0;
        vec4 rmp = t3.sampleLod(tuv, 0.0);
        if (p8.x > 0.5) { float dl = rmp.r * 25.5; fl.y += dl; rfade = 1.0 - clamp(dl / max(p8.y, 0.1), 0.0, 1.0); }
        // p8.z > 0: in the brow zone (rmp.g, above the eyelids) the colour correction is scaled by p8.w (v3.2: its lid shading
        // drew dark strokes like a second brow); eyes and mouth keep the full correction (wink lash line, inside of the mouth)
        float zgain = p8.z > 0.5 ? mix(1.0, p8.w, rmp.g) : 1.0;
        vec2 cs = c + fl;
        // p7.x > 0: no copied bands (v3.1, double brows): a pixel never takes its colour from higher up the face than a pixel
        // above it (within p7.x crop px) already does; where the field folds back, the fold becomes a stretch
        if (p7.x > 0.5) {
            for (int k = 1; k <= 12; k++) {
                float yk = c.y - float(k) * p7.x / 12.0;
                vec2 fk = (t1.sampleLod(vec2(c.x / 256.0, 1.0 - yk / 256.0), 0.0).rg * 255.0 - 128.0) / 4.0;
                if (yk + fk.y > cs.y) cs = vec2(c.x + fk.x, yk + fk.y);
            }
        }
        vec2 sp2 = vec2(dot(p5.xy, cs) + p5.z, dot(p6.xy, cs) + p6.z) / p2.xy;
        vec3 warped = t0.sampleLod(vec2(sp2.x, 1.0 - sp2.y), 0.0).rgb;
        vec3 rg = rs * abs(p4.w) * zgain;
        // colour mode p7.y: 0 = all of the correction; 1 = only the darkening part (also when p4.w < 0, v3); 2 = darkening, plus
        // brightening only up to the brightest nearby picture (+-p7.z crop px up / down the face, same field) and only in the
        // strip a moving brow leaves behind: it paints over a left-behind brow (dark -> skin) but makes no light halos (v3.1)
        if (p4.w < 0.0 || p7.y > 0.5) {
            vec3 up = vec3(0.0);
            if (p7.y > 1.5) {
                vec3 ref = vec3(0.0);
                for (int k = -3; k <= 3; k++) {
                    if (k == 0) continue;
                    vec2 q = vec2(c.x, c.y + float(k) * p7.z / 3.0);
                    vec2 fq = (t1.sampleLod(vec2(q.x / 256.0, 1.0 - q.y / 256.0), 0.0).rg * 255.0 - 128.0) / 4.0;
                    vec2 cq = q + fq;
                    vec2 sq = vec2(dot(p5.xy, cq) + p5.z, dot(p6.xy, cq) + p6.z) / p2.xy;
                    ref = max(ref, t0.sampleLod(vec2(sq.x, 1.0 - sq.y), 0.0).rgb);
                }
                // only where this pixel moves much less than the face p7.w px above it (brow going up) or below it (going down):
                // the strip a moving brow leaves behind, never the moved brow itself (no bleached brows)
                float fu = (t1.sampleLod(vec2(c.x / 256.0, 1.0 - (c.y - p7.w) / 256.0), 0.0).g * 255.0 - 128.0) / 4.0;
                float fd = (t1.sampleLod(vec2(c.x / 256.0, 1.0 - (c.y + p7.w) / 256.0), 0.0).g * 255.0 - 128.0) / 4.0;
                float gu = fu > 3.0 ? clamp((0.5 - fl.y / fu) / 0.25, 0.0, 1.0) : 0.0;       // moves < half of what is above
                float gd = fd < -3.0 ? clamp((0.5 - fl.y / fd) / 0.25, 0.0, 1.0) : 0.0;      // or of what is below
                float gate = max(gu, gd);
                up = min(max(rg, vec3(0.0)), max(ref - warped, vec3(0.0))) * gate;
            }
            rg = min(rg, vec3(0.0)) + up;
        }
        rg = min(rg, vec3(0.0)) * rfade + max(rg, vec3(0.0));
        result = vec4(mix(cam, clamp(warped + rg, 0.0, 1.0), w), 1.0);
    }
    // overlay mode (additive blend on the material): only the dot picture, for the rig intro
    if (p4.x > 0.5) {
        vec3 d = vec3(0.0);
        if (c.x > 0.0 && c.y > 0.0 && c.x < 256.0 && c.y < 256.0) d = t1.sampleLod(vec2(c.x / 256.0, 1.0 - c.y / 256.0), 0.0).rgb;
        result = vec4(d * p4.y, 1.0);
    }
""")

# FGRamp (v3.1, double brows): a small crop-space pass (64 x 64) that adds motion under a raised brow. The model moves the
# brow but often leaves its lower part behind (a second brow). Rule: above the upper eyelid, a pixel moves at least as far up
# the face as the motion up to 24 px above it, faded linearly to zero p4.x px above the eyelid (target eye points), and never
# takes its colour from below that line (no lashes pulled up). Output R = extra motion / 25.5 crop px (always >= 0). Worked out
# on 2 x 2 points per texel; the paste samples it with bilinear filtering, so the extra motion is smooth (no blocks).
# t1 = model motion field (crop layout, row 0 = top); p0/p1 = upper-lid points of the screen-left eye (4, left to right),
# p2/p3 = screen-right eye; p4 = (margin above the lid of the screen-left eye, step px, brow-zone margin, margin right eye); p5..p8 = the same lid points of the
# base (real) face. G = brow zone (v3.2): 1 above the higher of the real and target eyelid lines (minus p4.z), fading over
# 3 px; the paste turns the model's colour correction down there (its lid shading drew a second brow on some faces).
RAMP_LIB = """
float fyAt(vec2 c) { return (t1.sampleLod(vec2(c.x / 256.0, 1.0 - c.y / 256.0), 0.0).g * 255.0 - 128.0) / 4.0; }
float lidOf(float x, vec4 a, vec4 b, vec4 c, vec4 d) {
    vec2 P0 = a.xy; vec2 P1 = a.zw; vec2 P2 = b.xy; vec2 P3 = b.zw;
    if (x >= 0.5 * (b.z + c.x)) { P0 = c.xy; P1 = c.zw; P2 = d.xy; P3 = d.zw; }
    float y = P3.y;
    if (x <= P0.x) y = P0.y;
    else if (x <= P1.x) y = mix(P0.y, P1.y, (x - P0.x) / max(P1.x - P0.x, 1.0e-3));
    else if (x <= P2.x) y = mix(P1.y, P2.y, (x - P1.x) / max(P2.x - P1.x, 1.0e-3));
    else if (x <= P3.x) y = mix(P2.y, P3.y, (x - P2.x) / max(P3.x - P2.x, 1.0e-3));
    return y;
}
float lidAt(float x) { return lidOf(x, p0, p1, p2, p3); }
float rampAt(vec2 c) {
    float fy = fyAt(c);
    float yl = lidAt(c.x) - (c.x < 0.5 * (p1.z + p2.x) ? p4.x : p4.w);   // per-eye margin
    if (c.y >= yl) return 0.0;
    float wv = clamp((fy + 3.0) / 2.0, 0.0, 1.0);     // not where the model already pulls skin down (a closing lid)
    float o = fy;
    for (int k = 1; k <= 12; k++) {
        float ya = c.y - float(k) * p4.y;
        float fa = fyAt(vec2(c.x, ya));
        float ext = fa * clamp((yl - c.y) / max(yl - ya, 1.0e-3), 0.0, 1.0);
        // a lookup whose own motion already fetches past the stop line is skipped (v3.2: clamping it made a band of one
        // repeated row, dark on thick low brows = a second brow); the rest can never fetch past the line
        if (ext > 0.0 && fa < yl - ya) o = max(o, ext * wv + fy * (1.0 - wv));
    }
    return o - fy;
}
"""
pixel("FGRamp", """
    vec2 uv = system.getScreenUVCoord();
    vec2 c = vec2(uv.x, 1.0 - uv.y) * 256.0;
    float d = 0.25 * (rampAt(c + vec2(-1.0, -1.0)) + rampAt(c + vec2(1.0, -1.0)) + rampAt(c + vec2(-1.0, 1.0)) + rampAt(c + vec2(1.0, 1.0)));
    float zl = min(lidAt(c.x), lidOf(c.x, p5, p6, p7, p8)) - p4.z;
    result = vec4(clamp(d / 25.5, 0.0, 1.0), clamp((zl - c.y) / 3.0, 0.0, 1.0), 0.0, 1.0);
""", lib=RAMP_LIB)

os.makedirs(OUT, exist_ok=True)
ONLY = sys.argv[2:]
for name, spec in SHADERS.items():
    if ONLY and name not in ONLY:
        continue
    with open(os.path.join(OUT, name + ".graphShader"), "w") as fh:
        fh.write(build(spec))
    print("wrote", name)
