/**
 * Face Groove v3: the phone "student" distilled from SYSTMS-Pose + Wan 2.2 VACE (the original post's own pipeline).
 * Per frame: Snap's landmarks -> the 54 shared points (C layout, ML/student/build_dataset.py) -> an aligned 256 x 256 face
 * crop (eyes + mouth at fixed places) -> two dot pictures (where the face is, where the move wants it; the move = the
 * teacher's average motion for that move, MotionLib.ts) -> SnapML student -> pasted back on the camera picture.
 */
import { MOVE_NAMES, MOVE_FRAMES, MOVE_LIB } from "./MotionLib";
import { CAL_OFFSET } from "./CalOffset";

const BPM = 120;
const S = 256;
const CANON = [[87, 108], [169, 108], [128, 194]];      // eye centres + mouth centre in the crop (same as training)
// Snap's 93 landmarks -> the 54 shared points
const SNAP_IDX = [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 66, 67, 75, 84, 8];

function clamp(x: number, a: number, b: number) { return Math.max(a, Math.min(b, x)); }
function sst(a: number, b: number, x: number) { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }

@component
export class FaceStudent extends BaseScriptComponent {
    @input camera: Camera;
    @input camTex: Texture;
    @input head: Head;
    @input model: MLAsset;
    @input cropMat: Material;
    @input dotMat: Material;
    @input pasteMat: Material;
    @input @allowUndefined @hint("FGRamp: extra motion under a raised brow (no second brow)") rampMat: Material;
    @ui.separator
    @input @hint("how far the moves go (1 = the teacher's)") strength: number = 1.0;
    @input @hint("landmark smoothing time (s)") smooth: number = 0.03;
    @input @hint("mouth move: how far the mouth opens (1 = the goofy move's open mouth; style 0: lower lip 12 crop px down)") mouthOpenAmount: number = 1.3;
    @input @hint("mouth move: size of the lip wave on top of the open mouth (1 = the teacher's)") mouthWave: number = 0.3;
    @input @hint("mouth move: 0 = plain open mouth, 1 = the goofy move's open mouth (the shape the model knows), 2 = with its eyes") mouthStyle: number = 1;
    @input @hint("how much of the model's colour correction to add (0 = only the motion field)") resGain: number = 1.0;
    @input @hint("add only the darkening part of the colour correction (no light halos); off = resMode decides") resDarkOnly: boolean = false;
    @input @hint("colour correction: 0 = all, 1 = darkening only, 2 = darkening + brightening up to the nearby skin in the strip a moving brow leaves (test)") resMode: number = 1;
    @input @hint("brow ramp: under a raised brow the skin moves up too, fading to zero just above the eyelid (no second brow)") browRamp: boolean = true;
    @input @hint("brow ramp: stop this many crop px above the eyelid points (keeps the lashes in place)") rampMargin: number = 8;
    @input @hint("colour correction above the eyelids (brow zone), times resGain: its lid shading can draw a second brow") browResGain: number = 0.1;
    @input @hint("how far up / down the face (crop px) mode 2 looks for the skin level") resReach: number = 12;
    @input @hint("mode 2: brighten only where the face this many crop px above / below moves more than this pixel") resGateGap: number = 10;
    @input @hint("no copied bands: window in crop px (0 = off); a pixel never takes its colour from higher up than the one above it") foldFix: number = 0;
    @ui.separator
    @input @hint("editor only: hold this move (-1 = routine)") debugMove: number = -1;
    @input @hint("editor only: timed picks for the preview video, 'seconds:move,...' from the routine start, e.g. 0:0,3:2,6:1,8:3") debugSequence: string = "";
    @input @hint("editor only: the 4 s rig-dot intro (coloured points on the face) before the moves; never on a phone") debugDots: boolean = false;
    @input @hint("editor only: 1 = show crop border, 2 = show the crop, 3 = show base dots, 4 = target dots") debugView: number = 0;
    @input @hint("flip the model output vertically (set by the first Preview check)") flipOut: boolean = false;

    private aspect = 0.5625; private W = 562.5; private H = 1000;
    private pts: vec2[] = null; private ptsAt = -9;
    private C: number[][] = [];             // smoothed screen px
    private M = [1, 0, 0, 0, 1, 0];         // screen px -> crop px
    private ml: MLComponent; private outTex: Texture = null; private resTex: Texture = null; private flowMode = false; private mlReady = false;
    private dataTex: Texture; private dataPx = new Uint8Array(64 * 2 * 4);
    private dotMatB: Material; private dotMatT: Material;
    private rtCrop: Texture; private rtB: Texture; private rtT: Texture; private overlayMat: Material; private rtRamp: Texture = null;
    private calLogged = false; private calT0 = 0;
    private vis = 0; private t0 = -1; private started = false; private frames = 0; private fpsT = 0;

    onAwake() {
        this.head.onLandmarksUpdate.add((p: vec2[]) => { this.pts = p; this.ptsAt = getTime(); });
        this.createEvent("OnStartEvent").bind(() => { this.calT0 = getTime(); this.setup(); });
        this.createEvent("UpdateEvent").bind(() => this.update());
        this.createEvent("SnapRecordStartEvent").bind(() => this.restart());
    }
    private log(s: string) { print("[FS] " + s); }
    private editor() { return global.deviceInfoSystem.isEditor(); }
    /** the rig-dot intro runs only in the editor with debugDots on; on phones the chosen move starts straight away */
    private seq: number[][] = null; private seqSrc = "";
    /** editor only: picks at set times (the preview video shows every expression in one continuous take) */
    private runSequence() {
        if (!this.editor() || !this.debugSequence) return;
        if (this.seqSrc !== this.debugSequence) {
            this.seqSrc = this.debugSequence;
            this.seq = this.debugSequence.split(",").map((x) => x.split(":").map(Number)).filter((v) => v.length === 2 && !isNaN(v[0]) && !isNaN(v[1]));
        }
        const t = getTime() - this.t0; let pick = -1;
        for (const [at, mv] of this.seq) if (t >= at) pick = mv;
        if (pick >= 0 && pick !== this.sel) this.select(pick);
    }
    private introBeats() { return this.editor() && this.debugDots ? 8 : 0; }

    // ------------------------------------------------------------------ passes
    private target(): Texture {
        const t = global.scene.createRenderTargetTexture();
        const c = t.control as RenderTargetProvider;
        c.useScreenResolution = false; c.resolution = new vec2(S, S);
        c.clearColorOption = ClearColorOption.CustomColor; c.clearColor = new vec4(0, 0, 0, 1);
        return t;
    }
    private pass(name: string, tex: Texture, order: number, mat: Material) {
        const o = global.scene.createSceneObject(name);
        const cam = o.createComponent("Component.Camera") as Camera;
        cam.type = Camera.Type.Orthographic; cam.size = 100; cam.near = 1; cam.far = 100; cam.aspect = 1;
        cam.devicePropertyUsage = Camera.DeviceProperty.None;
        cam.renderLayer = LayerSet.makeUnique(); cam.renderTarget = tex; cam.renderOrder = order;
        const q = global.scene.createSceneObject(name + " quad"); q.setParent(o); q.layer = cam.renderLayer;
        const v = q.createComponent("Component.PostEffectVisual") as PostEffectVisual;
        v.mainMaterial = mat;
        const p = mat.mainPass; p.blendMode = BlendMode.Disabled; p.depthTest = false; p.depthWrite = false;
        return cam;
    }
    private setup() {
        this.aspect = this.camera.aspect > 0.2 ? this.camera.aspect : 0.5625;
        this.H = 1000; this.W = 1000 * this.aspect;
        const rtCrop = this.target(), rtB = this.target(), rtT = this.target();
        this.rtCrop = rtCrop; this.rtB = rtB; this.rtT = rtT;
        (this.cropMat.mainPass as any).t0 = this.camTex;
        this.pass("Student crop", rtCrop, -60, this.cropMat);
        this.dataTex = ProceduralTextureProvider.createWithFormat(64, 2, TextureFormat.RGBA8Unorm);
        this.dotMatB = this.dotMat.clone(); this.dotMatT = this.dotMat.clone();
        for (const [m, row] of [[this.dotMatB, 0], [this.dotMatT, 1]] as [Material, number][]) {
            const p = m.mainPass as any; p.t1 = this.dataTex; p.t0 = this.camTex; p.p3 = new vec4(row, 0, 0, 0);
            try { p.samplers.t1.filtering = FilteringMode.Nearest; } catch (e) { /* */ }
        }
        this.pass("Student dots base", rtB, -59, this.dotMatB);
        this.pass("Student dots target", rtT, -58, this.dotMatT);
        // the network
        const o = global.scene.createSceneObject("Student ML");
        const ml = o.createComponent("Component.MLComponent") as MLComponent;
        this.ml = ml;
        ml.model = this.model;
        ml.inferenceMode = MachineLearning.InferenceMode.Accelerator;
        ml.renderOrder = -50;
        const ph: BasePlaceholder[] = [];
        const tex: { [k: string]: Texture } = { photo: rtCrop, dots_base: rtB, dots_target: rtT };
        for (const d of ml.getInputs()) ph.push(MachineLearning.createInputBuilder().setName(d.name).setShape(d.shape).setInputTexture(tex[d.name]).build());
        for (const d of ml.getOutputs()) ph.push(MachineLearning.createOutputBuilder().setName(d.name).setShape(d.shape).setOutputMode(MachineLearning.OutputMode.Texture).build());
        ml.onLoadingFinished = () => {
            const names = ml.getOutputs().map(o => o.name);
            this.flowMode = names.indexOf("flow") >= 0;
            if (this.flowMode) { this.outTex = ml.getOutput("flow").texture; this.resTex = ml.getOutput("res").texture; }
            else this.outTex = ml.getOutput("face").texture;
            this.mlReady = true;
            const pm = this.pasteMat.mainPass as any;
            pm.t1 = this.outTex; if (this.resTex) pm.t2 = this.resTex;
            if (this.rampMat && this.flowMode) {
                // brow ramp: 64 x 64 crop-space pass after the network, read by the paste with bilinear filtering
                this.rtRamp = global.scene.createRenderTargetTexture();
                const rc = this.rtRamp.control as RenderTargetProvider;
                rc.useScreenResolution = false; rc.resolution = new vec2(64, 64);
                rc.clearColorOption = ClearColorOption.CustomColor; rc.clearColor = new vec4(0, 0, 0, 1);
                (this.rampMat.mainPass as any).t1 = this.outTex;
                this.pass("Student brow ramp", this.rtRamp, -40, this.rampMat);
                pm.t3 = this.rtRamp;
                try { pm.samplers.t3.filtering = FilteringMode.Bilinear; } catch (e) { /* */ }
            }
            this.log("outputs " + names.join(", ") + (this.flowMode ? " (motion field)" : " (face)"));
            ml.runScheduled(true, MachineLearning.FrameTiming.Update, MachineLearning.FrameTiming.OnRender);
            this.log("model loaded: inputs " + ml.getInputs().map(i => i.name + i.shape.toString()).join(", "));
        };
        ml.onLoadingFailed = (e: string) => this.log("model failed to load: " + e);
        ml.onRunningFailed = (e: string) => this.log("model failed to run: " + e);
        ml.build(ph);
        // paste-back on the main camera
        const pq = global.scene.createSceneObject("Student paste"); pq.setParent(this.camera.getSceneObject()); pq.layer = this.camera.renderLayer;
        const pv = pq.createComponent("Component.PostEffectVisual") as PostEffectVisual;
        pv.mainMaterial = this.pasteMat; pv.setRenderOrder(0);
        const pp = this.pasteMat.mainPass as any;
        pp.blendMode = BlendMode.Disabled; pp.depthTest = false; pp.depthWrite = false;
        pp.t0 = this.camTex; pp.t1 = this.camTex; pp.t2 = this.camTex; pp.p3 = new vec4(0, 12, 0, 0); pp.p4 = new vec4(0, 0, 0, 0);
        // the rig intro: the target dot picture added over the face (the original post's colour-dot look)
        this.overlayMat = this.pasteMat.clone();
        const oq = global.scene.createSceneObject("Student rig dots"); oq.setParent(this.camera.getSceneObject()); oq.layer = this.camera.renderLayer;
        const ov = oq.createComponent("Component.PostEffectVisual") as PostEffectVisual;
        ov.mainMaterial = this.overlayMat; ov.setRenderOrder(1);
        const op = this.overlayMat.mainPass as any;
        op.blendMode = BlendMode.Add; op.depthTest = false; op.depthWrite = false;
        op.t0 = this.camTex; op.t1 = rtT; op.t2 = this.camTex; op.p3 = new vec4(1, 12, 0, 0); op.p4 = new vec4(1, 0, 0, 0);
        oq.enabled = this.introBeats() > 0;    // the rig dots are a debug view only
        global.touchSystem.touchBlocking = true;
        this.log("ready, moves " + MOVE_NAMES.join(", ") + (this.editor() ? ", editor" : ", phone"));
    }

    // ------------------------------------------------------------------ geometry
    /** least-squares similarity taking src points to dst points: [a, -b, tx, b, a, ty] */
    private similarity(src: number[][], dst: number[][]): number[] {
        const n = src.length; let sx = 0, sy = 0, dx = 0, dy = 0;
        for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
        sx /= n; sy /= n; dx /= n; dy /= n;
        let num1 = 0, num2 = 0, den = 0;
        for (let i = 0; i < n; i++) {
            const ax = src[i][0] - sx, ay = src[i][1] - sy, bx = dst[i][0] - dx, by = dst[i][1] - dy;
            num1 += ax * bx + ay * by; num2 += ax * by - ay * bx; den += ax * ax + ay * ay;
        }
        const a = num1 / Math.max(den, 1e-6), b = num2 / Math.max(den, 1e-6);
        return [a, -b, dx - (a * sx - b * sy), b, a, dy - (b * sx + a * sy)];
    }
    private invert(M: number[]): number[] {
        const [a, b, c, d, e, f] = M; const det = a * e - b * d;
        const ia = e / det, ib = -b / det, id = -d / det, ie = a / det;
        return [ia, ib, -(ia * c + ib * f), id, ie, -(id * c + ie * f)];
    }
    private apply(M: number[], p: number[]): number[] { return [M[0] * p[0] + M[1] * p[1] + M[2], M[3] * p[0] + M[4] * p[1] + M[5]]; }

    private writePoints(base: number[][], tgt: number[][]) {
        const px = this.dataPx;
        const enc = (v: number) => { const q = Math.round(clamp((v + 128) / 512, 0, 1) * 65535); return [q >> 8, q & 255]; };
        for (let row = 0; row < 2; row++) {
            const P = row === 0 ? base : tgt;
            for (let i = 0; i < 64; i++) {
                const j = (row * 64 + i) * 4;
                if (i < 54) { const x = enc(P[i][0]), y = enc(P[i][1]); px[j] = x[0]; px[j + 1] = x[1]; px[j + 2] = y[0]; px[j + 3] = y[1]; }
                else { px[j] = 0; px[j + 1] = 0; px[j + 2] = 0; px[j + 3] = 0; }
            }
        }
        (this.dataTex.control as ProceduralTextureProvider).setPixels(0, 0, 64, 2, px);
    }

    // ------------------------------------------------------------------ routine
    // no music; the beat is a plain 120 BPM clock. The rig intro plays when the face is first found and when a
    // recording starts, then the chosen expression loops (Picker.ts buttons call select()).
    private restart() {
        this.started = true; this.t0 = getTime(); this.moveStart = this.introBeats(); this.lastPhase = ""; this.blendFrom = null;
        this.log("routine start");
    }
    private beatNow(): number { return (getTime() - this.t0) * BPM / 60; }
    /** the expression the routine plays after the intro (0 brow wave, 1 strong wink, 2 mouth, 3 goofy) */
    select(i: number) {
        i = Math.floor(clamp(i, 0, MOVE_NAMES.length - 1));
        if (i === this.sel) return;
        this.blendFrom = this.lastOff ? this.lastOff.slice() : null;
        this.sel = i;
        this.moveStart = this.started ? Math.max(this.introBeats(), this.beatNow()) : this.introBeats();
        this.log("picked " + MOVE_NAMES[i]);
    }
    current(): number { return this.sel; }
    private sel = 0; private moveStart = 8; private lastPhase = ""; private blendFrom: number[] = null; private lastOff: number[] = null;
    private openOff: number[] = null;
    /** a plain open mouth (crop px at amount 1): lower lip + chin down 12, upper lip up 4, corners fixed, most in the middle.
     *  C layout: outer lips 31..42 (31 left corner, 34 top middle, 37 right corner, 40 bottom middle), inner 43..50
     *  (43 / 47 corners, 45 top middle, 49 bottom middle), chin 53 */
    private mouthOpen(): number[] {
        if (!this.openOff && this.mouthStyle >= 1) {
            // the open mouth exactly as the teacher drew it in the goofy move (frame 8, mouth and chin points): the shape the
            // student knows; style 2 also keeps the goofy eyes
            const g = MOVE_LIB[MOVE_NAMES.indexOf("crossed_eyes_goofy")];
            this.openOff = [];
            for (let i = 0; i < 54; i++) {
                const m = this.mouthStyle >= 2 || (i >= 31 && i <= 50) || i === 53;
                this.openOff.push(m ? g[(8 * 54 + i) * 2] : 0, m ? g[(8 * 54 + i) * 2 + 1] : 0);
            }
        }
        if (!this.openOff) {
            const o = new Array(108).fill(0);
            const set = (i: number, dy: number) => { o[i * 2 + 1] = dy; };
            const w5 = [0.5, 0.85, 1, 0.85, 0.5], w3 = [0.8, 1, 0.8];
            for (let k = 0; k < 5; k++) { set(32 + k, -4 * w5[k]); set(38 + k, 12 * w5[k]); }
            for (let k = 0; k < 3; k++) { set(44 + k, -4 * w3[k]); set(48 + k, 12 * w3[k]); }
            set(53, 10);
            this.openOff = o;
        }
        return this.openOff;
    }

    private update() {
        if (!this.ml) return;
        const dt = Math.min(0.1, getDeltaTime());
        this.frames++; this.fpsT += getDeltaTime();
        if (this.fpsT >= 2) { this.log("fps " + (this.frames / this.fpsT).toFixed(1)); this.frames = 0; this.fpsT = 0; }
        const tracked = this.pts !== null && this.pts.length >= 93 && getTime() - this.ptsAt < 0.3;
        this.vis = clamp(this.vis + (tracked ? 1 : -1) * dt * 4, 0, 1);
        if (tracked && !this.started) this.restart();
        if (!this.pts || this.pts.length < 93) { (this.pasteMat.mainPass as any).p3 = new vec4(0, 12, 0, 0); return; }
        // landmarks -> 54 points (screen px), lightly smoothed
        const k = 1 - Math.exp(-dt / Math.max(0.001, this.smooth));
        for (let i = 0; i < 54; i++) {
            const s = this.pts[SNAP_IDX[i]]; const p = [s.x * this.W, s.y * this.H];
            if (!this.C[i]) this.C[i] = p; else { this.C[i][0] += (p[0] - this.C[i][0]) * k; this.C[i][1] += (p[1] - this.C[i][1]) * k; }
        }
        const mean = (a: number, b: number) => { let x = 0, y = 0; for (let i = a; i < b; i++) { x += this.C[i][0]; y += this.C[i][1]; } return [x / (b - a), y / (b - a)]; };
        const src = [mean(19, 25), mean(25, 31), [(this.C[31][0] + this.C[37][0]) / 2, (this.C[31][1] + this.C[37][1]) / 2]];
        this.M = this.similarity(src, CANON);
        const Mi = this.invert(this.M);
        const cp = this.cropMat.mainPass as any;
        cp.p0 = new vec4(Mi[0], Mi[1], Mi[2], 0); cp.p1 = new vec4(Mi[3], Mi[4], Mi[5], 0); cp.p2 = new vec4(this.W, this.H, 0, 0);
        // the move: the teacher's average motion (crop px) for this move at this beat
        // Snap's points shifted into the teacher's (Sapiens) convention: the dots the student was trained on
        const base = this.C.map((p, i) => { const q = this.apply(this.M, p); return [q[0] + CAL_OFFSET[i * 2], q[1] + CAL_OFFSET[i * 2 + 1]]; });
        // routine: the rig intro (8 beats), then the chosen expression loops. The teacher ran at 16 fps, 8 frames per beat;
        // frames 0..15 bring the face in from rest, after that every move repeats every 16 frames (2 beats)
        let dots = 0;
        const off: number[] = new Array(108).fill(0);
        if (this.started) {
            this.runSequence();
            const beat = this.beatNow();
            const dbg = this.editor() && this.debugMove >= 0;
            if (dbg) this.sel = Math.floor(this.debugMove) % MOVE_NAMES.length;
            const intro = beat < this.introBeats() && !dbg;
            const mv = intro ? 0 : this.sel;
            const lb = intro ? beat : beat - (dbg ? 0 : this.moveStart);
            const fr = lb < 2 ? clamp(Math.floor(lb * 8), 0, 15) : 16 + (Math.floor((lb - 2) * 8) % 16);
            let env = intro ? 0.25 * sst(4, 5, lb) * (1 - sst(7, 8, lb)) : 1;
            env *= this.strength * this.vis;
            dots = intro ? sst(0, 0.5, lb) * (1 - sst(6, 8, lb)) * this.vis : 0;
            const lib = MOVE_LIB[mv];
            const isMouth = !intro && MOVE_NAMES[mv] === "mouth_wave" && this.mouthOpenAmount > 0;
            const waveK = isMouth ? this.mouthWave : 1;
            for (let i = 0; i < 108; i++) off[i] = lib[fr * 108 + i] * env * waveK;
            if (isMouth) {
                // the mouth move opens the mouth (the user's own teeth show if they smile); the lip wave rides on it
                const o = this.mouthOpen(), a = this.mouthOpenAmount * sst(0, 1, lb) * this.strength * this.vis;
                for (let i = 0; i < 108; i++) off[i] += o[i] * a;
            }
            // a new pick blends from the old pose over half a beat
            if (!intro && this.blendFrom) {
                const a = sst(0, 0.5, lb);
                for (let i = 0; i < 108; i++) off[i] = this.blendFrom[i] * (1 - a) + off[i] * a;
                if (a >= 1) this.blendFrom = null;
            }
            this.lastOff = off;
            const phase = intro ? "intro" : MOVE_NAMES[mv];
            if (phase !== this.lastPhase) {
                this.lastPhase = phase;
                this.log(phase + " at beat " + beat.toFixed(2));
            }
        }
        (this.overlayMat.mainPass as any).p4 = new vec4(1, dots, 0, 0);
        const om = this.overlayMat.mainPass as any;
        om.p0 = new vec4(this.M[0], this.M[1], this.M[2], 0); om.p1 = new vec4(this.M[3], this.M[4], this.M[5], 0); om.p2 = new vec4(this.W, this.H, 0, 0);
        const tgt = base.map((p, i) => [p[0] + off[i * 2], p[1] + off[i * 2 + 1]]);
        this.writePoints(base, tgt);
        if (this.rtRamp) {
            // target upper-lid points (Snap 36..39 and 42..45 order: C 19..22, 25..28), left to right
            const rm = this.rampMat.mainPass as any; const q = (i: number) => tgt[i];
            rm.p0 = new vec4(q(19)[0], q(19)[1], q(20)[0], q(20)[1]); rm.p1 = new vec4(q(21)[0], q(21)[1], q(22)[0], q(22)[1]);
            rm.p2 = new vec4(q(25)[0], q(25)[1], q(26)[0], q(26)[1]); rm.p3 = new vec4(q(27)[0], q(27)[1], q(28)[0], q(28)[1]);
            // stop margin per eye: 0.3 x the brow-to-eyelid distance, between 5 and rampMargin crop px (close, thick brows
            // need the room; long lashes need the margin)
            const gap = (lid: number, brow: number) => { let l = 0, bb = 0; for (let i = 0; i < 4; i++) l += base[lid + i][1]; for (let i = 0; i < 5; i++) bb += base[brow + i][1]; return l / 4 - bb / 5; };
            const mg = (g: number) => Math.max(Math.min(5, this.rampMargin), Math.min(this.rampMargin, 0.3 * g));
            rm.p4 = new vec4(mg(gap(19, 0)), 2, 2, mg(gap(25, 5)));
            const b = (i: number) => base[i];
            rm.p5 = new vec4(b(19)[0], b(19)[1], b(20)[0], b(20)[1]); rm.p6 = new vec4(b(21)[0], b(21)[1], b(22)[0], b(22)[1]);
            rm.p7 = new vec4(b(25)[0], b(25)[1], b(26)[0], b(26)[1]); rm.p8 = new vec4(b(27)[0], b(27)[1], b(28)[0], b(28)[1]);
        }
        if (this.editor() && this.debugView === 5 && !this.calLogged && getTime() - this.calT0 > 1.5) {
            this.calLogged = true;
            this.log("CAL " + base.map(p => p[0].toFixed(2) + "," + p[1].toFixed(2)).join(";"));
        }
        const pp = this.pasteMat.mainPass as any;
        pp.p0 = new vec4(this.M[0], this.M[1], this.M[2], 0); pp.p1 = new vec4(this.M[3], this.M[4], this.M[5], 0); pp.p2 = new vec4(this.W, this.H, 0, 0);
        const dv = this.editor() ? this.debugView : 0;
        pp.p3 = new vec4(this.mlReady ? this.vis : 0, 12, dv === 1 ? 1 : 0, this.flipOut ? 1 : 0);
        const showRT = dv >= 2 && dv <= 4;
        pp.p4 = new vec4(0, 0, this.flowMode && !showRT ? 1 : 0, this.resGain);
        pp.p5 = new vec4(Mi[0], Mi[1], Mi[2], 0); pp.p6 = new vec4(Mi[3], Mi[4], Mi[5], 0);
        pp.p7 = new vec4(this.foldFix, this.resDarkOnly ? 1 : this.resMode, this.resReach, this.resGateGap);
        pp.p8 = new vec4(this.rtRamp && this.browRamp && !showRT ? 1 : 0, 3, this.rtRamp ? 1 : 0, this.browResGain);
        if (this.mlReady) pp.t1 = dv === 2 ? this.rtCrop : (dv === 3 ? this.rtB : (dv === 4 ? this.rtT : this.outTex));
    }
}
