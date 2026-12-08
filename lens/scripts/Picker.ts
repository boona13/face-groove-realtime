/**
 * Face Groove v3.3 expression picker: four round buttons (brow wave + wink, strong wink, open mouth, crossed eyes), no text.
 * Tap one: the face switches to that expression (FaceStudent.select), a water-drop tap plays, a ring marks it. Picking the mouth
 * shows Snapchat's own "Smile" hint (Snap translates it for every phone) so the person's real teeth show in the open mouth.
 * The buttons are drawn by the Picker Camera into the scene's Overlay Target: the phone shows them, a recorded Snap does not.
 * Layout in screen fractions (x of width, y of height from the top): a row at 70 % height, above Snapchat's bottom controls.
 */
@component
export class Picker extends BaseScriptComponent {
    @input faceStudent: ScriptComponent;
    @input @allowUndefined sounds: ScriptComponent;
    @input template: Image;
    @input @hint("brow wave + wink, strong wink, open mouth, crossed eyes") icons: Texture[];
    @input ringTex: Texture;
    @input @hint("row height on the screen (0 top, 1 bottom)") rowY: number = 0.7;
    @input @hint("button width, fraction of the screen width") size: number = 0.15;

    private btns: { obj: SceneObject; img: Image; cx: number; scale: number }[] = [];
    private ring: { obj: SceneObject; img: Image; st: ScreenTransform } = null;
    private sel = 0; private aspect = 0.5625; private hints: HintsComponent = null; private ringPulse = 0;

    onAwake() {
        this.createEvent("OnStartEvent").bind(() => this.start());
        this.createEvent("UpdateEvent").bind(() => this.update());
        this.createEvent("TouchStartEvent").bind((e: TouchStartEvent) => this.touch(e.getTouchPosition()));
    }

    private start() {
        try { global.touchSystem.touchBlocking = true; } catch (e) { /* */ }
        const cam = this.template.getSceneObject().getParent().getComponent("Component.Camera") as Camera;
        if (cam && cam.aspect > 0.2) this.aspect = cam.aspect;
        const gap = 0.035, n = this.icons.length;
        for (let k = 0; k < n; k++) {
            const cx = 0.5 + (k - (n - 1) / 2) * (this.size + gap);
            const b = this.makeImage("Pick " + k, this.icons[k], cx, this.size, 10 + k);
            this.btns.push({ obj: b.obj, img: b.img, cx, scale: 1 });
        }
        this.ring = this.makeImage("Pick ring", this.ringTex, this.btns[0].cx, this.size * 1.16, 9);
        this.template.getSceneObject().enabled = false;
        try { this.sel = (this.faceStudent as any).current(); } catch (e) { this.sel = 0; }
        try { this.hints = this.getSceneObject().createComponent("Component.HintsComponent") as HintsComponent; } catch (e) { print("[PK] hints: " + e); }
        try {
            const ov = global.scene.liveOverlayTarget, cap = global.scene.captureTarget;
            const ok = ov && cam && cam.renderTarget && cam.renderTarget.isSame(ov) && !(cap && cap.isSame(ov));
            print("[PK] " + (ok ? "picker on the overlay target (not recorded)" : "WARNING: picker not on the overlay target, it will be recorded"));
        } catch (e) { print("[PK] overlay check: " + e); }
    }

    /** a square image centred at (cx, rowY), w = fraction of the screen width */
    private makeImage(name: string, tex: Texture, cx: number, w: number, order: number) {
        const o = global.scene.createSceneObject(name);
        o.setParent(this.template.getSceneObject().getParent());
        o.layer = this.template.getSceneObject().layer;
        const st = o.createComponent("Component.ScreenTransform") as ScreenTransform;
        this.place(st, cx, w);
        const img = o.createComponent("Component.Image") as Image;
        img.mainMaterial = this.template.mainMaterial.clone();
        img.mainPass.baseTex = tex;
        img.stretchMode = StretchMode.Fit;
        img.setRenderOrder(order);
        return { obj: o, img, st };
    }
    private place(st: ScreenTransform, cx: number, w: number) {
        const h = w * this.aspect;                         // square in pixels
        st.anchors.left = (cx - w / 2) * 2 - 1; st.anchors.right = (cx + w / 2) * 2 - 1;
        st.anchors.top = 1 - (this.rowY - h / 2) * 2; st.anchors.bottom = 1 - (this.rowY + h / 2) * 2;
        st.offsets.setCenter(new vec2(0, 0)); st.offsets.setSize(new vec2(0, 0));
    }

    private touch(p: vec2) {
        // distances in screen-height units (x scaled by the aspect), touch y from the top
        const r = this.size * this.aspect / 2;
        for (let k = 0; k < this.btns.length; k++) {
            const dx = (p.x - this.btns[k].cx) * this.aspect, dy = p.y - this.rowY;
            if (dx * dx + dy * dy <= (r * 1.2) * (r * 1.2)) { this.pick(k); return; }
        }
    }

    pick(k: number) {
        this.btns[k].scale = 0.78;
        this.ringPulse = 1;
        if (this.sounds) { try { (this.sounds as any).play("tap"); } catch (e) { /* */ } }
        if (k === this.sel) return;
        this.sel = k;
        try { (this.faceStudent as any).select(k); } catch (e) { print("[PK] " + e); }
        if (this.hints) {
            try {
                if (k === 2) this.hints.showHint("lens_hint_smile", 2.5);
                else this.hints.hideHint("lens_hint_smile");
            } catch (e) { print("[PK] hint: " + e); }
        }
    }

    private update() {
        if (!this.ring) return;
        const dt = Math.min(getDeltaTime(), 0.1);
        for (let k = 0; k < this.btns.length; k++) {
            const b = this.btns[k];
            const goal = k === this.sel ? 1.06 : 0.9;
            b.scale += (goal - b.scale) * Math.min(1, dt * 12);
            b.obj.getTransform().setLocalScale(new vec3(b.scale, b.scale, 1));
            const c = b.img.mainPass.baseColor; const a = k === this.sel ? 1 : 0.75;
            b.img.mainPass.baseColor = new vec4(c.x, c.y, c.z, c.w + (a - c.w) * Math.min(1, dt * 10));
        }
        this.ringPulse = Math.max(0, this.ringPulse - dt * 3);
        const b = this.btns[this.sel];
        this.place(this.ring.st, b.cx, this.size * 1.16);
        const s = b.scale * (1 + 0.08 * this.ringPulse);
        this.ring.obj.getTransform().setLocalScale(new vec3(s, s, 1));
    }
}
