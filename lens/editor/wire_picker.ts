// Step 3 of 3: the expression picker. Add Lens Studio's "Overlay Camera" preset, rename it "Picker Camera" and give it a
// child Screen Image named "Picker Template" (the preset draws into the scene's Overlay Target: the buttons show on the
// phone but are not recorded). Needs a "Sounds" object with Sounds.ts, four button textures pick_0..pick_3, a ring texture
// pick_ring and an optional tap sound named "tap". args: {}
const model = pluginSystem.findInterface(Editor.Model.IModel) as any; const am = model.project.assetManager; const scene = model.project.scene;
const A = (n: string, t?: string) => am.assets.find((x: any) => x.name === n && (!t || x.getTypeName() === t)) as any;
const root = (n: string) => (scene.rootSceneObjects as any[]).find((s: any) => s.name === n);
const scriptOn = (o: any) => { for (const c of o.components) if (c.getTypeName() === 'ScriptComponent') return c; return null; };
const pc = root('Picker Camera'); if (!pc) throw new Error('no Picker Camera');
const tmpl = pc.children.find((c: any) => c.name === 'Picker Template');
let img: any = null; for (const c of tmpl.components) if (c.getTypeName() === 'Image') img = c;
let ps = scriptOn(pc); if (!ps) { ps = pc.addComponent('ScriptComponent'); ps.scriptAsset = A('Picker', 'TypeScriptAsset'); }
ps.faceStudent = scriptOn(root('Face Student'));
ps.sounds = scriptOn(root('Sounds'));
ps.template = img;
ps.icons = [A('pick_0', 'FileTexture'), A('pick_1', 'FileTexture'), A('pick_2', 'FileTexture'), A('pick_3', 'FileTexture')];
ps.ringTex = A('pick_ring', 'FileTexture');
const ss = ps.sounds; const tap = A('tap', 'FileAudioTrack'); if (ss && tap) ss.tap = tap;
model.project.save();
return { picker: !!ps.scriptAsset, icons: ps.icons.length, ring: !!ps.ringTex, tap: !!(ss && ss.tap), roots: (scene.rootSceneObjects as any[]).map((r: any) => r.name) };
