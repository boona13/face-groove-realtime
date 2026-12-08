// Step 1 of 3 (run with Lens Studio's ExecuteEditorCode / an editor plugin): materials for the student passes, the
// "Face Student" object with FaceStudent.ts and all its inputs. Needs: a Face binding object named "Face" (Head),
// "Camera Object", "Device Camera Texture", your trained model imported as "face_student". args: {set: {...}, remake: [material names], sounds: bool}
const model = pluginSystem.findInterface(Editor.Model.IModel) as any; const am = model.project.assetManager; const scene = model.project.scene;
const a: any = args || {};
const A = (n: string, t?: string) => am.assets.find((x: any) => x.name === n && (!t || x.getTypeName() === t)) as any;
for (const n of a.remake || []) { const m = A(n, 'Material'); if (m) am.remove(m.fileMeta.sourcePath); }
const made: string[] = [];
for (const n of ['FGCrop', 'FGDotPic', 'FGPaste']) {
  if (A(n, 'Material')) continue;
  const sh = am.assets.find((x: any) => x.name === n && x.getTypeName() !== 'Material');
  if (!sh) throw new Error('no shader ' + n);
  const m = am.createNativeAsset('Material', n, new Editor.Path('Materials')) as any; m.addPass(sh); made.push(n);
}
const roots = () => (scene.rootSceneObjects as any[]).filter((s: any) => !Editor.isNull(s));
const find = (n: string) => roots().find((s: any) => s.name === n) || null;
const deep = (n: string) => { let r: any = null; const walk = (o: any) => { if (!r && o.name === n) r = o; for (const c of o.children) walk(c); }; for (const o of roots()) walk(o); return r; };
const snd = find('Sounds'); if (snd && a.sounds !== undefined) snd.enabled = !!a.sounds;
let fo = find('Face Student'); if (!fo) fo = scene.createSceneObject('Face Student');
let sc: any = null; for (const c of fo.components) if (c.getTypeName() === 'ScriptComponent') sc = c;
if (!sc) { sc = fo.addComponent('ScriptComponent'); sc.scriptAsset = A('FaceStudent', 'TypeScriptAsset'); }
const face = deep('Face'); let head: any = null; for (const c of face.components) if (c.getTypeName() === 'Head') head = c;
let ss: any = null; if (snd) for (const c of snd.components) if (c.getTypeName() === 'ScriptComponent') ss = c;
sc.camera = find('Camera Object').getComponent('Camera'); sc.camTex = A('Device Camera Texture'); sc.head = head;
sc.model = A('face_student'); sc.cropMat = A('FGCrop', 'Material'); sc.dotMat = A('FGDotPic', 'Material'); sc.pasteMat = A('FGPaste', 'Material');
if (ss) sc.sounds = ss;
if (a.set) for (const k in a.set) sc[k] = a.set[k];
model.project.save();
return { made, model: sc.model ? sc.model.getTypeName() : null, head: !!head, sounds: !!ss, soundsOn: snd ? snd.enabled : null,
  debug: { move: sc.debugMove, view: sc.debugView, flip: sc.flipOut }, roots: roots().map((r: any) => r.name + (r.enabled ? '' : ' (off)')) };
