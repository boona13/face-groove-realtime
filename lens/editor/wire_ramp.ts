// Step 2 of 3: the brow-ramp material (FGRamp) and a fresh FGPaste material (its shader gained t3; a new graph-shader
// texture never reaches a material made before), wired into the "Face Student" script. args: {set: {...}}
const model = pluginSystem.findInterface(Editor.Model.IModel) as any; const am = model.project.assetManager; const scene = model.project.scene;
const a: any = args || {};
const A = (n: string, t?: string) => am.assets.find((x: any) => x.name === n && (!t || x.getTypeName() === t)) as any;
const shader = (n: string) => { const sh = am.assets.find((x: any) => x.name === n && x.getTypeName() !== 'Material'); if (!sh) throw new Error('no shader ' + n); return sh; };
const made: string[] = [];
const old = A('FGPaste', 'Material'); if (old) am.remove(old.fileMeta.sourcePath);
let m = am.createNativeAsset('Material', 'FGPaste', new Editor.Path('Materials')) as any; m.addPass(shader('FGPaste')); made.push('FGPaste');
if (!A('FGRamp', 'Material')) { m = am.createNativeAsset('Material', 'FGRamp', new Editor.Path('Materials')) as any; m.addPass(shader('FGRamp')); made.push('FGRamp'); }
const fo = (scene.rootSceneObjects as any[]).find((s: any) => s.name === 'Face Student');
let sc: any = null; for (const c of fo.components) if (c.getTypeName() === 'ScriptComponent') sc = c;
sc.pasteMat = A('FGPaste', 'Material'); sc.rampMat = A('FGRamp', 'Material');
if (a.set) for (const k in a.set) sc[k] = a.set[k];
model.project.save();
return { made, paste: !!sc.pasteMat, ramp: !!sc.rampMat, resMode: sc.resMode, resDarkOnly: sc.resDarkOnly, browRamp: sc.browRamp, rampMargin: sc.rampMargin };
