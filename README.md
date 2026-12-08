# Face Groove: real-time AI face performance in Snapchat AR

![Face Groove running live in Lens Studio: brow wave + wink, strong wink, goofy face](media/demo.gif)

Your own face does music-timed expressions (brow wave + wink, strong wink, open mouth, goofy face) live on the phone camera,
inside a Snapchat Lens.

**Try it on Snapchat: [Face Groove](https://www.snapchat.com/unlock/?type=SNAPCODE&uuid=0b1509d1e35f41f4b9c9de864affafa2&metadata=01)**

Inspired by [@thesystms](https://x.com/thesystms/status/2129994680498790745) and their
[ComfyUI-SYSTMS-Pose](https://github.com/systms-ai/ComfyUI-SYSTMS-Pose) pipeline. Their version renders offline with a
video diffusion model. This repo is how I got the same effect to run in real time, in AR, in a Lens.

## Why it can't run as-is on a phone

The original pipeline: face landmarks (Sapiens2 1B) -> choreography template (Face Motion FX) -> pose-dot video ->
**Wan 2.2 Fun VACE A14B** (two 14B networks + a 5.7B text encoder) re-renders every frame.

- One 5 s clip (81 frames) takes about 78 s on an L40S, even with the 4-step LightX2V LoRA.
- Even quantized to 4 bits, Wan is around 7 GB per network. A Snapchat Lens gets 8 MB in total, and an ML model 10 MB.

## The approach: their pipeline teaches a tiny phone model

```mermaid
flowchart LR
  subgraph Offline["Offline (rented GPUs)"]
    F[150 face photos] --> T["SYSTMS-Pose workflow 04<br/>Sapiens2 -> Face Motion FX -> Wan 2.2 VACE"]
    T --> C["600 clips<br/>+ per-frame keypoints"]
    C --> D[build_dataset.py]
    D --> S["train_student.py<br/>U-Net, 2.42M params"]
    D --> M["make_motion_lib.py<br/>median motion per move"]
    S --> O[face_student.onnx]
  end
  subgraph Live["Live in the Lens (every frame)"]
    CAM[Camera] --> TR[Snap face tracking]
    TR --> P["54 points in the<br/>teacher's layout"]
    M -.-> P2[target points for the move]
    P --> DOTS[dot pictures: now + target]
    P2 --> DOTS
    CAM --> CROP[aligned 256x256 face crop]
    DOTS --> NET[student model, SnapML]
    CROP --> NET
    O -.-> NET
    NET --> FLOW[motion field + shading]
    FLOW --> PASTE[warp the full-res camera]
    PASTE --> OUT[screen]
  end
```

1. **Teacher.** Their workflow 04, unchanged, rendered 150 faces x 4 moves = 600 clips of 81 frames at 120 BPM, saving the
   pose keypoints of every frame. About 4 hours on 3 rented RTX 6000 Ada GPUs.
2. **Student.** A small U-Net (2.42M parameters, 9.7 MB fp32 ONNX, 4.7 MB once Lens Studio packs it) learns the teacher's
   result from three inputs: the aligned face crop, a dot picture of where the face is now, and a dot picture of where the
   move wants it. 20k steps on 3 GPUs took 57 minutes.
3. **It predicts motion, not pixels.** The student outputs a motion field (where every pixel should come from) plus a small
   shading correction. The lens pulls each pixel from the full-resolution camera along that field. The skin stays sharp,
   the person stays themselves, and nothing flickers the way frame-by-frame generated video does.
4. **Train on the move, not the re-draw.** Wan re-draws the whole picture slightly differently on every frame. The training
   target is `photo + (teacher frame - teacher frame 0)`, so the student learns the move and ignores the re-draw noise.
5. **Snap's tracker replaces Sapiens.** Snap's face landmarks are mapped onto the 54 points the teacher used
   (`lens/scripts/CalOffset.ts`). Each move is the median motion of that expression over all 600 teacher clips
   (`lens/scripts/MotionLib.ts`), on a 120 BPM clock.

## What broke in real time, and the fixes

- **Double eyebrows.** When a brow goes up, a backward warp leaves the lower part of the old brow behind. The model had
  learned to paint over it with its shading output, but that shading also drew dark lines on the lids. Fix: an extra
  64x64 pass (`FGRamp`) that keeps moving the skin under a raised brow, fading to zero just above the eyelid, and the
  shading turned down above the eyes only.
- **White halos on raised brows.** The teacher paints highlights there and the student copied them. The lens keeps only
  the darkening part of the shading correction.
- **Mouth move.** The student opens a mouth only in the shape it saw in the goofy move, so the mouth move uses that shape
  with a small lip wave. It can't invent teeth: when you pick the mouth move, Snapchat's own "Smile" hint shows, and your
  real teeth come through.
- **UI that isn't recorded.** The expression buttons are drawn by an Overlay Camera into the scene's Overlay Target, so they
  show on the phone but not in the Snap you post.

## Repo layout

| Path | What it is |
|---|---|
| `teacher/` | Pod setup (ComfyUI + SYSTMS-Pose + Sapiens2 + Wan 2.2 VACE fp8), face picking, the data runner (one ComfyUI per GPU), a keypoint-saver node |
| `student/` | Dataset builder, student architecture and trainer (L1 + LPIPS, ONNX export), motion library, held-out evals |
| `lens/scripts/` | Lens Studio TypeScript: `FaceStudent.ts` (tracking -> dots -> SnapML -> paste), `Picker.ts`, `Sounds.ts`, `CalOffset.ts`, `MotionLib.ts` |
| `lens/shaders/` | The four render passes as `.graphShader` (crop, dots, paste, brow ramp) and the Python generator that writes them |
| `lens/editor/` | Lens Studio editor scripts that create the materials and wire the scene |
| `media/` | The demo video |

## Reproduce it

**1. Teacher data (a GPU pod with CUDA and room for the Wan weights).**

```bash
bash teacher/pod_setup.sh          # ComfyUI, SYSTMS-Pose, Sapiens2, Wan 2.2 Fun VACE fp8 + LightX2V
bash teacher/pod_data_setup.sh     # keypoint saver node + one FFHQ 1024 shard
python3 teacher/pick_faces.py 150  # faces into ComfyUI/input + faces.txt
bash teacher/launch_data.sh        # 3 ComfyUI servers, 4 moves per face, clips + keypoints into /root/data
```

`run_teacher.py` renders single test clips from workflow 04
(`ComfyUI-SYSTMS-Pose/examples/workflows/04_wan22_fun_vace_face_pose.json`) so you can check the teacher first.

**2. Student.** Copy `student/` to the pod as `/root/student`, then `bash student/after_data.sh`: it waits for the data,
builds the dataset, writes `MotionLib.ts`, trains on 3 GPUs (`torchrun --nproc_per_node 3`) and renders a held-out gate
video. You get `student.pt` and `face_student.onnx` (inputs `photo`, `dots_base`, `dots_target`, each 1x3x256x256).

**3. Lens (Lens Studio 5.x).**

1. New project; add a Face binding object named `Face`. The default `Camera Object` and `Device Camera Texture` stay.
2. Copy `lens/scripts/*.ts` and `lens/shaders/*.graphShader` into `Assets/`, and import your `face_student.onnx` as an ML
   asset named `face_student`. Use your own `MotionLib.ts` from step 2 if you trained different moves.
3. Run `lens/editor/wire_student.ts`, then `wire_ramp.ts`, through Lens Studio's editor scripting (for example the MCP
   `ExecuteEditorCode` tool). For the buttons, add the Overlay Camera preset as described in `wire_picker.ts` and run it.

Debug views live on the `Face Student` inputs: `debugMove` holds one move, `debugDots` shows the rig dots, `debugView`
shows the crop or the dot pictures.

## Not included

The trained weights and the finished Lens Studio project. The lens is live on Snapchat: [Face Groove](https://www.snapchat.com/unlock/?type=SNAPCODE&uuid=0b1509d1e35f41f4b9c9de864affafa2&metadata=01).

## Credits

- [SYSTMS](https://x.com/thesystms): the idea, the choreography and the ComfyUI pipeline used as the teacher.
- Wan 2.2 (Alibaba), Sapiens2 (Meta) and the ComfyUI-Sapiens2 nodes (kijai), LightX2V, ComfyUI, FFHQ (NVIDIA), Snap Lens Studio.

This repo's code is MIT licensed. Third-party models and datasets keep their own licences.
