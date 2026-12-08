#!/bin/bash
# three ComfyUI servers (one per GPU) + three data jobs (one shard each)
MOVES="eyebrow_wave_wink:1.0,strong_wink:1.0,mouth_wave:1.5,crossed_eyes_goofy:1.0"
WF=/root/ComfyUI/custom_nodes/ComfyUI-SYSTMS-Pose/examples/workflows/04_wan22_fun_vace_face_pose.json
for g in 0 1 2; do
  port=$((8188 + g))
  (cd /root/ComfyUI && CUDA_VISIBLE_DEVICES=$g setsid nohup python3 main.py --listen 127.0.0.1 --port $port --output-directory /root/cout$g > /root/comfy$g.log 2>&1 < /dev/null &)
done
for g in 0 1 2; do for i in $(seq 1 60); do curl -s 127.0.0.1:$((8188 + g))/system_stats >/dev/null && break; sleep 3; done; done
for g in 0 1 2; do
  (cd /root && COMFY_URL=http://127.0.0.1:$((8188 + g)) setsid nohup python3 run_data.py $WF /root/data /root/faces.txt $g 3 $MOVES > /root/job$g.log 2>&1 < /dev/null &)
done
echo launched
