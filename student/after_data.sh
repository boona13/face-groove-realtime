#!/bin/bash
# runs on the data pod: waits for the three teacher shards, then dataset -> motion library -> 3-GPU training -> gate video
set -x
while [ "$(grep -l SHARD_DONE /root/job0.log /root/job1.log /root/job2.log 2>/dev/null | wc -l)" -lt 3 ]; do sleep 60; done
pkill -f "main.py --listen" ; sleep 10
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
pip install -q lpips opencv-python-headless
cd /root/student
python3 build_dataset.py /root/data /root/ComfyUI/input /root/ds || exit 1
python3 make_motion_lib.py /root/ds /root/run_MotionLib.ts
STEPS=${STEPS:-20000}
torchrun --nproc_per_node 3 train_student.py /root/ds /root/run $STEPS > /root/train.log 2>&1
python3 eval_video.py /root/ds /root/run/student.pt /root/run/gate.mp4 3 >> /root/train.log 2>&1
echo ALL_FINISHED > /root/finished.flag
