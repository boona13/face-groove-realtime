#!/bin/bash
# Face Groove data pod: everything from pod_setup.sh + the keypoint saver + an FFHQ 1024 shard
set -x
bash /root/setup.sh
mkdir -p /root/ComfyUI/custom_nodes/fg_savepose && cp /root/fg_savepose.py /root/ComfyUI/custom_nodes/fg_savepose/__init__.py
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - <<PY
from huggingface_hub import list_repo_files, hf_hub_download
fs = [f for f in list_repo_files("gaunernst/ffhq-1024-wds", repo_type="dataset") if f.endswith(".tar")]
print("shards", len(fs), fs[:3])
p = hf_hub_download("gaunernst/ffhq-1024-wds", fs[0], repo_type="dataset", local_dir="/root/ffhq")
print("got", p)
PY
mkdir -p /root/ffhq/x && tar -xf /root/ffhq/*.tar -C /root/ffhq/x 2>/dev/null || tar -xf $(ls /root/ffhq/**/*.tar | head -1) -C /root/ffhq/x
ls /root/ffhq/x | head; ls /root/ffhq/x | wc -l
echo DATA_SETUP_DONE
