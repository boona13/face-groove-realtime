#!/bin/bash
# Face Groove teacher pod: ComfyUI + SYSTMS-Pose + Sapiens2 + Wan 2.2 Fun VACE (fp8, 4-step LightX2V)
set -x
export HF_HUB_ENABLE_HF_TRANSFER=1 PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
cd /root
git clone -q https://github.com/comfyanonymous/ComfyUI
cd ComfyUI
pip install -q -r requirements.txt
cd custom_nodes
git clone -q https://github.com/systms-ai/ComfyUI-SYSTMS-Pose
git clone -q https://github.com/kijai/ComfyUI-Sapiens2
for d in ComfyUI-SYSTMS-Pose ComfyUI-Sapiens2; do [ -f $d/requirements.txt ] && pip install -q -r $d/requirements.txt; done
cd /root/ComfyUI/models
mkdir -p diffusion_models loras text_encoders vae sapiens2
R=Comfy-Org/Wan_2.2_ComfyUI_Repackaged
dl() { hf download "$1" "$2" --local-dir /root/hf >/dev/null && echo "got $2"; }
dl $R split_files/diffusion_models/wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors &
dl $R split_files/diffusion_models/wan2.2_fun_vace_low_noise_14B_fp8_scaled.safetensors &
dl $R split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors &
dl $R split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors &
dl $R split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors &
dl $R split_files/vae/wan_2.1_vae.safetensors &
hf download facebook/sapiens2-pose-1b sapiens2_1b_pose.safetensors --local-dir /root/hf/sapiens >/dev/null && echo "got sapiens" &
wait
S=/root/hf/split_files
ln -sf $S/diffusion_models/wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors diffusion_models/Wan2.2-VACE-Fun-A14B-high-noise-fp8_scaled.safetensors
ln -sf $S/diffusion_models/wan2.2_fun_vace_low_noise_14B_fp8_scaled.safetensors diffusion_models/Wan2.2-VACE-Fun-A14B-low-noise-fp8_scaled.safetensors
ln -sf $S/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors text_encoders/
ln -sf $S/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors loras/
ln -sf $S/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors loras/
ln -sf $S/vae/wan_2.1_vae.safetensors vae/
ln -sf /root/hf/sapiens/sapiens2_1b_pose.safetensors sapiens2/
ls -laL diffusion_models loras text_encoders vae sapiens2
du -shL /root/hf
echo SETUP_DONE
