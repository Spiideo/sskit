#!/bin/bash
# Dependencies and weights of the SAM 3D Body baseline. Run inside a Python >= 3.11 environment
# (MHR requires it) that already has torch and torchvision:
#
#   bash pose_baseline/setup.sh
#
# The SAM 3D Body checkpoint is gated on Hugging Face: request access at
# https://huggingface.co/facebook/sam-3d-body-dinov3 and log in (`hf auth login` or HF_TOKEN) first.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
SAM3D_REPO=https://github.com/facebookresearch/sam-3d-body.git
SAM3D_COMMIT=b5c765a
MHR_REPO=https://github.com/facebookresearch/MHR.git
HF_MODEL=facebook/sam-3d-body-dinov3
YOLO_URL=https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-seg.pt
CKPT=$HERE/checkpoints

python -m pip install -r "$HERE/requirements.txt"
python -m pip install -e "$HERE/.."                 # sskit
python -m pip install "git+$MHR_REPO"               # Momentum Human Rig, the body model of SAM 3D Body

# sam_3d_body is not a package upstream: make a pinned clone importable
[ -d "$HERE/sam-3d-body" ] || git clone "$SAM3D_REPO" "$HERE/sam-3d-body"
git -C "$HERE/sam-3d-body" checkout -q "$SAM3D_COMMIT"
echo "$HERE/sam-3d-body" > "$(python -c 'import site; print(site.getsitepackages()[0])')/sam_3d_body.pth"

mkdir -p "$CKPT"
[ -f "$CKPT/mhr_model.pt" ] || (cd "$CKPT" && mhr-download-assets --member assets/mhr_model.pt --output mhr_model.pt && rm -f assets.zip)
[ -f "$CKPT/yolo26x-seg.pt" ] || curl -L --fail -o "$CKPT/yolo26x-seg.pt" "$YOLO_URL"
[ -f "$CKPT/sam-3d-body-dinov3/model.ckpt" ] || python -c "
from huggingface_hub import snapshot_download
snapshot_download('$HF_MODEL', local_dir='$CKPT/sam-3d-body-dinov3')"

python -c "import torch, sam_3d_body, mhr, ultralytics, xtcocotools, sskit.pose_eval; print('setup done, cuda:', torch.cuda.is_available())"
