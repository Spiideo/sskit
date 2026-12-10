# SAM 3D Body baseline for 3D pose on SynLoc

The baseline of the SynLoc 3D pose benchmark: a top-down pipeline around
[SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) that turns one 4K image and its
camera calibration into a scored BODY-25 skeleton per human, in the image and in pitch coordinates.

1. **Detection** (`detector.py`). YOLO26x-seg on the original image at native resolution, person
   class, confidence 0.3. The oracle variant takes the ground-truth boxes instead.
2. **Lens handling** (`inference.py`). SAM 3D Body expects a pinhole camera, so the image is
   resampled into a virtual pinhole view at the on-axis scale of the lens, large enough to hold the
   whole image (`sskit.undistort_image`). Boxes and masks are mapped along.
3. **Mesh recovery** (`sam3d.py`). Per box, SAM 3D Body runs in body-only mode with the box, the
   mask and the intrinsics of the view as prompts. The 25 BODY-25 joints are picked from its 70
   keypoints with the index table of the FIFA starter kit, MidHip being the mean of the hips
   (`sskit.pose.mhr70_to_body25`).
4. **Placement** (`placement.py`). The 2D keypoints are the 3D joints projected through the lens
   model into the original image. In 3D the body is placed on the pitch in one of three ways:

   | placement | |
   |---|---|
   | `raw` | the predicted camera translation, moved to pitch coordinates |
   | `ground` | the FIFA starter kit: the joint lowest in the image among the 15 challenge joints stands on the pitch, then MidHip is pulled back onto its viewing ray (`sskit.ground_skeleton`) |
   | `ground-z` | the same with the joint that has the lowest z in the predicted skeleton, among all 25 |

5. **Evaluation**. `sskit.pose_eval` scores every placement with the full protocol.

## Setup

In a Python >= 3.11 environment with a CUDA build of torch and torchvision:

```bash
  bash pose_baseline/setup.sh
```

installs the dependencies, sskit from this checkout, a pinned clone of SAM 3D Body and the weights
into `pose_baseline/checkpoints`. The SAM 3D Body checkpoint is gated: request access to
[facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) and log in to
Hugging Face first. The dataset is expected in `data/SoccerNet/SpiideoSynLoc` (`--data`), with the
keypoint annotations in `annotations/person_keypoints_<split>.json`.

## Reproducing the paper

All experiments are on the test split (9 309 images, 147 967 humans). The model takes about 2 s per
image on an NVIDIA GH200, so it is run once per prompt source, split over several GPUs, and cached;
placement and evaluation then take minutes on a CPU.

```bash
  # model output of the three prompt sources, 8 shards each
  for prompts in masks boxes gt; do
    for k in 0 1 2 3 4 5 6 7; do
      python pose_baseline/run.py --split test --prompts $prompts --shard $k/8
    done
  done

  # results and prompt ablation (YOLO boxes + masks, YOLO boxes, ground-truth boxes),
  # each with the three placements of the placement ablation
  for prompts in masks boxes gt; do
    python pose_baseline/run.py --split test --prompts $prompts
  done

  python pose_baseline/oracle.py --split test    # placement ablation, ground-truth skeleton rows
  python pose_baseline/sweep.py --split test     # detection threshold ablation
```

Without `--shard`, `run.py` runs the model itself if there is no cached output. The `mini` split
(7 images) runs everything in a few minutes: use `--split mini` to try it. The detector at 4K and
SAM 3D Body on the up to 100 boxes of an image share the GPU and need more than 10 GB of its memory.

| paper | source |
|---|---|
| results table, prompt ablation | `outputs/test/{masks,boxes,gt}/ground-z/metrics.json` |
| placement ablation | `outputs/test/{masks,boxes,gt}/{raw,ground,ground-z}/metrics.json` and, for the ground-truth skeleton rows, `outputs/test/oracle/{ground,ground-z}/metrics.json` |
| per-joint errors | `3d.per_joint_global` and `3d.per_joint_local` in `outputs/test/masks/ground-z/metrics.json` |
| visibility ablation | `visibility` in `outputs/test/masks/ground-z/metrics.json` |
| detection threshold ablation | `outputs/test/masks/sweep.json` |
| qualitative results | `outputs/test/masks/ground-z/vis_*.jpg` |

## Outputs

`run.py` writes to `pose_baseline/outputs/<split>/<prompts>/` (`--out`):

* `sam3d.npz`, the model output per detected human (see `inference.py`); `sam3d.K-of-N.npz` for a shard,
* `<placement>/predictions_bbox.json`, `predictions_keypoints.json` and `keypoints_3d.json`, the
  predictions in the format of `sskit.pose_eval`,
* `<placement>/metrics.json` and `eval.txt`, every metric of the protocol as a dict and as a text report,
* `<placement>/vis_*.jpg`, the first ten images with the ground truth in green and the predictions in red.

`oracle.py` writes the same files for the ground-truth skeletons to `outputs/<split>/oracle/`, and
`sweep.py` adds `sweep.json` with one row of metrics per score threshold.
