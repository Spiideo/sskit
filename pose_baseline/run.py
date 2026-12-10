"""SAM 3D Body baseline of the SynLoc 3D pose benchmark.

Per image: people are detected and segmented with YOLO26x-seg (or the ground-truth boxes are
used), the image is resampled into a virtual pinhole view, SAM 3D Body recovers a body per box
in that view, and the bodies are placed on the pitch with each of the three placements (raw,
ground, ground-z). Every placement is written to <out>/<placement>/ as prediction files and
scored with sskit.pose_eval (metrics.json, eval.txt), with overlays of the first images.

    python pose_baseline/run.py --split test                    # main configuration
    python pose_baseline/run.py --split test --prompts boxes    # prompt ablation: no masks
    python pose_baseline/run.py --split test --prompts gt       # prompt ablation: oracle boxes

Outputs go to --out, by default pose_baseline/outputs/<split>/<prompts>. The model output is
cached in <out>/sam3d.npz; delete it to run the model again. To spread the
model over several GPUs, run every shard and then once more without --shard:

    for k in 0 1 2 3 4 5 6 7; do python pose_baseline/run.py --split test --shard $k/8; done
    python pose_baseline/run.py --split test
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sskit import Draw, imread
from sskit.pose_eval import evaluate_directory, save_predictions

import inference
from placement import PLACEMENTS, predictions

HERE = Path(__file__).resolve().parent
OVERLAYS = 10    # images to draw


def parser(description):
    """The arguments shared by run.py, sweep.py and oracle.py."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/SoccerNet/SpiideoSynLoc"), help="dataset root")
    p.add_argument("--split", default="test", help="images in <data>/<split>, ground truth in "
                   "<data>/annotations/person_keypoints_<split>.json")
    p.add_argument("--out", type=Path, default=None, help="output directory")
    return p


def parse(p, out=None):
    """Parse the arguments, adding the ground truth path `gt` and the default of --out:
    pose_baseline/outputs/<split>/<out>, with the prompt source for <out> unless given."""
    args = p.parse_args()
    args.gt = args.data / "annotations" / f"person_keypoints_{args.split}.json"
    args.out = args.out or HERE / "outputs" / args.split / (out or args.prompts)
    return args


def raw_output(args, gt):
    """The model output of this configuration: cached, merged from shards, or computed now."""
    cache = args.out / "sam3d.npz"
    if cache.exists():
        return dict(np.load(cache))
    if any(args.out.glob("sam3d.*-of-*.npz")):
        return inference.merge_shards(args.out)
    raw = inference.run(gt, args.data / args.split, args.prompts, args.checkpoints)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **raw)
    return raw


def draw_overlays(gt, dets, image_dir, out, n=OVERLAYS):
    """Ground-truth skeletons in green, predicted boxes and skeletons in red, for the first n images."""
    skeletons = lambda items: np.array([it["keypoints"] for it in items], float).reshape(-1, 25, 3)   # noqa: E731
    for im in sorted(gt["images"], key=lambda im: im["file_name"])[:n]:
        people = [d for d in dets if d["image_id"] == im["id"]]
        img = Draw(imread(str(image_dir / im["file_name"])))
        img.skeleton(skeletons([a for a in gt["annotations"] if a["image_id"] == im["id"]]), fill=(0, 200, 0), width=2)
        for x, y, w, h in (d["bbox"] for d in people):
            img.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=1)
        img.skeleton(skeletons(people), fill=(255, 0, 0), width=2)
        img.save(out / ("vis_" + im["file_name"]))


def main():
    p = parser(__doc__)
    p.add_argument("--prompts", choices=inference.PROMPTS, default="masks",
                   help="SAM 3D Body prompts: YOLO26x-seg boxes and masks (default), its boxes only, or the ground-truth boxes")
    p.add_argument("--checkpoints", type=Path, default=HERE / "checkpoints", help="weights downloaded by setup.sh")
    p.add_argument("--shard", default=None, metavar="K/N", help="only run the model, on every N-th image starting at K")
    args = parse(p)
    with open(args.gt) as fd:
        gt = json.load(fd)
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        raw = inference.run(gt, args.data / args.split, args.prompts, args.checkpoints, (k, n))
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez(args.out / f"sam3d.{k}-of-{n}.npz", **raw)
        return
    raw = raw_output(args, gt)
    for placement in PLACEMENTS:
        dets, kp3d = predictions(gt, raw, placement)
        save_predictions(args.out / placement, dets, kp3d)
        evaluate_directory(args.gt, args.out / placement, dict(split=args.split, prompts=args.prompts, placement=placement))
        draw_overlays(gt, dets, args.data / args.split, args.out / placement)


if __name__ == "__main__":
    main()
