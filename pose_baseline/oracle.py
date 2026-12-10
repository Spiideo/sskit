"""Floor of the ground-contact assumption: the ground and ground-z placements applied to the
ground-truth skeletons with their exact 2D keypoints, scored like predictions (the last rows of
the placement ablation). The skeletons are only translated, so every error is a placement error.

    python pose_baseline/oracle.py --split test

Writes <out>/<placement>/ like run.py, with --out defaulting to pose_baseline/outputs/<split>/oracle.
metrics.json also has `raised`, the fraction of humans whose grounded joint is in truth more than
5 cm above the pitch.
"""
import json

import torch
from sskit import unnormalize, world_to_camera
from sskit.pose_eval import evaluate_directory, save_predictions

from placement import camera_from_coco, contact_joint, place
from run import parse, parser

RAISED = 0.05    # metres


def grounded(gt, placement):
    """The ground-truth humans of `gt` placed with `placement`, as detections and 3D skeletons, and
    the fraction of them whose grounded joint is more than RAISED above the pitch."""
    annotations = {}
    for a in gt["annotations"]:
        annotations.setdefault(a["image_id"], []).append(a)
    by_id, raised = {}, 0
    for im in gt["images"]:
        anns = annotations.get(im["id"], [])
        if not anns:
            continue
        camera = camera_from_coco(im)
        truth = torch.tensor([a["keypoints_3d"] for a in anns], dtype=torch.float64).reshape(-1, 25, 4)[..., :3]
        world, keypoints = place(camera, world_to_camera(camera[0], truth), placement)
        joint = contact_joint(truth, keypoints, placement)
        raised += int((truth[torch.arange(len(truth)), joint, 2] > RAISED).sum())
        pixels = unnormalize(keypoints, (3, im["height"], im["width"]))
        pixels = torch.cat([pixels, torch.ones_like(pixels[..., :1])], -1).reshape(len(anns), -1).numpy().round(2)
        for a, k, w in zip(anns, pixels, world.numpy().round(4)):
            by_id[a["id"]] = (dict(image_id=a["image_id"], category_id=1, score=1.0, bbox=a["bbox"], keypoints=k.tolist()),
                              dict(image_id=a["image_id"], score=1.0, keypoints_3d=w.tolist()))
    dets, kp3d = zip(*(by_id[a["id"]] for a in gt["annotations"]))
    return list(dets), list(kp3d), raised / len(dets)


def main():
    args = parse(parser(__doc__), "oracle")
    with open(args.gt) as fd:
        gt = json.load(fd)
    for placement in ("ground", "ground-z"):
        dets, kp3d, raised = grounded(gt, placement)
        save_predictions(args.out / placement, dets, kp3d)
        evaluate_directory(args.gt, args.out / placement,
                           dict(split=args.split, prompts="ground-truth skeletons", placement=placement, raised=raised))


if __name__ == "__main__":
    main()
