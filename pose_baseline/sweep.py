"""Detection threshold ablation: re-score the predictions of run.py (ground-z placement) with only
the detections above a score threshold, for the thresholds 0.30, 0.35, ..., 1.00.

    python pose_baseline/sweep.py --split test

--out is the output directory of run.py, by default that of the main configuration,
pose_baseline/outputs/<split>/masks. Writes <out>/sweep.json, one row per threshold: box, keypoint and BODY-25 3D-LocSim AP, the
precision / recall / F1 / frame accuracy at 3D LocSim 0.5 with the sweep threshold as the score
threshold, and the MPJPEs over the matched humans with the fraction of humans matched.
"""
import json

import numpy as np
from sskit.coco import coco_eval
from sskit.pose import eval_3d
from sskit.pose_eval import BBOX_KEYS, KEYPOINT_KEYS, load_predictions

from run import parse, parser

THRESHOLDS = np.linspace(0.3, 1.0, 15).round(2).tolist()
EXCLUDE = (8,)    # MidHip, as in sskit.pose_eval.evaluate


def score(gt, gt_path, dets, kp3d, threshold, log=lambda s: None):
    keep = [i for i, d in enumerate(dets) if d["score"] >= threshold]
    row = dict(threshold=threshold, n_det=len(keep), n_gt=len(gt["annotations"]))
    if not keep:
        return row
    dets, kp3d = [dets[i] for i in keep], [kp3d[i] for i in keep]
    dets2d = [{k: d[k] for k in KEYPOINT_KEYS} for d in dets]
    dets3d = [dict(d, keypoints_3d=k["keypoints_3d"]) for d, k in zip(dets2d, kp3d)]
    bbox = coco_eval(gt_path, [{k: d[k] for k in BBOX_KEYS} for d in dets], "bbox", log)
    kpt = coco_eval(gt_path, dets2d, "keypoints", log, exclude=EXCLUDE)
    loc = coco_eval(gt_path, dets3d, "body25-3d-locsim", log, exclude=EXCLUDE, score_threshold=threshold)
    e3d = eval_3d(gt, dets, kp3d, 0.5, log)
    row.update(bbox_ap=bbox["AP"], bbox_ap50=bbox["AP50"], kpt_ap=kpt["AP"], kpt_ap50=kpt["AP50"],
               locsim_ap=loc["AP"], locsim_ap50=loc["AP50"], precision_locsim50=loc["precision_50"],
               recall_locsim50=loc["recall_50"], f1_locsim50=loc["f1_50"], frame_accuracy_locsim50=loc["frame_accuracy"],
               n_matched=e3d["n_matched"], matched_frac=e3d["n_matched"] / e3d["n_gt"])
    if e3d["n_matched"]:
        row.update(mpjpe_local=e3d["mpjpe_local"], mpjpe_global=e3d["mpjpe_global"], pa_mpjpe=e3d["pa_mpjpe"])
    return row


def main():
    args = parse(parser(__doc__), "masks")
    with open(args.gt) as fd:
        gt = json.load(fd)
    dets, kp3d = load_predictions(args.out / "ground-z")
    rows = []
    for threshold in THRESHOLDS:
        rows.append(score(gt, args.gt, dets, kp3d, threshold))
        print(json.dumps(rows[-1]), flush=True)
    with open(args.out / "sweep.json", "w") as fd:
        json.dump(rows, fd, indent=1)


if __name__ == "__main__":
    main()
