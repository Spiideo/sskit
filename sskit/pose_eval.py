"""The complete 3D pose evaluation protocol of the SynLoc keypoint annotations in one call, and
the prediction files it scores.

A prediction directory holds three equally ordered json lists, one entry per detected human:

    predictions_bbox.json        COCO results: image_id, category_id, score, bbox
    predictions_keypoints.json   COCO results: image_id, category_id, score, keypoints (25 x [u, v, 1], pixels)
    keypoints_3d.json            image_id, score, keypoints_3d (25 x [x, y, z], pitch metres)

    python -m sskit.pose_eval data/SoccerNet/SpiideoSynLoc/annotations/person_keypoints_test.json PREDICTIONS_DIR

scores such a directory and writes metrics.json and eval.txt into it.
"""
import argparse
import json
import os
import tempfile

from sskit.coco import LOCSIM_KEYPOINT_SUBSETS, coco_eval
from sskit.pose import eval_3d, eval_ap_k, eval_neck, eval_orientation, eval_visibility, matched_pairs, visibility_subset

BBOX_KEYS = ("image_id", "category_id", "score", "bbox")
KEYPOINT_KEYS = ("image_id", "category_id", "score", "keypoints")


def save_predictions(directory, dets, kp3d):
    """Write the detections `dets` (image_id, category_id, score, bbox, keypoints) and their 3D
    skeletons `kp3d` (image_id, score, keypoints_3d) as the three json files of a prediction directory."""
    os.makedirs(directory, exist_ok=True)
    for name, rows in (("predictions_bbox.json", [{k: d[k] for k in BBOX_KEYS} for d in dets]),
                       ("predictions_keypoints.json", [{k: d[k] for k in KEYPOINT_KEYS} for d in dets]),
                       ("keypoints_3d.json", kp3d)):
        with open(os.path.join(directory, name), "w") as fd:
            json.dump(rows, fd)


def load_predictions(directory):
    """Inverse of save_predictions: (dets, kp3d)."""
    boxes, kps, kp3d = (json.load(open(os.path.join(directory, name)))
                        for name in ("predictions_bbox.json", "predictions_keypoints.json", "keypoints_3d.json"))
    if not len(boxes) == len(kps) == len(kp3d):
        raise ValueError(f"{directory}: {len(boxes)} boxes, {len(kps)} 2D and {len(kp3d)} 3D skeletons, expected the same count")
    if any(not b["image_id"] == k["image_id"] == k3["image_id"] for b, k, k3 in zip(boxes, kps, kp3d)):
        raise ValueError(f"{directory}: the three files do not list the same images in the same order")
    return [dict(b, keypoints=k["keypoints"]) for b, k in zip(boxes, kps)], kp3d


def visibility_ap(gt, dets2d, dets3d, log, exclude, locsim_tau=1.0, classes=(("visible", {2}), ("occluded", {1}))):
    """Keypoint (OKS) AP and BODY-25 3D-LocSim AP with the ground truth restricted to the joints of
    one visibility class (sskit.pose.visibility_subset), for each class: {name: {"keypoints": ...,
    "body25-3d-locsim": ...}} as coco_eval returns them."""
    out = {}
    for name, flags in classes:
        with tempfile.NamedTemporaryFile("w", suffix=".json") as fd:
            json.dump(visibility_subset(gt, flags), fd)
            fd.flush()
            log(f"-- ground truth restricted to the {name} joints (visibility flag in {sorted(flags)})")
            out[name] = {"keypoints": coco_eval(fd.name, dets2d, "keypoints", log, exclude=exclude),
                         "body25-3d-locsim": coco_eval(fd.name, dets3d, "body25-3d-locsim", log, exclude=exclude, locsim_tau=locsim_tau)}
    return out


def evaluate(gt_path, dets, kp3d, log=print, midhip="hipmean", iou_thr=0.5, locsim_tau=1.0, ap_k=(0.05, 0.10, 0.15)):
    """Every metric of the protocol for the detections `dets` and their 3D skeletons `kp3d` (see
    load_predictions) against the keypoint ground truth file `gt_path`, as one dict:

        bbox, keypoints      COCO box AP and keypoint (OKS) AP (sskit.coco.coco_eval)
        body25-3d-locsim, fifa15-3d-locsim, coco-3d-locsim
                             3D-LocSim AP over the joint subsets, with precision / recall / F1 /
                             frame accuracy at LocSim 0.5
        3d                   MPJPEs of the humans matched at box IoU >= iou_thr (sskit.pose.eval_3d)
        orientation, neck    orientation errors and Neck convention of the same pairs
        ap_k                 VoxelPose AP_K at the thresholds `ap_k` (metres)
        visibility           the errors split by the visibility flag of the ground-truth joints, with
                             the APs over the visible and over the occluded joints under "ap" and
                             the AP_K over the visible joints under "ap_k"

    midhip="hipmean" leaves MidHip out of every average, for predictors whose MidHip is the mean of
    the hips; "pelvis" scores it against the SMPL-X pelvis of the ground truth. `log` receives the
    text report."""
    with open(gt_path) as fd:
        gt = json.load(fd)
    exclude = () if midhip == "pelvis" else (8,)
    dets2d = [{k: d[k] for k in KEYPOINT_KEYS} for d in dets]
    dets3d = [dict(d, keypoints_3d=k["keypoints_3d"]) for d, k in zip(dets2d, kp3d)]
    m = {"bbox": coco_eval(gt_path, [{k: d[k] for k in BBOX_KEYS} for d in dets], "bbox", log),
         "keypoints": coco_eval(gt_path, dets2d, "keypoints", log, exclude=exclude)}
    for iou_type in LOCSIM_KEYPOINT_SUBSETS:
        m[iou_type] = coco_eval(gt_path, dets3d, iou_type, log, exclude=exclude, locsim_tau=locsim_tau)
    m["3d"] = eval_3d(gt, dets, kp3d, iou_thr, log, midhip)
    P, G, _ = matched_pairs(gt, dets, kp3d, iou_thr)
    m["orientation"] = eval_orientation(P, G, log)
    m["neck"] = eval_neck(P, G, log)
    m["ap_k"] = eval_ap_k(gt, dets, kp3d, log, ap_k, midhip)
    m["visibility"] = eval_visibility(gt, dets, kp3d, log, iou_thr, midhip)
    m["visibility"]["ap"] = visibility_ap(gt, dets2d, dets3d, log, exclude, locsim_tau)
    m["visibility"]["ap_k"] = {"visible": eval_ap_k(gt, dets, kp3d, log, ap_k, midhip, flags={2})}
    return m


def evaluate_directory(gt_path, directory, info=None, midhip="hipmean"):
    """Score the predictions saved in `directory` and write metrics.json (the dict of evaluate(),
    preceded by the entries of `info`) and the text report eval.txt next to them."""
    dets, kp3d = load_predictions(directory)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    metrics = dict(info or {}, midhip=midhip, **evaluate(gt_path, dets, kp3d, log, midhip))
    with open(os.path.join(directory, "metrics.json"), "w") as fd:
        json.dump(metrics, fd, indent=1)
    with open(os.path.join(directory, "eval.txt"), "w") as fd:
        fd.write("\n".join(lines) + "\n")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gt", help="keypoint ground truth, annotations/person_keypoints_<split>.json")
    p.add_argument("predictions", help="directory with predictions_bbox.json, predictions_keypoints.json and keypoints_3d.json")
    p.add_argument("--midhip", choices=["hipmean", "pelvis"], default="hipmean",
                   help="hipmean: the predicted MidHip is the mean of the hips and is left out of all averages (default); "
                        "pelvis: it is scored against the SMPL-X pelvis of the ground truth")
    args = p.parse_args()
    evaluate_directory(args.gt, args.predictions, midhip=args.midhip)
