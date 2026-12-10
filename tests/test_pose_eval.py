"""sskit.pose_eval on predictions derived from the mini partition ground truth."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from sskit.coco import coco_eval
from sskit.pose_eval import evaluate_directory, load_predictions, save_predictions

GT = Path(os.environ.get("SSKIT_MINI_KEYPOINTS",
                         "/home/hakan/data/SoccerNet/SpiideoSynLoc/annotations/person_keypoints_mini.json"))


def predictions(gt, shift=0.0):
    """The ground truth as predictions, every skeleton moved `shift` metres along x."""
    dets, kp3d = [], []
    for a in gt["annotations"]:
        kp = np.array(a["keypoints"], float).reshape(25, 3)
        kp[:, 2] = 1
        world = np.array(a["keypoints_3d"], float).reshape(25, 4)[:, :3] + [shift, 0, 0]
        dets.append(dict(image_id=a["image_id"], category_id=1, score=1.0, bbox=a["bbox"], keypoints=kp.ravel().tolist()))
        kp3d.append(dict(image_id=a["image_id"], score=1.0, keypoints_3d=world.tolist()))
    return dets, kp3d


def test_evaluate_directory(tmp_path):
    if not GT.exists():
        pytest.skip(f"{GT} not found (set SSKIT_MINI_KEYPOINTS)")
    with open(GT) as fd:
        gt = json.load(fd)
    dets, kp3d = predictions(gt, shift=0.1)
    save_predictions(tmp_path, dets, kp3d)
    loaded = load_predictions(tmp_path)
    assert loaded[0] == dets and loaded[1] == kp3d

    m = evaluate_directory(GT, tmp_path, dict(method="shifted ground truth"))
    with open(tmp_path / "metrics.json") as fd:
        assert json.load(fd)["method"] == "shifted ground truth"
    assert (tmp_path / "eval.txt").stat().st_size > 0
    assert m["bbox"]["AP"] == pytest.approx(1) and m["keypoints"]["AP"] == pytest.approx(1)
    assert m["3d"]["n_matched"] == m["3d"]["n_gt"] == len(gt["annotations"])
    assert m["3d"]["mpjpe_global"] == pytest.approx(0.1) and m["3d"]["mpjpe_local"] == pytest.approx(0, abs=1e-9)
    assert m["3d"]["midhip_vs_gt_pelvis_global"] == pytest.approx(0.1)
    assert 0.9 < m["body25-3d-locsim"]["AP"] <= 1                    # LocSim of 10 cm is 0.97
    assert m["orientation"]["hips_heading_mean"] == pytest.approx(0, abs=1e-6)
    assert m["ap_k"]["global"]["AP5"] == 0 and m["ap_k"]["global"]["AP15"] == pytest.approx(1)
    assert m["ap_k"]["root"]["AP5"] == pytest.approx(1)
    assert m["visibility"]["all"]["mpjpe_global"] == pytest.approx(0.1)
    assert set(m["visibility"]["ap"]) == {"visible", "occluded"}

    # a mismatch between the files is an error
    save_predictions(tmp_path, dets, kp3d[:-1])
    with pytest.raises(ValueError):
        load_predictions(tmp_path)


def test_score_threshold():
    if not GT.exists():
        pytest.skip(f"{GT} not found (set SSKIT_MINI_KEYPOINTS)")
    with open(GT) as fd:
        gt = json.load(fd)
    dets, kp3d = predictions(gt)
    res = [dict(d, keypoints_3d=k["keypoints_3d"], score=0.9 if i % 2 else 0.4) for i, (d, k) in enumerate(zip(dets, kp3d))]
    log = lambda s: None   # noqa: E731
    best = coco_eval(str(GT), res, "body25-3d-locsim", log)
    assert best["recall_50"] == 1 and best["score_threshold"] < 0.4
    half = coco_eval(str(GT), res, "body25-3d-locsim", log, score_threshold=0.5)
    assert half["score_threshold"] == 0.5 and half["precision_50"] == 1 and 0.4 < half["recall_50"] < 0.6
    assert half["AP"] == best["AP"]
