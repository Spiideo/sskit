"""Detection, lens handling and mesh recovery: images -> raw SAM 3D Body output per person.

The output of the model is independent of how the bodies are later placed on the pitch, so it is
computed once per prompt source and kept in <out>/sam3d.npz, one row per person:

    image_id           (N,)
    score              (N,)        detection score, 1 for ground-truth boxes
    bbox               (N, 4)      pixel (x, y, w, h) in the original image
    pred_keypoints_3d  (N, 70, 3)  MHR keypoints relative to the body root, metric camera frame
    pred_cam_t         (N, 3)      translation of the root in the same frame
"""
from pathlib import Path

import numpy as np
import torch
from sskit import imread, undistort_boxes, undistort_image

from detector import PersonDetector
from placement import camera_from_coco
from sam3d import SAM3DBody

PROMPTS = ("masks", "boxes", "gt")   # YOLO26x-seg boxes + masks, YOLO26x-seg boxes, ground-truth boxes


def ground_truth_boxes(annotations):
    """Oracle prompts: the annotated boxes as (x0, y0, x1, y1), all with score 1."""
    boxes = torch.tensor([a["bbox"] for a in annotations], dtype=torch.float64).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    return boxes, torch.ones(len(boxes))


def pinhole_view(image, dist_poly, undist_poly, size="full"):
    """SAM 3D Body expects a pinhole camera: resample `image` (1, C, h, w) into a virtual pinhole
    view at the on-axis scale of the lens (dist_poly[-2], so the pixels at the centre keep their
    size) and return it with its intrinsics K. size="full" makes the view large enough to hold the
    whole image, (W, H) gives it that size."""
    return undistort_image(dist_poly, image, float(dist_poly[-2]), output_size=size, return_k=True, undist_poly=undist_poly)


def masks_to_view(masks, dist_poly, undist_poly, size, chunk=8):
    """(N, h, w) bool masks of the original image resampled like the image into the (W, H) pinhole view."""
    out = [pinhole_view(masks[i:i + chunk][None].float(), dist_poly, undist_poly, size)[0][0] > 0.5
           for i in range(0, len(masks), chunk)]
    return torch.cat(out)


def run(gt, image_dir, prompts, checkpoints, shard=(0, 1)):
    """Run the pipeline on every shard[1]-th image of the ground truth `gt` starting at shard[0],
    with the given prompt source, and return the raw output described above."""
    checkpoints = Path(checkpoints)
    detector = None if prompts == "gt" else PersonDetector(checkpoints / "yolo26x-seg.pt")
    model = SAM3DBody(checkpoints / "sam-3d-body-dinov3" / "model.ckpt", checkpoints / "mhr_model.pt")
    annotations = {}
    for a in gt["annotations"]:
        annotations.setdefault(a["image_id"], []).append(a)
    rows = dict(image_id=[], score=[], bbox=[], pred_keypoints_3d=[], pred_cam_t=[])
    for im in sorted(gt["images"], key=lambda im: im["file_name"])[shard[0]::shard[1]]:
        _, dist_poly, undist_poly = camera_from_coco(im)
        image = imread(str(Path(image_dir) / im["file_name"]))
        if prompts == "gt":
            boxes, scores = ground_truth_boxes(annotations.get(im["id"], []))
        else:
            boxes, masks, scores = detector(image)
        print(f"{im['file_name']}: {len(boxes)} people", flush=True)
        if len(boxes) == 0:
            continue
        view, K = pinhole_view(image[None], dist_poly, undist_poly)
        view_masks = masks_to_view(masks, dist_poly, undist_poly, (view.shape[-1], view.shape[-2])) if prompts == "masks" else None
        view = (view[0].permute(1, 2, 0) * 255).round().clamp(0, 255).to(torch.uint8).numpy()
        keypoints, translation = model(view, undistort_boxes(undist_poly, boxes, K, image.shape), K, view_masks)
        rows["pred_keypoints_3d"].extend(keypoints)
        rows["pred_cam_t"].extend(translation)
        rows["image_id"].extend([im["id"]] * len(boxes))
        rows["score"].extend(scores.tolist())
        rows["bbox"].extend(torch.cat([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1).tolist())
    return {k: np.array(v) for k, v in rows.items()}


def merge_shards(out):
    """Concatenate the sam3d.K-of-N.npz files of a sharded run into <out>/sam3d.npz, in image order."""
    files = sorted(Path(out).glob("sam3d.*-of-*.npz"))
    n = int(files[0].name.split("-of-")[1].split(".")[0]) if files else 0
    if not files or len(files) != n:
        raise FileNotFoundError(f"{out}: {len(files)} of {n or 'N'} shard files, run the missing shards first")
    parts = [np.load(f) for f in files]
    raw = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    order = np.argsort(raw["image_id"], kind="stable")
    raw = {k: v[order] for k, v in raw.items()}
    np.savez(Path(out) / "sam3d.npz", **raw)
    return raw
