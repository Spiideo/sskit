"""Placement of the recovered bodies on the pitch: raw model output -> BODY-25 predictions."""
import numpy as np
import torch
from sskit import camera_to_world, distort, ground_skeleton, to_cartesian, unnormalize
from sskit.pose import BODY25_TO_FIFA15, mhr70_to_body25

PLACEMENTS = ("raw", "ground", "ground-z")
MIDHIP = 8


def camera_from_coco(image):
    """(camera_matrix, dist_poly, undist_poly) of an image entry of the annotation file."""
    return tuple(torch.tensor(image[k], dtype=torch.float64) for k in ("camera_matrix", "dist_poly", "undist_poly"))


def place(camera, joints, placement):
    """Place skeletons seen by one camera.

    camera     (camera_matrix, dist_poly, undist_poly)
    joints     (N, 25, 3) BODY-25 joints in the metric camera frame, as the model predicts them
    placement  "raw"       trust the predicted camera translation
               "ground"    FIFA starter kit: the joint lowest in the image among the 15 challenge
                           joints stands on the pitch
               "ground-z"  the joint with the lowest z of the skeleton in world orientation, among
                           all 25, stands on the pitch

    Returns the joints in pitch coordinates (N, 25, 3) and their projection through the lens model
    in normalised image coordinates (N, 25, 2), which does not depend on the placement."""
    camera_matrix, dist_poly, undist_poly = camera
    keypoints = distort(dist_poly, to_cartesian(joints))
    world = camera_to_world(camera_matrix, joints)
    if placement != "raw":
        joint = contact_joint(world, keypoints, placement)
        world = ground_skeleton(camera_matrix, undist_poly, world, keypoints, joint, anchor=MIDHIP)
    return world, keypoints


def contact_joint(world, keypoints, placement):
    """Index (N,) of the joint that the placement "ground" or "ground-z" assumes to stand on the pitch."""
    if placement == "ground":
        return torch.tensor(BODY25_TO_FIFA15)[keypoints[:, BODY25_TO_FIFA15, 1].argmax(1)]
    return world[:, :, 2].argmin(1)


def predictions(gt, raw, placement):
    """The raw model output `raw` (see inference.py) as the detections and 3D skeletons that
    sskit.pose_eval scores: BODY-25 keypoints in the original image and in pitch coordinates."""
    images = {im["id"]: im for im in gt["images"]}
    joints = torch.from_numpy(mhr70_to_body25(raw["pred_keypoints_3d"].astype(np.float64))
                              + raw["pred_cam_t"].astype(np.float64)[:, None])
    world, pixels = torch.zeros_like(joints), torch.zeros_like(joints[..., :2])
    for image_id in np.unique(raw["image_id"]):
        rows = np.flatnonzero(raw["image_id"] == image_id)
        im = images[int(image_id)]
        world[rows], keypoints = place(camera_from_coco(im), joints[rows], placement)
        pixels[rows] = unnormalize(keypoints, (3, im["height"], im["width"]))
    keypoints = torch.cat([pixels, torch.ones_like(pixels[..., :1])], -1).reshape(len(pixels), -1).numpy().round(2)
    world = world.numpy().round(4)
    dets = [dict(image_id=int(i), category_id=1, score=float(s), bbox=[float(v) for v in b], keypoints=k.tolist())
            for i, s, b, k in zip(raw["image_id"], raw["score"], raw["bbox"], keypoints)]
    kp3d = [dict(image_id=d["image_id"], score=d["score"], keypoints_3d=w.tolist()) for d, w in zip(dets, world)]
    return dets, kp3d
