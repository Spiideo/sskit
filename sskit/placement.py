"""Placing a skeleton on the pitch from a single calibrated view."""
import torch

from sskit.camera import camera_position, image_to_ground, image_to_ray


def ground_skeleton(camera_matrix, undist_poly, skeleton, keypoints, joint, anchor, max_shift=(3.0, 3.0, 0.2)):
    """Translate skeletons so that one joint of each stands on the pitch, the grounding of the FIFA
    Skeletal Tracking Light starter kit for a single frame.

    skeleton   (N, J, 3) joints in world orientation and metric scale; the position is ignored
    keypoints  (N, J, 2) the same joints in the image, normalised coordinates
    joint      (N,) index of the joint of each skeleton that touches the ground
    anchor     index of the joint that is afterwards pulled back onto its own viewing ray

    The viewing ray through keypoints[joint] is intersected with the plane z = 0 and the skeleton is
    moved to put the joint there. Then the anchor joint is moved onto the ray through its keypoint by
    the smallest translation, clamped to +-max_shift metres per world axis (the starter kit's
    fine_tune_translation, which minimises the reprojection error of the anchor over a track with a
    bounded L-BFGS; for one frame this is its closed form). Returns the placed skeletons (N, J, 3)."""
    skeleton, keypoints = torch.as_tensor(skeleton), torch.as_tensor(keypoints)
    n = torch.arange(len(skeleton))
    skeleton = skeleton + (image_to_ground(camera_matrix, undist_poly, keypoints[n, joint]) - skeleton[n, joint])[:, None]
    origin = camera_position(camera_matrix)[..., 0]
    ray = torch.nn.functional.normalize(image_to_ray(camera_matrix, undist_poly, keypoints[:, anchor]), dim=-1)
    along = ((skeleton[:, anchor] - origin) * ray).sum(-1, keepdim=True).clamp_min(0)
    max_shift = torch.as_tensor(max_shift, dtype=skeleton.dtype)
    shift = (origin + along * ray - skeleton[:, anchor]).clamp(-max_shift, max_shift)
    return skeleton + shift[:, None]
