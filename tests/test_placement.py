"""Camera frame conversions, pinhole-view boxes and ground_skeleton (no example data needed)."""
import numpy as np
import torch

from sskit import (camera_from_coco, camera_position, camera_to_world, distort, ground_skeleton, image_to_ground,
                   image_to_ray, normalize, to_cartesian, undistort, undistort_boxes, undistort_image, world_to_camera,
                   world_to_image, world_to_undistorted)

# SpiideoSynLoc mini image 0
IMAGE = {"width": 3840, "height": 2160,
         "camera_matrix": [[-0.4692924916744232, 0.8643712997436523, 0.1806289255619049, -31.647363662719727],
                           [0.3804343640804291, 0.013310536742210388, 0.9247121214866638, 6.220673084259033],
                           [-0.7968903183937073, -0.5026779174804688, 0.33508309721946716, -46.556434631347656]],
         "dist_poly": [0.03668929636478424, -0.18116715550422668, 0.26817721128463745, 0.03681742399930954,
                       -0.40782368183135986, 0.25091075897216797, -0.11876903474330902, 0.7688610553741455,
                       -0.0007075478788465261],
         "undist_poly": [3.73205502959828e-12, -1.1132051010165345e-11, 1.271311094591665e-11, -6.655078831768746e-12,
                         1.0398279428482056, -0.5045416951179504, 0.23418931663036346, 1.3027212619781494,
                         0.0008982417639344931]}
P, DIST, UNDIST = camera_from_coco(IMAGE)


def people(n, seed=0):
    """Standing skeletons (n, 25, 3) in view of the camera: joint 0 on the pitch, the others above it."""
    rng = np.random.default_rng(seed)
    feet = image_to_ground(P, UNDIST, torch.tensor(rng.uniform(-0.3, 0.3, (n, 2)) * [1, 0.4]))
    body = torch.tensor(rng.uniform([-0.3, -0.3, 0.05], [0.3, 0.3, 1.8], (n, 25, 3)))
    body[:, 0] = 0
    return feet[:, None] + body


def test_camera_from_coco():
    assert P.shape == (3, 4) and DIST.shape == UNDIST.shape == (9,)
    assert P.dtype == DIST.dtype == UNDIST.dtype == torch.float64


def test_camera_frame():
    X = people(5)
    Xc = world_to_camera(P, X)
    assert (Xc[..., 2] > 0).all()                                   # in front of the camera
    assert torch.allclose(to_cartesian(Xc), world_to_undistorted(P, X))
    assert torch.allclose(camera_to_world(P, Xc), X)
    assert torch.allclose(world_to_camera(P, camera_position(P)[:, 0]), torch.zeros(3, dtype=torch.float64), atol=1e-9)


def test_image_to_ray():
    X = people(5)
    origin = camera_position(P)[:, 0]
    pkt = world_to_image(P, DIST, X)
    ray = image_to_ray(P, UNDIST, pkt)
    # the ray of a projected point passes through it, up to the fit of the undistortion polynomial
    to_point = X - origin
    off_ray = torch.linalg.cross(ray, to_point).norm(dim=-1) / ray.norm(dim=-1)
    assert off_ray.max() < 0.02
    # and it meets the pitch where image_to_ground says
    ground = origin - origin[2] / ray[..., 2:] * ray
    assert torch.allclose(ground, image_to_ground(P, UNDIST, pkt), atol=1e-9)


def test_undistort_boxes():
    shape = (3, IMAGE["height"] // 8, IMAGE["width"] // 8)
    _, K = undistort_image(DIST, torch.zeros(1, *shape), float(DIST[-2]), output_size="full", return_k=True, undist_poly=UNDIST)
    boxes = torch.tensor([[10.0, 20.0, 40.0, 90.0], [400.0, 200.0, 430.0, 260.0], [240.0, 135.0, 240.0, 135.0]])
    out = undistort_boxes(UNDIST, boxes, K, shape)
    assert out.shape == (3, 4)
    for (x0, y0, x1, y1), (u0, v0, u1, v1) in zip(boxes.tolist(), out.tolist()):
        edge = torch.tensor([[x, y] for x in np.linspace(x0, x1, 5) for y in np.linspace(y0, y1, 5)])
        q = undistort(UNDIST, normalize(edge, shape)) * K[0, 0] + K[:2, 2]
        assert q[:, 0].min() >= u0 - 0.5 and q[:, 0].max() <= u1 + 0.5 and q[:, 1].min() >= v0 - 0.5 and q[:, 1].max() <= v1 + 0.5
    assert out[2, 0] == out[2, 2] and out[2, 1] == out[2, 3]        # a point stays a point
    # the view inverts the lens: its boxes project back onto the originals
    back = distort(DIST, (out[:, :2] - K[:2, 2]) / K[0, 0]) * shape[2] + torch.tensor([(shape[2] - 1) / 2, (shape[1] - 1) / 2])
    assert (back - boxes[:, :2]).abs().max() < 2
    assert undistort_boxes(UNDIST, torch.zeros(0, 4), K, shape).shape == (0, 4)


def test_ground_skeleton_recovers_standing_people():
    X = people(8)
    keypoints = world_to_image(P, DIST, X)
    joint = torch.zeros(len(X), dtype=torch.long)
    moved = X + torch.tensor([3.0, -7.0, 2.0])                       # the input position is ignored
    placed = ground_skeleton(P, UNDIST, moved, keypoints, joint, anchor=8)
    assert (placed - X).abs().max() < 0.02
    # only a translation
    assert torch.allclose(placed - placed[:, :1], X - X[:, :1], atol=1e-9)


def test_ground_skeleton_clamps_the_refinement():
    X = people(8, seed=1) + torch.tensor([0.0, 0.0, 1.0])            # everyone jumps one metre
    keypoints = world_to_image(P, DIST, X)
    joint = torch.zeros(len(X), dtype=torch.long)
    on_ground = image_to_ground(P, UNDIST, keypoints[:, 0])
    placed = ground_skeleton(P, UNDIST, X, keypoints, joint, anchor=8)
    shift = placed[:, 0] - on_ground
    assert (shift.abs() <= torch.tensor([3.0, 3.0, 0.2]) + 1e-9).all()
    assert (placed[:, 0, 2] <= 0.2 + 1e-9).all()                    # the foot stays near the pitch
    free = ground_skeleton(P, UNDIST, X, keypoints, joint, anchor=8, max_shift=(100.0, 100.0, 100.0))
    ray = image_to_ray(P, UNDIST, keypoints[:, 8])
    off_ray = torch.linalg.cross(ray, free[:, 8] - camera_position(P)[:, 0]).norm(dim=-1) / ray.norm(dim=-1)
    assert off_ray.max() < 1e-6                                     # unclamped, the anchor is on its ray
