"""SAM 3D Body, prompted with boxes and optionally masks, as in the FIFA Skeletal Tracking Light
starter kit (preprocess.py)."""
import numpy as np
import torch


class SAM3DBody:
    def __init__(self, checkpoint, mhr_model):
        from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
        model, cfg = load_sam_3d_body(checkpoint_path=str(checkpoint), mhr_path=str(mhr_model))
        self.estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)

    def __call__(self, image, boxes, K, masks=None):
        """Body-only inference on one pinhole image.

        image  (H, W, 3) uint8 RGB
        boxes  (N, 4) pixel (x0, y0, x1, y1), one per person
        K      (3, 3) intrinsics of the image
        masks  (N, H, W) bool, one per box, or None to prompt with the boxes alone

        Returns the 70 MHR keypoints (N, 70, 3) relative to the body root and the translation
        (N, 3) of the root, both in the metric camera frame of K (OpenCV convention)."""
        people = self.estimator.process_one_image(
            image, bboxes=boxes.numpy().astype(np.float32),
            masks=None if masks is None else masks.numpy().astype(np.uint8),
            cam_int=K.float().reshape(1, 3, 3).to(self.estimator.device), inference_type="body")
        assert len(people) == len(boxes)
        return (np.stack([p["pred_keypoints_3d"] for p in people]), np.stack([p["pred_cam_t"] for p in people]))
