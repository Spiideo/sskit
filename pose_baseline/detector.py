"""Person boxes and masks: YOLO26x-seg on the original image."""
import numpy as np
import torch

CONFIDENCE = 0.3     # every detection above it is kept; sweep.py re-scores higher thresholds
IMAGE_SIZE = 3840    # native 4K: the athletes are 30 to 250 px tall


class PersonDetector:
    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))

    def __call__(self, image):
        """image (3, h, w) float RGB in [0, 1] -> boxes (N, 4) as pixel (x0, y0, x1, y1),
        masks (N, h, w) bool and scores (N,) of the people in it, as tensors."""
        bgr = (image.flip(0).permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
        res = self.model.predict(np.ascontiguousarray(bgr), conf=CONFIDENCE, classes=[0], imgsz=IMAGE_SIZE,
                                 retina_masks=True, verbose=False)[0]
        if res.masks is None:
            return torch.zeros(0, 4, dtype=torch.float64), torch.zeros((0,) + image.shape[1:], dtype=torch.bool), torch.zeros(0)
        return res.boxes.xyxy.cpu().double(), res.masks.data.cpu() > 0.5, res.boxes.conf.cpu()
