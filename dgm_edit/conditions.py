import os
import sys

import numpy as np
from PIL import Image

from .utils import load_rgb, save_image

CONDITIONS = ("pose", "depth")
NUM_BODY_KEYPOINTS = 18


def _import_openpose():
    try:
        from controlnet_aux import OpenposeDetector
        from controlnet_aux.open_pose import draw_poses
    except AttributeError:
        for name in [m for m in sys.modules if m.startswith("controlnet_aux")]:
            del sys.modules[name]
        sys.modules["mediapipe"] = None
        from controlnet_aux import OpenposeDetector
        from controlnet_aux.open_pose import draw_poses
    return OpenposeDetector, draw_poses


def poses_to_keypoints(poses):
    people = []
    for pose in poses:
        kps = np.full((NUM_BODY_KEYPOINTS, 2), np.nan, dtype=np.float32)
        for i, kp in enumerate(pose.body.keypoints[:NUM_BODY_KEYPOINTS]):
            if kp is not None:
                kps[i] = (kp.x, kp.y)
        people.append(kps)
    return people


class PoseEstimator:
    def __init__(self, device="cuda", model_id="lllyasviel/Annotators"):
        detector_cls, self._draw = _import_openpose()
        self.detector = detector_cls.from_pretrained(model_id).to(device)

    def detect(self, image):
        return self.detector.detect_poses(np.ascontiguousarray(image))

    def keypoints(self, image):
        return poses_to_keypoints(self.detect(image))

    def __call__(self, image):
        h, w = image.shape[:2]
        canvas = self._draw(self.detect(image), h, w, draw_body=True, draw_hand=False, draw_face=False)
        return np.ascontiguousarray(canvas[..., :3]).astype(np.uint8)


class DepthEstimator:
    def __init__(self, device="cuda", model_id="Intel/dpt-hybrid-midas"):
        from transformers import pipeline

        self.pipe = pipeline("depth-estimation", model=model_id, device=device)

    def depth(self, image):
        h, w = image.shape[:2]
        out = self.pipe(Image.fromarray(image))["depth"]
        if out.size != (w, h):
            out = out.resize((w, h), Image.BICUBIC)
        return np.array(out, dtype=np.float32) / 255.0

    def __call__(self, image):
        d = (self.depth(image) * 255.0).round().astype(np.uint8)
        return np.repeat(d[..., None], 3, axis=2)


def build_estimator(kind, device="cuda"):
    if kind == "pose":
        return PoseEstimator(device)
    if kind == "depth":
        return DepthEstimator(device)
    raise ValueError(f"unknown condition '{kind}', choose from {CONDITIONS}")


def has_person(pose_map):
    return bool(pose_map.max() > 0)


class ConditionStore:
    def __init__(self, path_fn, device="cuda"):
        self.path_fn = path_fn
        self.device = device
        self.estimators = {}

    def estimator(self, kind):
        if kind not in self.estimators:
            self.estimators[kind] = build_estimator(kind, self.device)
        return self.estimators[kind]

    def get(self, kind, sample, image, overwrite=False):
        path = self.path_fn(kind, sample)
        if os.path.exists(path) and not overwrite:
            return load_rgb(path)
        cond = self.estimator(kind)(image)
        save_image(path, cond)
        return cond
