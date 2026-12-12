import os

from sentry.paths import MODELS_DIR

MODELS_DIR.mkdir(exist_ok=True)

# Ultralytics writes settings.json to the user config dir by default
# (AppData\Roaming\Ultralytics). Point it inside the project instead so the
# repo stays self-contained and nothing leaks outside the project folder. The
# directory must already exist, otherwise ultralytics decides it is not
# writable and silently drops the file into the current working directory.
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR))

import cv2
from ultralytics import YOLO

# The keypoint layout and the Person class live in skeleton.py, which needs
# nothing beyond numpy. They are re-exported here so existing imports work.
from sentry.skeleton import (
    ARMS,
    L_ELBOW,
    L_EYE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ELBOW,
    R_EYE,
    R_SHOULDER,
    R_WRIST,
    Person,
)

__all__ = ["ARMS", "L_ELBOW", "L_EYE", "L_SHOULDER", "L_WRIST", "NOSE",
           "R_ELBOW", "R_EYE", "R_SHOULDER", "R_WRIST", "Person", "PoseDetector"]


def _pt(p):
    # cv2 refuses numpy integer tuples on some builds.
    return (int(p[0]), int(p[1]))


class PoseDetector:
    def __init__(self, weights="yolo11s-pose.pt", conf=0.5, kp_score=0.5):
        import torch
        self.conf = conf
        self.kp_score = kp_score
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(MODELS_DIR / weights))

    def detect(self, image):
        result = self.model.predict(image, conf=self.conf, device=self.device,
                                    verbose=False)[0]
        if result.keypoints is None or result.keypoints.xy is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        coords = result.keypoints.xy.cpu().numpy()
        scores = result.keypoints.conf
        scores = scores.cpu().numpy() if scores is not None else None

        people = []
        for i in range(len(coords)):
            s = scores[i] if scores is not None else [1.0] * len(coords[i])
            people.append(Person(boxes[i], coords[i], s, self.kp_score))
        return people

    # main.py uses this, mirroring FaceDetector.draw
    def draw(self, image, people, owner=None):
        for person in people:
            color = (0, 255, 0) if person is owner else (0, 165, 255)
            for shoulder, elbow, wrist in ARMS.values():
                a, b, c = (person.point(shoulder), person.point(elbow), person.point(wrist))
                if a is not None and b is not None:
                    cv2.line(image, _pt(a), _pt(b), color, 2)
                if b is not None and c is not None:
                    cv2.line(image, _pt(b), _pt(c), color, 2)
                if c is not None:
                    cv2.circle(image, _pt(c), 6, color, -1)
