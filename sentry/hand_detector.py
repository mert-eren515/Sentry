import hashlib
import os
import shutil
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

from sentry.paths import MODELS_DIR

MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
# SHA-256 of the file at MODEL_URL. The URL is versioned, so its contents do
# not change; anything else that arrives is not the model this code was built
# for and is refused.
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

# Bones to draw: palm outline plus the four joints of each finger.
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4),
               (0, 5), (5, 6), (6, 7), (7, 8),
               (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_model():
    MODELS_DIR.mkdir(exist_ok=True)
    if MODEL_PATH.exists():
        if _sha256(MODEL_PATH) == MODEL_SHA256:
            return
        print(f"WARNING: {MODEL_PATH.name} does not match its checksum, downloading it again")
    print(f"downloading hand_landmarker.task -> {MODEL_PATH}")

    # Written next to the target and only moved into place once complete and
    # verified, so an interrupted download never leaves a broken model behind
    # for the next start to fail on.
    part = MODEL_PATH.with_name(MODEL_PATH.name + ".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out)
        actual = _sha256(part)
        if actual != MODEL_SHA256:
            raise RuntimeError(f"downloaded {MODEL_PATH.name} has checksum {actual}, "
                               f"expected {MODEL_SHA256} - refusing to use it")
        os.replace(part, MODEL_PATH)
    finally:
        part.unlink(missing_ok=True)


class Hand:
    # 21 landmarks in pixel coordinates. Index 0 is the wrist, which is what
    # ties a hand back to an arm that the pose model has already chained.
    def __init__(self, lm, handedness):
        self.lm = lm
        self.handedness = handedness

    @property
    def wrist(self):
        return self.lm[0]


class HandDetector:
    def __init__(self, max_hands=4, confidence=0.5):
        _ensure_model()
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.start = time.monotonic()
        self.last_stamp = -1

    def detect(self, image):
        # MediaPipe wants RGB and a timestamp that never goes backwards.
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        # Two frames inside the same millisecond would repeat the timestamp,
        # and video mode rejects anything that is not strictly increasing.
        stamp = max(int((time.monotonic() - self.start) * 1000), self.last_stamp + 1)
        self.last_stamp = stamp
        result = self.landmarker.detect_for_video(rgb, stamp)

        height, width = image.shape[:2]
        hands = []
        for marks, handed in zip(result.hand_landmarks, result.handedness):
            points = np.array([[p.x * width, p.y * height] for p in marks])
            # Handedness assumes a mirrored, selfie-style image, so it is not
            # reliable here. Nothing depends on it - hands are tied to people by
            # wrist position, not by which hand MediaPipe thinks it is.
            hands.append(Hand(points, handed[0].category_name))
        return hands

    def draw(self, image, hands, color=(255, 200, 0)):
        for hand in hands:
            for a, b in CONNECTIONS:
                pa = (int(hand.lm[a][0]), int(hand.lm[a][1]))
                pb = (int(hand.lm[b][0]), int(hand.lm[b][1]))
                cv2.line(image, pa, pb, color, 1)
