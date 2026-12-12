"""Synthetic people, hands and a clock for the tests.

Nothing here touches a camera or a model: the logic under test only ever sees
keypoint coordinates, so hand-placed coordinates exercise it exactly.
Image coordinates throughout: x grows to the right, y grows downwards, and a
person facing the camera has their own left on the right of the frame.
"""

from types import SimpleNamespace

import numpy as np

from sentry.skeleton import (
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

# Someone standing square to the camera with their arms hanging down.
# Shoulder width is 120 px and the body midline is at x=320.
STANDING = {
    NOSE: (320, 100), L_EYE: (330, 90), R_EYE: (310, 90),
    L_SHOULDER: (380, 200), R_SHOULDER: (260, 200),
    L_ELBOW: (400, 280), R_ELBOW: (240, 280),
    L_WRIST: (410, 360), R_WRIST: (230, 360),
}

# The face box the face model would report for STANDING.
FACE_BOX = np.array([290.0, 60.0, 350.0, 130.0])
FACE_WIDTH = 60.0


def make_person(points=None, drop=(), box=(200, 50, 450, 450), **moved):
    """A Person whose listed keypoints are confidently visible.

    points: {keypoint index: (x, y)}, defaults to STANDING.
    drop:   keypoint indices to hide (score 0), as if the model lost them.
    moved:  keypoint overrides by name, e.g. L_WRIST=(400, 50).
    """
    points = dict(STANDING if points is None else points)
    names = {"NOSE": NOSE, "L_EYE": L_EYE, "R_EYE": R_EYE,
             "L_SHOULDER": L_SHOULDER, "R_SHOULDER": R_SHOULDER,
             "L_ELBOW": L_ELBOW, "R_ELBOW": R_ELBOW,
             "L_WRIST": L_WRIST, "R_WRIST": R_WRIST}
    for name, xy in moved.items():
        points[names[name]] = xy

    kp = np.zeros((17, 2), dtype=np.float32)
    score = np.zeros(17, dtype=np.float32)
    for idx, xy in points.items():
        if idx in drop:
            continue
        kp[idx] = xy
        score[idx] = 1.0
    return Person(np.array(box, dtype=np.float32), kp, score)


def make_hand(wrist):
    """A detected hand, as far as the binder cares: only its wrist point."""
    return SimpleNamespace(wrist=np.array(wrist, dtype=np.float32))


def landmarks(points):
    """A hand object carrying 21 MediaPipe landmarks."""
    lm = np.array(points, dtype=np.float32)
    assert lm.shape == (21, 2)
    return SimpleNamespace(lm=lm, wrist=lm[0])


# MediaPipe hand landmarks: wrist, then four points per digit from the palm out
# (thumb, index, middle, ring, pinky). Upright hand, palm to the camera.
_WRIST = [(100, 200)]
_THUMB_OUT = [(80, 185), (65, 170), (55, 160), (45, 150)]
_THUMB_IN = [(80, 185), (70, 170), (80, 160), (90, 165)]


def _finger(x, up):
    # Base knuckle at y=140; a straight finger carries on upwards, a curled
    # one folds its tip back towards the palm.
    if up:
        return [(x, 140), (x, 110), (x, 90), (x, 72)]
    return [(x, 140), (x, 115), (x + 5, 135), (x + 7, 150)]


def upright_hand(thumb, index, middle, ring, pinky):
    """An upright hand with each digit straight (True) or folded (False)."""
    points = (_WRIST + (_THUMB_OUT if thumb else _THUMB_IN)
              + _finger(85, index) + _finger(100, middle)
              + _finger(115, ring) + _finger(128, pinky))
    return landmarks(points)


# Thumbs up: hand turned sideways, four fingers curled across the palm and the
# thumb pointing straight up above them.
_THUMBS_UP = [
    (100, 200),
    (115, 185), (120, 165), (122, 140), (124, 115),
    (130, 170), (150, 170), (145, 180), (135, 182),
    (135, 180), (155, 180), (150, 190), (140, 192),
    (135, 190), (155, 190), (150, 200), (140, 202),
    (130, 200), (150, 200), (145, 210), (135, 212),
]


def thumbs_up_hand():
    return landmarks(_THUMBS_UP)


def thumbs_down_hand():
    # The same hand flipped upside down about the wrist.
    return landmarks([(x, 400 - y) for x, y in _THUMBS_UP])


class FakeClock:
    """Stands in for time.monotonic so timeouts can be stepped through."""

    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds
