"""What a detected skeleton is, independent of the model that found it.

Only numpy-level data lives here, so the chain checks and the arm poses can
be used and tested without loading the pose model.
"""

# COCO-17 keypoint indices. We only care about the head and the arm chain.
NOSE = 0
L_EYE, R_EYE = 1, 2
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10

# shoulder -> elbow -> wrist, per side. This is the "chain": a wrist is only
# trusted when the model attached it to a specific person's skeleton.
ARMS = {"left": (L_SHOULDER, L_ELBOW, L_WRIST),
        "right": (R_SHOULDER, R_ELBOW, R_WRIST)}


class Person:
    # One detected skeleton. kp is (17, 2) pixel coords, kp_score is (17,).
    def __init__(self, box, kp, kp_score, min_score=0.5):
        self.box = box
        self.kp = kp
        self.kp_score = kp_score
        self.min_score = min_score

    def point(self, idx):
        # None means "the model is not confident this joint is visible".
        if self.kp_score[idx] < self.min_score:
            return None
        return self.kp[idx]

    def head(self):
        # Nose is the most stable head point, eyes are the fallback when the
        # head is turned far enough that the nose drops below threshold.
        for idx in (NOSE, L_EYE, R_EYE):
            p = self.point(idx)
            if p is not None:
                return p
        return None

    def wrists(self):
        # Only wrists whose whole arm chain is visible count. A bare wrist with
        # no shoulder/elbow behind it is exactly the case we do not trust.
        found = {}
        for side, (shoulder, elbow, wrist) in ARMS.items():
            if all(self.point(i) is not None for i in (shoulder, elbow, wrist)):
                found[side] = self.kp[wrist]
        return found

    def loose_wrists(self):
        # Visible wrists regardless of the chain, used to spot arms that are
        # reaching in without the body being properly resolved.
        return {side: self.kp[w] for side, (_, _, w) in ARMS.items()
                if self.point(w) is not None}
