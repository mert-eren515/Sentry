import cv2
from insightface.app import FaceAnalysis

from sentry.paths import PROJECT_DIR


class FaceDetector:
    def __init__(self):
        # insightface keeps its models under <root>/models, which is the same
        # models folder the pose and hand models use.
        self.app = FaceAnalysis(name='buffalo_l', root=PROJECT_DIR, allowed_modules=['detection', 'recognition'], providers=['CUDAExecutionProvider'])
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    def detect(self, image):
        return self.app.get(image)

    # enroll.py uses this method, not main.py
    def draw(self, image, faces):
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
