from pathlib import Path

import numpy as np

from sentry.paths import FACES_DIR

# Voter used to live here; it is re-exported so existing imports work.
from sentry.voting import Voter

__all__ = ["Recognizer", "Voter", "face_file", "name_problem"]

# An enrolled name becomes a file name in faces/ and comes back from it as the
# identity, so it has to be something every file system will store unchanged.
MAX_NAME = 64
_FORBIDDEN = set('<>:"/\\|?*')
_RESERVED = {"CON", "PRN", "AUX", "NUL",
             *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def name_problem(name):
    """Why `name` cannot be enrolled, or None when it can."""
    if not name:
        return "the name is empty"
    if len(name) > MAX_NAME:
        return f"the name is longer than {MAX_NAME} characters"
    bad = sorted({c for c in name if c in _FORBIDDEN or ord(c) < 32})
    if bad:
        shown = " ".join(c if c.isprintable() else repr(c) for c in bad)
        return f"the name cannot contain {shown}"
    if name != name.strip() or name.endswith("."):
        return "the name cannot start or end with a space, or end with a dot"
    if name.split(".")[0].upper() in _RESERVED:
        return f"'{name}' is a reserved name on Windows"
    return None


def face_file(name):
    return FACES_DIR / f"{name}.npy"


class Recognizer:
    def __init__(self, folder=FACES_DIR, threshold=0.38):
        self.threshold = threshold
        self.names = []
        self.embeddings = []

        for file in Path(folder).glob("*.npy"):
            vectors = np.load(file)
            for v in vectors:
                self.embeddings.append(v)
                self.names.append(file.stem)

        self.embeddings = np.array(self.embeddings)
        print(f"{len(set(self.names))} person, {len(self.names)} vector")

    def identify(self, face):
        if len(self.embeddings) == 0:
            return None, 0.0

        scores = self.embeddings @ face.normed_embedding
        best = scores.argmax()

        if scores[best] > self.threshold:
            return self.names[best], scores[best]
        return None, scores[best]
