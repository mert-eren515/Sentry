from sentry import gpu

gpu.enable()

import cv2
import numpy as np

from sentry.face_detector import FaceDetector
from sentry.recognizer import face_file, name_problem

WINDOW = "Save Face"


def main():
    # Everything that can go wrong with the name is checked before the camera
    # and the model start, so a bad name never costs a capture session.
    name = input("Name: ").strip()
    problem = name_problem(name)
    if problem:
        raise SystemExit(f"ERROR: {problem}")

    path = face_file(name)
    if path.exists():
        answer = input(f"'{name}' is already enrolled. Overwrite? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Cancelled, nothing was changed.")
            return

    detector = FaceDetector()
    video = cv2.VideoCapture(0)
    if not video.isOpened():
        video.release()
        raise SystemExit("ERROR: could not open the camera (device 0)")

    embeddings = []
    print("SPACE = Save, Q or ESC = Exit")

    try:
        while True:
            ret, image = video.read()
            if not ret:
                print("ERROR: the camera stopped delivering frames")
                break

            faces = detector.detect(image)
            detector.draw(image, faces)

            cv2.putText(image, f"{len(embeddings)} saved faces", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow(WINDOW, image)

            # Masked as in main.py, and likewise Escape or closing the window
            # with its X button finishes too.
            k = cv2.waitKey(1) & 0xFF
            if k == ord(' '):
                if len(faces) == 1: # If there is 1 face in the frame
                    embeddings.append(faces[0].normed_embedding) # Add the face to embeddings as a 512 vector
                    print(f"Saved ({len(embeddings)})")
                else:
                    print(f"There are {len(faces)} faces, there must be 1 face")
            elif k in (ord('q'), 27):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        video.release()
        cv2.destroyAllWindows()

    if embeddings:
        path.parent.mkdir(exist_ok=True)
        np.save(path, np.array(embeddings))
        print(f"{len(embeddings)} vector saved")


if __name__ == "__main__":
    main()
