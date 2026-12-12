from pathlib import Path

# Everything the sentry reads or writes lives inside the project folder, so it
# behaves the same whichever directory it is started from. This file is in
# sentry/, one level below the project folder.
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
FACES_DIR = PROJECT_DIR / "faces"
