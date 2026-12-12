from pathlib import Path

# Everything the sentry reads or writes lives inside the project folder, so it
# behaves the same whichever directory it is started from.
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
FACES_DIR = PROJECT_DIR / "faces"
