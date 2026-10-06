from pathlib import Path


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ============================================================
# DATA DIRECTORIES
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"


# ============================================================
# MODEL DIRECTORY
# ============================================================

MODEL_DIR = PROJECT_ROOT / "models"


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR = PROJECT_ROOT / "outputs"

SPECTROGRAM_DIR = OUTPUT_DIR / "spectrograms"
PLOTS_DIR = OUTPUT_DIR / "plots"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
GRADCAM_DIR = OUTPUT_DIR / "gradcam"


# ============================================================
# APPLICATION DIRECTORY
# ============================================================

APP_DIR = PROJECT_ROOT / "app"


# ============================================================
# PROJECT PARAMETERS
# ============================================================

NUM_CLASSES = 20

SAMPLE_RATE = 22050

SEGMENT_DURATION = 5

IMAGE_SIZE = (224, 224)
