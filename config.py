"""
FreshVision AI - Central Configuration
All paths, hyperparameters, supported classes, and Flask settings live here.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Base directories
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
MODEL_DIR: Path = BASE_DIR / "model"
DATASET_DIR: Path = BASE_DIR / "dataset"
TRAIN_DIR: Path = DATASET_DIR / "train"
VALIDATION_DIR: Path = DATASET_DIR / "validation"
TEST_DIR: Path = DATASET_DIR / "test"

UPLOADS_DIR: Path = BASE_DIR / "uploads"
GRADCAM_DIR: Path = UPLOADS_DIR / "gradcam"

STATIC_DIR: Path = BASE_DIR / "static"
TEMPLATES_DIR: Path = BASE_DIR / "templates"

OUTPUTS_DIR: Path = BASE_DIR / "outputs"
GRAPHS_DIR: Path = OUTPUTS_DIR / "graphs"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"

# Ensure runtime directories exist
for _dir in (
    MODEL_DIR,
    TRAIN_DIR,
    VALIDATION_DIR,
    TEST_DIR,
    UPLOADS_DIR,
    GRADCAM_DIR,
    OUTPUTS_DIR,
    GRAPHS_DIR,
    REPORTS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------------
MODEL_FILENAME: str = "freshvision_efficientnetb0.keras"
MODEL_PATH: Path = Path(os.environ.get("FRESHVISION_MODEL_PATH", str(MODEL_DIR / MODEL_FILENAME)))
CLASS_NAMES_PATH: Path = MODEL_DIR / "class_names.json"
TRAINING_HISTORY_PATH: Path = MODEL_DIR / "training_history.json"
MODEL_METADATA_PATH: Path = MODEL_DIR / "model_metadata.json"
EVALUATION_METRICS_PATH: Path = OUTPUTS_DIR / "evaluation_metrics.json"

# ---------------------------------------------------------------------------
# SQLite database
# ---------------------------------------------------------------------------
DATABASE_PATH: Path = Path(os.environ.get("FRESHVISION_DB_PATH", str(BASE_DIR / "freshvision.db")))

# ---------------------------------------------------------------------------
# Image & model hyperparameters (EfficientNet-B0 standard)
# ---------------------------------------------------------------------------
IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGE_CHANNELS: int = 3
INPUT_SHAPE: tuple[int, int, int] = (*IMAGE_SIZE, IMAGE_CHANNELS)

# Default two-stage transfer learning hyperparameters
BATCH_SIZE: int = int(os.environ.get("FRESHVISION_BATCH_SIZE", "32"))
STAGE1_EPOCHS: int = int(os.environ.get("FRESHVISION_STAGE1_EPOCHS", "15"))
STAGE2_EPOCHS: int = int(os.environ.get("FRESHVISION_STAGE2_EPOCHS", "15"))
STAGE1_LEARNING_RATE: float = 1e-3
STAGE2_LEARNING_RATE: float = 5e-5
UNFREEZE_LAYERS: int = 35
DROPOUT_RATE_1: float = 0.35
DROPOUT_RATE_2: float = 0.25
RANDOM_SEED: int = 42

# Dataset split ratios when auto-splitting raw folders
SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)  # train, val, test

# Expected reference taxonomy (20 classes: 5 fruits + 5 vegetables × Fresh/Rotten)
# Actual classes used during training/inference are always read dynamically from
# the dataset directories and saved to model/class_names.json.
REFERENCE_CLASSES: list[str] = [
    "fresh_apple",
    "fresh_banana",
    "fresh_bell_pepper",
    "fresh_carrot",
    "fresh_cucumber",
    "fresh_mango",
    "fresh_orange",
    "fresh_potato",
    "fresh_strawberry",
    "fresh_tomato",
    "rotten_apple",
    "rotten_banana",
    "rotten_bell_pepper",
    "rotten_carrot",
    "rotten_cucumber",
    "rotten_mango",
    "rotten_orange",
    "rotten_potato",
    "rotten_strawberry",
    "rotten_tomato",
]

# Preferred Grad-CAM convolutional layer names for EfficientNet-B0
GRADCAM_LAYER_CANDIDATES: tuple[str, ...] = (
    "top_activation",
    "top_conv",
    "block7a_project_conv",
)

# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"jpg", "jpeg", "png"})
MAX_CONTENT_LENGTH: int = 10 * 1024 * 1024  # 10 MB max upload size
MIN_IMAGE_DIMENSION: int = 32  # pixels
MAX_IMAGE_DIMENSION: int = 8000  # pixels

# ---------------------------------------------------------------------------
# Flask configuration
# ---------------------------------------------------------------------------
APP_NAME: str = "FreshVision AI"
APP_TAGLINE: str = "Intelligent Food Freshness Detection & Quality Inspection System"
APP_VERSION: str = "1.0.0"
SECRET_KEY: str = os.environ.get("FRESHVISION_SECRET_KEY", "freshvision-ai-dev-secret-change-in-prod")
HOST: str = os.environ.get("FRESHVISION_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("FRESHVISION_PORT", "5000"))
DEBUG: bool = os.environ.get("FRESHVISION_DEBUG", "false").lower() == "true"

# Food safety disclaimer shown in UI and PDF reports
SAFETY_DISCLAIMER: str = (
    "Image-based AI predictions are visual estimates only and do NOT guarantee food safety, "
    "edibility, or freedom from pathogens, spoilage toxins, or internal decay. Always inspect "
    "produce using smell, touch, and established food-safety guidelines before consumption."
)
