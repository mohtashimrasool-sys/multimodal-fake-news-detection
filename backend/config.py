"""Central configuration. Every other module imports its settings from here."""
import os
from pathlib import Path
from typing import Dict

import torch

BASE_DIR = Path(__file__).resolve().parent
ACTIVE = BASE_DIR / "active_model.txt"
VARIANT = os.getenv("FND_MODEL", ACTIVE.read_text().strip() if ACTIVE.exists() else "original")

if VARIANT == 'phase2':  # Allow existing launch configurations.
    VARIANT = 'clip_ensemble'

# ---- Model package ----
MODEL_DIR = BASE_DIR / "models" / "final_fyp_model"
CHECKPOINT_PATH = MODEL_DIR / "gated_best.pt"
LABELS_PATH = MODEL_DIR / "labels.json"
MODEL_INFO_PATH = MODEL_DIR / "model_info.json"
TOKENIZER_DIR = MODEL_DIR / "tokenizer"

# ---- Device: GPU if available, otherwise CPU ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Classes (must match training exactly) ----
CLASS_NAMES: Dict[int, str] = {
    0: "True",
    1: "Satire/Parody",
    2: "Misleading Content",
    3: "Imposter Content",
    4: "False Connection",
    5: "Manipulated Content",
}
NUM_CLASSES = len(CLASS_NAMES)

# Index by raw Fakeddit ID to get the stable API class ID.
# External news heads already use API order.
FAKEDDIT_TO_APP = (0, 1, 4, 3, 5, 2)
APP_TO_FAKEDDIT = tuple(FAKEDDIT_TO_APP.index(i) for i in range(NUM_CLASSES))


def fakeddit_logits_to_app(logits):
    return logits[:, APP_TO_FAKEDDIT]

# ---- Architecture (must match training) ----
ARCHITECTURE_NAME = "CLIP cross-attention + DistilBERT/ResNet50" if VARIANT == "clip_ensemble" else "DistilBERT + ResNet50 + Gated Multimodal Fusion"
TEXT_DIM = 768       # DistilBERT hidden size
IMAGE_DIM = 2048     # ResNet50 pooled feature size
PROJ_DIM = 512       # projection size used by the gated fusion
DROPOUT = 0.3

# ---- Preprocessing (same as the evaluation transform used in training) ----
MAX_TEXT_LENGTH = 64
IMAGE_RESIZE = 256
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---- Input validation ----
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}   # checked on the real file content
MAX_IMAGE_BYTES = 10 * 1024 * 1024                # 10 MB
MAX_TEXT_CHARS = 2000

# ---- API ----
API_TITLE = "Fake News Detection API"
API_DESCRIPTION = "Text + image fake news classification (Fakeddit, 6 classes)."
API_VERSION = "1.0.0"
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500,"
        "http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if o.strip()
]
