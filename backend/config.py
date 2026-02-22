"""
Configuration constants for the Defect Detection System.
"""
import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "embeddings.json")

# Image preprocessing
IMAGE_SIZE = 224  # MobileNetV2 input size
NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet means
NORMALIZE_STD = [0.229, 0.224, 0.225]   # ImageNet stds

# Model settings
FEATURE_DIM = 1280  # MobileNetV2 feature dimension
CONFIDENCE_THRESHOLD = 0.55  # Below this → "uncertain"
GOOD_LABEL = "good"  # Label for non-defective products

# Default defect categories
DEFAULT_CATEGORIES = [
    "good",
    "scratch",
    "crack",
    "color_defect",
    "missing_part",
]

# Training settings (for fine-tuning mode)
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
TRAIN_SPLIT = 0.8

# Server settings
HOST = "0.0.0.0"
PORT = 8000

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
for cat in DEFAULT_CATEGORIES:
    os.makedirs(os.path.join(DATA_DIR, cat), exist_ok=True)
