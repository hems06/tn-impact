"""
AI Model: MobileNetV2 Feature Extractor + Embedding-based Classifier.

Two classification approaches:
1. Embedding mode (default): Extract features, compare via cosine similarity
2. Fine-tune mode (optional): Retrain classification head
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
from typing import Dict, List, Optional, Tuple

from config import (
    DATA_DIR, EMBEDDINGS_PATH, FEATURE_DIM,
    CONFIDENCE_THRESHOLD, GOOD_LABEL, IMAGE_SIZE,
    NORMALIZE_MEAN, NORMALIZE_STD
)
from preprocess import (
    preprocess_for_inference,
    bytes_to_pil,
    pil_to_numpy,
    apply_clahe,
    get_validation_transforms
)


class FeatureExtractor:
    """
    Uses a pre-trained MobileNetV2 (frozen) to extract 1280-dimensional
    feature vectors from product images.
    """

    def __init__(self):
        # Load MobileNetV2 pretrained on ImageNet
        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

        # Remove the classification head — keep only the feature extractor
        self.model.classifier = nn.Identity()

        # Freeze all parameters (no training needed for embedding mode)
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()
        self.device = torch.device("cpu")  # CPU-only for low-cost hardware
        self.model.to(self.device)

        print("[✓] MobileNetV2 feature extractor loaded (1280-d features)")

    def extract(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Extract feature vector from a preprocessed image tensor.
        Input: tensor of shape [1, 3, 224, 224]
        Output: numpy array of shape [1280]
        """
        with torch.no_grad():
            features = self.model(image_tensor.to(self.device))
        return features.cpu().numpy().flatten()

    def extract_from_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Extract features directly from image bytes."""
        tensor = preprocess_for_inference(image_bytes)
        return self.extract(tensor)


class EmbeddingClassifier:
    """
    Few-shot classifier using cosine similarity on feature embeddings.

    For each category, stores the mean feature vector computed from
    all sample images. Classification finds the nearest category.
    """

    def __init__(self, feature_extractor: FeatureExtractor):
        self.extractor = feature_extractor
        self.class_embeddings: Dict[str, np.ndarray] = {}  # category → mean embedding
        self.class_counts: Dict[str, int] = {}  # category → number of samples
        self._load_embeddings()

    def _load_embeddings(self):
        """Load saved embeddings from disk if available."""
        if os.path.exists(EMBEDDINGS_PATH):
            try:
                with open(EMBEDDINGS_PATH, "r") as f:
                    data = json.load(f)
                for cat, emb_list in data.get("embeddings", {}).items():
                    self.class_embeddings[cat] = np.array(emb_list, dtype=np.float32)
                self.class_counts = data.get("counts", {})
                print(f"[✓] Loaded embeddings for {len(self.class_embeddings)} categories")
            except Exception as e:
                print(f"[!] Could not load embeddings: {e}")

    def _save_embeddings(self):
        """Save embeddings to disk."""
        data = {
            "embeddings": {
                cat: emb.tolist() for cat, emb in self.class_embeddings.items()
            },
            "counts": self.class_counts,
        }
        with open(EMBEDDINGS_PATH, "w") as f:
            json.dump(data, f)
        print(f"[✓] Saved embeddings for {len(self.class_embeddings)} categories")

    def build_index(self) -> Dict[str, int]:
        """
        Scan data/ folders, compute mean embedding per category.
        Returns dict of {category: sample_count}.
        """
        import torchvision.transforms as T

        transform = T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.ToTensor(),
            T.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ])

        self.class_embeddings = {}
        self.class_counts = {}
        results = {}

        # Scan each subdirectory in data/
        if not os.path.exists(DATA_DIR):
            return results

        for category in sorted(os.listdir(DATA_DIR)):
            cat_path = os.path.join(DATA_DIR, category)
            if not os.path.isdir(cat_path):
                continue

            # Collect all image files
            image_files = [
                f for f in os.listdir(cat_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
            ]

            if len(image_files) == 0:
                continue

            # Extract features for each image
            embeddings = []
            for img_file in image_files:
                try:
                    img_path = os.path.join(cat_path, img_file)
                    pil_img = Image.open(img_path).convert("RGB")
                    np_img = np.array(pil_img)
                    np_img = apply_clahe(np_img)
                    pil_img = Image.fromarray(np_img)

                    tensor = transform(pil_img).unsqueeze(0)
                    feat = self.extractor.extract(tensor)
                    embeddings.append(feat)
                except Exception as e:
                    print(f"  [!] Error processing {img_file}: {e}")

            if embeddings:
                # Store mean embedding for this category
                mean_emb = np.mean(embeddings, axis=0)
                # L2 normalize
                norm = np.linalg.norm(mean_emb)
                if norm > 0:
                    mean_emb = mean_emb / norm
                self.class_embeddings[category] = mean_emb
                self.class_counts[category] = len(embeddings)
                results[category] = len(embeddings)
                print(f"  [{category}] {len(embeddings)} images → embedding computed")

        self._save_embeddings()
        return results

    def predict(self, image_bytes: bytes) -> Dict:
        """
        Classify an image using cosine similarity against stored embeddings.

        Returns:
            {
                "status": "PASS" or "FAIL",
                "defect_type": category name or "unknown",
                "confidence": float (0-100),
                "all_scores": {category: score, ...}
            }
        """
        if not self.class_embeddings:
            return {
                "status": "UNKNOWN",
                "defect_type": "no_model",
                "confidence": 0.0,
                "all_scores": {},
                "message": "No embeddings found. Please add sample images and click 'Update Model'."
            }

        # Extract features from input image
        feat = self.extractor.extract_from_bytes(image_bytes)

        # L2 normalize
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm

        # Compute cosine similarity against all categories
        scores = {}
        for cat, cat_emb in self.class_embeddings.items():
            similarity = float(np.dot(feat, cat_emb))
            scores[cat] = round(similarity * 100, 2)  # Convert to percentage

        # Find best match
        best_cat = max(scores, key=scores.get)
        best_score = scores[best_cat]

        # Determine PASS/FAIL
        if best_score < CONFIDENCE_THRESHOLD * 100:
            status = "UNCERTAIN"
            defect_type = "uncertain"
        elif best_cat == GOOD_LABEL:
            status = "PASS"
            defect_type = "none"
        else:
            status = "FAIL"
            defect_type = best_cat

        return {
            "status": status,
            "defect_type": defect_type,
            "confidence": best_score,
            "all_scores": scores,
        }

    def get_categories(self) -> List[str]:
        """Return list of categories that have data folders."""
        cats = []
        if os.path.exists(DATA_DIR):
            for name in sorted(os.listdir(DATA_DIR)):
                if os.path.isdir(os.path.join(DATA_DIR, name)):
                    cats.append(name)
        return cats

    def get_stats(self) -> Dict[str, int]:
        """Return sample count per category from disk."""
        stats = {}
        if os.path.exists(DATA_DIR):
            for name in sorted(os.listdir(DATA_DIR)):
                cat_path = os.path.join(DATA_DIR, name)
                if os.path.isdir(cat_path):
                    count = len([
                        f for f in os.listdir(cat_path)
                        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
                    ])
                    stats[name] = count
        return stats


# ---------------------------------------------------------------------------
# Optional: Fine-tuning classifier head (for when you have 50+ images)
# ---------------------------------------------------------------------------
class FineTuneClassifier(nn.Module):
    """
    Light classification head on top of MobileNetV2 features.
    Use this when you have enough data (50+ images per class).
    """

    def __init__(self, num_classes: int, feature_dim: int = FEATURE_DIM):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(x)
