"""
Image preprocessing utilities for the Defect Detection System.
Handles: decoding, resizing, normalization, lighting correction, augmentation.
"""
import io
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as T
import torch

from config import IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD


def apply_clahe(image_np: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to improve robustness under variable workshop lighting.
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE to the L (lightness) channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)

    # Merge channels back
    lab = cv2.merge([l_channel, a_channel, b_channel])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return result


def bytes_to_pil(image_bytes: bytes) -> Image.Image:
    """Convert raw image bytes to a PIL Image (RGB)."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to numpy array (RGB, uint8)."""
    return np.array(image)


def preprocess_for_inference(image_bytes: bytes) -> torch.Tensor:
    """
    Full preprocessing pipeline for inference:
    1. Decode bytes → PIL
    2. Convert to numpy → apply CLAHE
    3. Resize to IMAGE_SIZE × IMAGE_SIZE
    4. Normalize with ImageNet stats
    5. Return tensor with batch dimension [1, 3, 224, 224]
    """
    # Decode
    pil_image = bytes_to_pil(image_bytes)
    np_image = pil_to_numpy(pil_image)

    # Apply lighting correction
    np_image = apply_clahe(np_image)

    # Convert back to PIL for torchvision transforms
    pil_image = Image.fromarray(np_image)

    # Transform pipeline
    transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    tensor = transform(pil_image)
    return tensor.unsqueeze(0)  # Add batch dimension


def get_training_transforms() -> T.Compose:
    """
    Augmentation transforms for training / building embeddings.
    Includes random rotation, color jitter, horizontal flip for robustness.
    """
    return T.Compose([
        T.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),  # Slightly larger for random crop
        T.RandomCrop((IMAGE_SIZE, IMAGE_SIZE)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


def get_validation_transforms() -> T.Compose:
    """Simple transforms for validation (no augmentation)."""
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


def preprocess_for_display(image_bytes: bytes, max_size: int = 640) -> np.ndarray:
    """
    Preprocess image for display/visualization purposes.
    Returns BGR numpy array suitable for cv2.imshow or encoding.
    """
    pil_image = bytes_to_pil(image_bytes)
    np_image = pil_to_numpy(pil_image)

    # Resize maintaining aspect ratio
    h, w = np_image.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        np_image = cv2.resize(np_image, (new_w, new_h))

    return cv2.cvtColor(np_image, cv2.COLOR_RGB2BGR)
