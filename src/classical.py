"""A deterministic HOG cosine-similarity anchor for the HandTrust MSc study.

This is deliberately a small, transparent baseline rather than a competitive
hand-crafted method. It is useful as a sanity anchor beside the neural models
and has no fitted parameters or training split.
"""
from pathlib import Path

import numpy as np
from PIL import Image


def hog_embedding(image, size=128, cell_size=8, bins=9):
    """Return an L2-normalised unsigned-gradient HOG descriptor."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    a = np.asarray(image.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gy, gx = np.gradient(a)
    magnitude = np.hypot(gx, gy)
    angle = (np.arctan2(gy, gx) % np.pi) * bins / np.pi
    lower = np.floor(angle).astype(int) % bins
    upper = (lower + 1) % bins
    upper_weight = angle - np.floor(angle)
    lower_weight = 1.0 - upper_weight
    cells = size // cell_size
    histograms = np.zeros((cells, cells, bins), dtype=np.float32)
    for row in range(cells):
        for col in range(cells):
            block = np.s_[row * cell_size:(row + 1) * cell_size, col * cell_size:(col + 1) * cell_size]
            histograms[row, col] += np.bincount(lower[block].ravel(), weights=(magnitude[block] * lower_weight[block]).ravel(), minlength=bins)
            histograms[row, col] += np.bincount(upper[block].ravel(), weights=(magnitude[block] * upper_weight[block]).ravel(), minlength=bins)
    vectors = []
    for row in range(cells - 1):
        for col in range(cells - 1):
            vector = histograms[row:row + 2, col:col + 2].ravel()
            vector = vector / (np.linalg.norm(vector) + 1e-12)
            vector = np.minimum(vector, 0.2)
            vectors.append(vector / (np.linalg.norm(vector) + 1e-12))
    descriptor = np.concatenate(vectors).astype(np.float32)
    return descriptor / (np.linalg.norm(descriptor) + 1e-12)


def embed_paths(root, image_ids, corruption=None, level=None, seed=2026):
    """Embed IDs relative to ``root``; optional corruption is query-side."""
    root = Path(root)
    if corruption is not None:
        try:
            from .corruptions import corrupt_for_image
        except ImportError:
            from corruptions import corrupt_for_image
    result = {}
    for image_id in sorted(set(image_ids)):
        image = Image.open(root / image_id).convert("RGB")
        if corruption is not None:
            image = corrupt_for_image(image, image_id, corruption, level, seed)
        result[image_id] = hog_embedding(image)
    return result
