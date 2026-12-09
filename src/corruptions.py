"""Controlled, synthetic image degradations; they are not real capture shifts."""
from io import BytesIO
from PIL import Image, ImageEnhance, ImageFilter
import hashlib
import numpy as np

LEVELS = (1, 2, 3)

# Definitions are deliberately explicit so results can be reproduced and reported.
SEVERITY_DEFINITIONS = {
    "brightness": (0.75, 0.55, 0.35), "contrast": (0.70, 0.50, 0.30),
    "blur": (1.0, 2.0, 3.0), "noise": (0.02, 0.05, 0.10), "jpeg": (60, 30, 10),
    "rotate": (3, 6, 10), "translate": (0.02, 0.05, 0.08),
}


def corrupt(image, kind, level, rng=None):
    """Apply a deterministic corruption when an RNG is supplied.

    `rng` is used only for noise. Evaluation supplies a stable per-image RNG,
    preventing repeated runs from sampling different noise fields.
    """
    if level not in LEVELS: raise ValueError("level must be 1, 2, or 3")
    rng = rng or np.random.default_rng()
    if kind == "brightness": return ImageEnhance.Brightness(image).enhance(SEVERITY_DEFINITIONS[kind][level-1])
    if kind == "contrast": return ImageEnhance.Contrast(image).enhance(SEVERITY_DEFINITIONS[kind][level-1])
    if kind == "blur": return image.filter(ImageFilter.GaussianBlur(SEVERITY_DEFINITIONS[kind][level-1]))
    if kind == "rotate":
        angle = SEVERITY_DEFINITIONS[kind][level-1] * rng.choice((-1, 1))
        return image.rotate(angle, fillcolor=0)
    if kind == "translate":
        fraction = SEVERITY_DEFINITIONS[kind][level-1]
        dx = round(image.width * fraction) * rng.choice((-1, 1)); dy = round(image.height * fraction) * rng.choice((-1, 1))
        return image.transform(image.size, Image.AFFINE, (1, 0, dx, 0, 1, dy))
    if kind == "jpeg":
        buffer = BytesIO(); image.save(buffer, "JPEG", quality=SEVERITY_DEFINITIONS[kind][level-1]); return Image.open(BytesIO(buffer.getvalue())).copy()
    if kind == "noise":
        arr = np.asarray(image).astype(np.float32); arr += rng.normal(0, SEVERITY_DEFINITIONS[kind][level-1] * 255, arr.shape)
        return Image.fromarray(np.uint8(np.clip(arr, 0, 255)))
    raise ValueError(f"Unknown corruption: {kind}")


def corrupt_for_image(image, image_id, kind, level, base_seed=2026):
    """Apply a stable per-image corruption independent of loader order."""
    token = f"{base_seed}|{image_id}|{kind}|{level}".encode()
    seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
    return corrupt(image, kind, level, np.random.default_rng(seed))
