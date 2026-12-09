import numpy as np
from PIL import Image

from src.classical import hog_embedding


def test_hog_embedding_is_deterministic_and_normalised():
    image = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8), (64, 1)))
    first = hog_embedding(image)
    second = hog_embedding(image)
    assert np.array_equal(first, second)
    assert np.isclose(np.linalg.norm(first), 1.0)
