import hashlib
import re

import numpy as np
import pytest


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder: lets every router run in CI without downloading a model."""

    name = "fake-hash-encoder"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.calls = 0

    def encode(self, texts, kind="query"):
        self.calls += 1
        out = np.zeros((len(texts), self.dim))
        for i, text in enumerate(texts):
            for tok in re.findall(r"\w+", text.lower()):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def encoder():
    return FakeEncoder()
