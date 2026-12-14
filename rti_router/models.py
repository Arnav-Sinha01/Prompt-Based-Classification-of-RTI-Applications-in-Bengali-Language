"""Three ways to route an RTI query, behind one interface (`fit` / `predict_proba` / `classes_`).

* TfidfRouter      word + character n-grams -> logistic regression. Fast, strong on seen vocabulary, blind across scripts.
* EmbeddingRouter  multilingual sentence embeddings (multilingual-e5-small) -> logistic regression.
                   Trained on English only; Bengali works through the shared embedding space.
* ZeroShotRouter   no training data: cosine similarity between the query and each authority's description.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from .labels import AUTHORITIES

DEFAULT_ENCODER = "intfloat/multilingual-e5-small"
_BENGALI = re.compile(r"[ঀ-৿]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """'bn' if Bengali script dominates the letters, 'en' if Latin does, else 'unknown'."""
    bn, en = len(_BENGALI.findall(text)), len(_LATIN.findall(text))
    if bn == en == 0:
        return "unknown"
    return "bn" if bn >= en else "en"


class Encoder(Protocol):
    name: str

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray:
        """Return L2-normalised embeddings, one row per text."""
        ...


class E5Encoder:
    """multilingual-e5 sentence encoder, loaded on first use (about 470 MB, cached by Hugging Face)."""

    def __init__(self, name: str = DEFAULT_ENCODER, device: str = "cpu") -> None:
        self.name, self.device, self._model = name, device, None
        self._cache: dict[str, np.ndarray] = {}

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device=self.device)
        return self._model

    def encode(self, texts: list[str], kind: str = "query") -> np.ndarray:
        # e5 models are trained with these prefixes; leaving them out costs accuracy.
        prefixed = [f"{kind}: {t}" for t in texts]
        missing = list(dict.fromkeys(p for p in prefixed if p not in self._cache))
        if missing:
            vecs = self._load().encode(missing, batch_size=32, normalize_embeddings=True)
            self._cache.update(zip(missing, np.asarray(vecs), strict=True))
        return np.stack([self._cache[p] for p in prefixed])


class TfidfRouter:
    name = "tfidf_logreg"

    def __init__(self) -> None:
        features = make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
        )
        self.pipe = make_pipeline(features, LogisticRegression(C=10, max_iter=3000))

    def fit(self, texts: list[str], labels: list[str]) -> TfidfRouter:
        self.pipe.fit(texts, labels)
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.pipe.classes_

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict_proba(texts)


class EmbeddingRouter:
    name = "e5_logreg"

    def __init__(self, encoder: Encoder, C: float = 4.0) -> None:
        self.encoder = encoder
        self.clf = LogisticRegression(C=C, max_iter=3000)

    def fit(self, texts: list[str], labels: list[str]) -> EmbeddingRouter:
        self.clf.fit(self.encoder.encode(texts), labels)
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.clf.classes_

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self.encoder.encode(texts))

    # The classifier head is tiny (20 x 384 weights); the encoder is downloaded by name.
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"encoder": self.encoder.name, "clf": self.clf}, path)

    @classmethod
    def load(cls, path: Path, encoder: Encoder | None = None) -> EmbeddingRouter:
        blob = joblib.load(path)
        router = cls(encoder or E5Encoder(blob["encoder"]))
        router.clf = blob["clf"]
        return router


class ZeroShotRouter:
    name = "e5_zero_shot"

    def __init__(self, encoder: Encoder, temperature: float = 0.02) -> None:
        self.encoder, self.temperature = encoder, temperature
        self.classes_ = np.array([a.id for a in AUTHORITIES])
        self._label_vecs: np.ndarray | None = None

    def fit(self, texts: list[str] | None = None, labels: list[str] | None = None) -> ZeroShotRouter:
        docs = [f"{a.name}. {a.description}" for a in AUTHORITIES]
        self._label_vecs = self.encoder.encode(docs, kind="passage")
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self._label_vecs is None:
            self.fit()
        sims = self.encoder.encode(texts) @ self._label_vecs.T
        z = np.exp((sims - sims.max(axis=1, keepdims=True)) / self.temperature)
        return z / z.sum(axis=1, keepdims=True)


class HybridRouter:
    """Weighted blend of the trained classifier and the zero-shot prior.

    The classifier knows the topics it was trained on; the zero-shot prior knows each authority's remit in general.
    Blending helps exactly where one of them is unsure. The weight is chosen on the validation split.
    """

    name = "e5_hybrid"

    def __init__(self, encoder: Encoder, weights: dict[str, float] | None = None, C: float = 4.0) -> None:
        # Blend weight of the trained classifier, per detected language (1.0 = classifier only).
        self.weights = {"en": 0.5, "bn": 0.5, **(weights or {})}
        self.trained = EmbeddingRouter(encoder, C=C)
        self.prior = ZeroShotRouter(encoder)
        self.classes_ = np.array(sorted(a.id for a in AUTHORITIES))

    def fit(self, texts: list[str], labels: list[str]) -> HybridRouter:
        self.trained.fit(texts, labels)
        self.prior.fit()
        return self

    def _aligned(self, router, texts: list[str]) -> np.ndarray:
        probs = router.predict_proba(texts)
        order = [list(router.classes_).index(c) for c in self.classes_]
        return probs[:, order]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        w = np.array([self.weights.get(detect_language(t), self.weights["en"]) for t in texts])[:, None]
        return w * self._aligned(self.trained, texts) + (1 - w) * self._aligned(self.prior, texts)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "encoder": self.trained.encoder.name,
                "clf": self.trained.clf,
                "weights": self.weights,
                "temperature": self.prior.temperature,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, encoder: Encoder | None = None) -> HybridRouter:
        blob = joblib.load(path)
        router = cls(encoder or E5Encoder(blob["encoder"]), weights=blob["weights"])
        router.trained.clf = blob["clf"]
        router.prior.temperature = blob["temperature"]
        router.prior.fit()
        return router


@dataclass
class Routing:
    label: str
    authority: str
    confidence: float
    language: str
    needs_review: bool
    alternatives: list[dict] = field(default_factory=list)


def route(router, texts: list[str], threshold: float, k: int = 3) -> list[Routing]:
    """Top-k routing with a confidence gate: low-confidence queries go to a human instead of the wrong office."""
    from .labels import BY_ID

    probs = router.predict_proba(texts)
    out = []
    for text, p in zip(texts, probs, strict=True):
        order = np.argsort(-p)[:k]
        best = router.classes_[order[0]]
        out.append(
            Routing(
                label=str(best),
                authority=BY_ID[str(best)].name,
                confidence=round(float(p[order[0]]), 4),
                language=detect_language(text),
                needs_review=bool(p[order[0]] < threshold),
                alternatives=[
                    {
                        "label": str(router.classes_[i]),
                        "authority": BY_ID[str(router.classes_[i])].name,
                        "confidence": round(float(p[i]), 4),
                    }
                    for i in order[1:]
                ],
            )
        )
    return out
