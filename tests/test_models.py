import numpy as np
import pytest

from rti_router.dataset import build
from rti_router.labels import LABEL_IDS
from rti_router.models import EmbeddingRouter, HybridRouter, TfidfRouter, ZeroShotRouter, detect_language, route


@pytest.mark.parametrize(
    "text,lang",
    [
        ("My PF claim was rejected", "en"),
        ("আমার আধার কার্ডে নামের বানান ভুল আছে।", "bn"),
        ("আমার PAN কার্ড", "bn"),
        ("12345 !!", "unknown"),
        ("", "unknown"),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


@pytest.fixture(scope="module")
def data():
    train, test = build()
    return [r["text"] for r in train], [r["label"] for r in train], [r["text"] for r in test]


def _check_probs(router, texts):
    p = router.predict_proba(texts)
    assert p.shape == (len(texts), len(LABEL_IDS))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert sorted(router.classes_) == sorted(LABEL_IDS)


def test_tfidf_router_learns_seen_topics(data):
    x, y, _ = data
    router = TfidfRouter().fit(x, y)
    _check_probs(router, x[:5])
    assert (router.classes_[router.predict_proba(x).argmax(1)] == np.array(y)).mean() > 0.95


@pytest.mark.parametrize("cls", [EmbeddingRouter, ZeroShotRouter, HybridRouter])
def test_embedding_routers_return_distributions(cls, encoder, data):
    x, y, test = data
    router = cls(encoder).fit(x, y)
    _check_probs(router, test[:7])


def test_hybrid_weight_one_equals_the_classifier(encoder, data):
    x, y, test = data
    hybrid = HybridRouter(encoder, weights={"en": 1.0, "bn": 1.0}).fit(x, y)
    alone = EmbeddingRouter(encoder).fit(x, y)
    order = [list(alone.classes_).index(c) for c in hybrid.classes_]
    assert np.allclose(hybrid.predict_proba(test[:5]), alone.predict_proba(test[:5])[:, order])


def test_hybrid_save_load_roundtrip(tmp_path, encoder, data):
    x, y, test = data
    router = HybridRouter(encoder, weights={"en": 0.7, "bn": 0.5}).fit(x, y)
    router.save(tmp_path / "r.joblib")
    loaded = HybridRouter.load(tmp_path / "r.joblib", encoder=encoder)
    assert loaded.weights == {"en": 0.7, "bn": 0.5}
    assert np.allclose(loaded.predict_proba(test[:5]), router.predict_proba(test[:5]))


def test_route_applies_threshold_and_top_k(encoder, data):
    x, y, _ = data
    router = HybridRouter(encoder).fit(x, y)
    sure, unsure = (
        route(router, ["my income tax refund"], threshold=0.0)[0],
        route(router, ["my income tax refund"], threshold=1.01)[0],
    )
    assert not sure.needs_review and unsure.needs_review
    assert len(sure.alternatives) == 2 and sure.language == "en"
    assert sure.confidence >= sure.alternatives[0]["confidence"]
