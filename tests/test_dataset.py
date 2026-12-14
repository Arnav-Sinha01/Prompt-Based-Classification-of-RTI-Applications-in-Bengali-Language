"""The split is the evaluation: these tests make sure it can't silently leak."""

import json
from collections import Counter

from rti_router.dataset import DATA, TEMPLATES, augment, build, label_leakage_rate, read_jsonl, validation_split
from rti_router.labels import AUTHORITIES, LABEL_IDS


def test_sizes_and_balance():
    train, test = build()
    assert len(train) == 1440 and len(test) == 160
    assert set(Counter(r["label"] for r in train).values()) == {72}
    assert set(Counter(r["label"] for r in test).values()) == {8}


def test_test_shares_no_template_or_topic_with_train():
    train, test = build()
    train_topics = {r["topic"] for r in train}
    for row in test:
        assert row["text"] not in {r["text"] for r in train}
        assert not any(topic in row["text"] for topic in train_topics)
    held_out_templates = TEMPLATES[12:]
    assert all(any(t.split("{topic}")[0] in row["text"] for t in held_out_templates) for row in test)


def test_split_is_deterministic():
    assert build()[1] == build()[1]


def test_queries_never_contain_the_authority_name():
    train, test = build()
    names = {a.id: a.name for a in AUTHORITIES}
    assert label_leakage_rate([(r["text"], names[r["label"]]) for r in train + test]) == 0.0


def test_validation_split_is_disjoint_from_fit_set():
    fit, val = validation_split(build()[0])
    fit_topics, fit_templates = {r["topic"] for r in fit}, {r["template"] for r in fit}
    assert len(val) == 60
    assert all(r["topic"] not in fit_topics and r["template"] not in fit_templates for r in val)


def test_augment_adds_topics_and_descriptions():
    fit, _ = validation_split(build()[0])
    extra = augment(fit)[len(fit) :]
    assert len(extra) == len({(r["topic"], r["label"]) for r in fit}) + len(AUTHORITIES)


def test_handwritten_sets_cover_every_authority():
    for name, per_label in [("test_handwritten_en.jsonl", 2), ("test_handwritten_bn.jsonl", 3), ("val_handwritten_bn.jsonl", 1)]:
        rows = read_jsonl(DATA / name)
        counts = Counter(r["label"] for r in rows)
        assert set(counts) == set(LABEL_IDS) and set(counts.values()) == {per_label}, name


def test_bengali_validation_and_test_sets_do_not_overlap():
    val = {r["text"] for r in read_jsonl(DATA / "val_handwritten_bn.jsonl")}
    test = {r["text"] for r in read_jsonl(DATA / "test_handwritten_bn.jsonl")}
    assert not val & test


def test_v1_leakage_is_measured():
    import csv

    with (DATA / "v1_synthetic_rti_data.csv").open(encoding="utf-8") as fh:
        rows = [(r["query_text"], r["ministry_label"]) for r in csv.DictReader(fh)]
    assert label_leakage_rate(rows) > 0.9


def test_jsonl_is_valid_utf8():
    for path in DATA.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            json.loads(line)
