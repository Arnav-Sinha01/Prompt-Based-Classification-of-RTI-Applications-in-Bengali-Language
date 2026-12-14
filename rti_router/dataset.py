"""Build the train / test splits for the RTI router, so that no test query shares a template or topic with training.

    python -m rti_router.dataset            # writes data/train.jsonl and data/test_heldout.jsonl

Two splits, not one, because a random split of template-generated text only measures memorisation:

* train:         12 templates x 6 topics per authority (1,440 queries)
* test_heldout:  4 *other* templates x 2 *other* topics per authority (160 queries). Every phrase is unseen.

Hand-written test sets (`data/test_handwritten_en.jsonl`, `data/test_handwritten_bn.jsonl`) are kept as
data files and are never generated.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable
from pathlib import Path

from .labels import AUTHORITIES

DATA = Path(__file__).resolve().parent.parent / "data"

TEMPLATES: tuple[str, ...] = (
    "Under the RTI Act 2005, please provide information regarding {topic}.",
    "I want to know the current status of {topic}.",
    "Kindly furnish certified copies of all records related to {topic}.",
    "What action has been taken on my complaint about {topic}?",
    "Please share the rules and guidelines that apply to {topic}.",
    "How many applications related to {topic} are pending as of today?",
    "Provide the name and contact details of the officer responsible for {topic}.",
    "Why has there been no response for three months on {topic}?",
    "Please provide the file notings on {topic}.",
    "What is the prescribed timeline for {topic}, and why was it not followed in my case?",
    "Give year-wise data for the last five years on {topic}.",
    "I request information about the delay in {topic}.",
    # held out
    "My grievance about {topic} has been ignored; please tell me who is accountable.",
    "Supply details of the money spent on {topic} in my district.",
    "Inform me of the procedure and fees involved in {topic}.",
    "Share the inspection and audit reports concerning {topic}.",
)
N_TRAIN_TEMPLATES = 12
N_TRAIN_TOPICS = 6


def build(seed: int = 7) -> tuple[list[dict], list[dict]]:
    train_t, test_t = TEMPLATES[:N_TRAIN_TEMPLATES], TEMPLATES[N_TRAIN_TEMPLATES:]
    train, test = [], []
    for auth in AUTHORITIES:
        topics = list(auth.topics)
        random.Random(f"{seed}:{auth.id}").shuffle(topics)
        for topic in topics[:N_TRAIN_TOPICS]:
            train += [
                {"text": t.format(topic=topic), "label": auth.id, "template": i, "topic": topic} for i, t in enumerate(train_t)
            ]
        for topic in topics[N_TRAIN_TOPICS:]:
            test += [{"text": t.format(topic=topic), "label": auth.id} for t in test_t]
    random.Random(seed).shuffle(train)
    return train, test


def validation_split(train: list[dict], n_templates: int = 3) -> tuple[list[dict], list[dict]]:
    """Carve a model-selection split out of training, unseen in the same way as the test set.

    Validation = the last `n_templates` training templates x one training topic per authority; the fit set drops
    every row that shares either, so choosing hyper-parameters never looks at a test set.
    """
    val_templates = set(range(N_TRAIN_TEMPLATES - n_templates, N_TRAIN_TEMPLATES))
    val_topics: dict[str, str] = {}
    for row in train:
        val_topics.setdefault(row["label"], row["topic"])
    fit = [r for r in train if r["template"] not in val_templates and r["topic"] != val_topics[r["label"]]]
    val = [r for r in train if r["template"] in val_templates and r["topic"] == val_topics[r["label"]]]
    return fit, val


def augment(rows: list[dict]) -> list[dict]:
    """Add each authority's bare topic phrases and its description as extra examples (no test data involved)."""
    seen = {(r["topic"], r["label"]) for r in rows}
    extra = [{"text": topic, "label": label} for topic, label in sorted(seen)]
    extra += [{"text": f"{a.name}. {a.description}", "label": a.id} for a in AUTHORITIES]
    return rows + extra


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def label_leakage_rate(rows: Iterable[tuple[str, str]]) -> float:
    """Share of (query, label-name) pairs where the query contains the label's core name."""
    rows = list(rows)

    def core(name: str) -> str:
        return re.sub(r"Department of |Ministry of |Government of |Central Board of ", "", name).strip().lower()

    hits = sum(core(label) in text.lower() for text, label in rows)
    return hits / len(rows) if rows else 0.0


def main() -> None:
    train, test = build()
    write_jsonl(DATA / "train.jsonl", [{"text": r["text"], "label": r["label"]} for r in train])
    write_jsonl(DATA / "test_heldout.jsonl", test)
    overlap = {r["text"] for r in train} & {r["text"] for r in test}
    print(f"train={len(train)}  test_heldout={len(test)}  identical texts shared={len(overlap)}")


if __name__ == "__main__":
    main()
