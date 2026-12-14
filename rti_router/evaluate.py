"""Train every router, score it on every test set, and write the report and the serving artifact.

    python -m rti_router.evaluate          # about 1 minute on a laptop CPU after the encoder is cached

Outputs: reports/metrics.json, reports/eval.md, artifacts/router.joblib (the model the API serves).
"""

from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from . import __version__
from .dataset import DATA, augment, build, label_leakage_rate, read_jsonl, validation_split, write_jsonl
from .models import E5Encoder, EmbeddingRouter, HybridRouter, TfidfRouter, ZeroShotRouter

ROOT = Path(__file__).resolve().parent.parent
REPORTS, ARTIFACTS = ROOT / "reports", ROOT / "artifacts"
TEST_SETS = {
    "heldout_en": ("Held-out templates and topics (EN)", "test_heldout.jsonl"),
    "handwritten_en": ("Hand-written queries (EN)", "test_handwritten_en.jsonl"),
    "handwritten_bn": ("Hand-written queries (Bengali)", "test_handwritten_bn.jsonl"),
}
THRESHOLDS = (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
TARGET_PRECISION = 0.90  # auto-route only when validation accuracy at that confidence is at least this


def scores(classes: np.ndarray, probs: np.ndarray, gold: list[str]) -> dict:
    pred = classes[probs.argmax(axis=1)]
    top3 = classes[np.argsort(-probs, axis=1)[:, :3]]
    return {
        "n": len(gold),
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
        "top3_accuracy": float(np.mean([g in row for g, row in zip(gold, top3, strict=True)])),
    }


def selective(classes: np.ndarray, probs: np.ndarray, gold: list[str]) -> list[dict]:
    """Accuracy on the queries the router keeps, and how many it keeps, at each confidence threshold."""
    conf, pred, gold_arr = probs.max(axis=1), classes[probs.argmax(axis=1)], np.array(gold)
    rows = []
    for t in THRESHOLDS:
        keep = conf >= t
        rows.append(
            {
                "threshold": t,
                "auto_routed": float(keep.mean()),
                "accuracy_when_routed": float((pred[keep] == gold_arr[keep]).mean()) if keep.any() else None,
            }
        )
    return rows


def v1_leakage_check() -> dict:
    """The original synthetic dataset: how often the label leaks into the text, and what a random split reports."""
    with (DATA / "v1_synthetic_rti_data.csv").open(encoding="utf-8") as fh:
        rows = [(r["query_text"], r["ministry_label"]) for r in csv.DictReader(fh)]
    texts, labels = zip(*rows, strict=True)
    x_tr, x_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2, random_state=0, stratify=labels)
    router = TfidfRouter().fit(list(x_tr), list(y_tr))
    acc = accuracy_score(y_te, router.classes_[router.predict_proba(list(x_te)).argmax(axis=1)])
    return {
        "rows": len(rows),
        "labels": len(set(labels)),
        "label_name_in_query": label_leakage_rate(rows),
        "random_split_accuracy": float(acc),
    }


def _xy(rows: list[dict]) -> tuple[list[str], list[str]]:
    return [r["text"] for r in rows], [r["label"] for r in rows]


def select_on_validation(train: list[dict], encoder: E5Encoder) -> dict:
    """Grid-search the few real choices on validation data only (English split + Bengali set). Test sets are not touched."""
    fit_rows, val_rows = validation_split(train)
    vals = {"en": _xy(val_rows), "bn": _xy(read_jsonl(DATA / "val_handwritten_bn.jsonl"))}
    grid: list[dict] = []

    def run(router, rows) -> dict:
        router.fit(*_xy(rows))
        f1 = {
            lang: f1_score(y, router.classes_[router.predict_proba(x).argmax(axis=1)], average="macro")
            for lang, (x, y) in vals.items()
        }
        return {"val_f1_en": f1["en"], "val_f1_bn": f1["bn"], "val_macro_f1": (f1["en"] + f1["bn"]) / 2}

    for aug in (False, True):
        rows = augment(fit_rows) if aug else fit_rows
        grid.append({"model": "tfidf_logreg", "augment": aug, **run(TfidfRouter(), rows)})
        for c in (1.0, 4.0, 16.0):
            grid.append({"model": "e5_logreg", "augment": aug, "C": c, **run(EmbeddingRouter(encoder, C=c), rows)})
    grid.append({"model": "e5_zero_shot", **run(ZeroShotRouter(encoder), fit_rows)})

    best_e5 = max((g for g in grid if g["model"] == "e5_logreg"), key=lambda g: g["val_macro_f1"])
    rows = augment(fit_rows) if best_e5["augment"] else fit_rows
    hybrid_runs = {w: run(HybridRouter(encoder, weights={"en": w, "bn": w}, C=best_e5["C"]), rows) for w in (0.3, 0.5, 0.7, 1.0)}
    w_en = max(hybrid_runs, key=lambda w: hybrid_runs[w]["val_f1_en"])
    w_bn = max(hybrid_runs, key=lambda w: hybrid_runs[w]["val_f1_bn"])
    grid.append(
        {
            "model": "e5_hybrid",
            "augment": best_e5["augment"],
            "C": best_e5["C"],
            "weights": {"en": w_en, "bn": w_bn},
            **run(HybridRouter(encoder, weights={"en": w_en, "bn": w_bn}, C=best_e5["C"]), rows),
        }
    )
    best = {
        m: max((g for g in grid if g["model"] == m), key=lambda g: g["val_macro_f1"])
        for m in ("tfidf_logreg", "e5_logreg", "e5_zero_shot", "e5_hybrid")
    }

    # Confidence gate: the lowest threshold whose auto-routed validation queries are >= TARGET_PRECISION correct.
    vx = vals["en"][0] + vals["bn"][0]
    vy = vals["en"][1] + vals["bn"][1]
    for m in ("e5_logreg", "e5_hybrid"):
        cfg = best[m]
        router = make(m, cfg, encoder).fit(*_xy(augment(fit_rows) if cfg.get("augment") else fit_rows))
        curve = selective(router.classes_, router.predict_proba(vx), vy)
        ok = [c for c in curve if c["accuracy_when_routed"] is not None and c["accuracy_when_routed"] >= TARGET_PRECISION]
        cfg["threshold"] = ok[0]["threshold"] if ok else THRESHOLDS[-1]
        cfg["val_auto_routed_at_threshold"] = ok[0]["auto_routed"] if ok else None
    return {"fit_size": len(fit_rows), "val_size": {k: len(v[1]) for k, v in vals.items()}, "grid": grid, "best": best}


def make(model: str, cfg: dict, encoder: E5Encoder):
    if model == "tfidf_logreg":
        return TfidfRouter()
    if model == "e5_logreg":
        return EmbeddingRouter(encoder, C=cfg["C"])
    if model == "e5_zero_shot":
        return ZeroShotRouter(encoder)
    return HybridRouter(encoder, weights=cfg["weights"], C=cfg["C"])


def main() -> None:
    train, heldout = build()
    write_jsonl(DATA / "train.jsonl", [{"text": r["text"], "label": r["label"]} for r in train])
    write_jsonl(DATA / "test_heldout.jsonl", heldout)
    tests = {k: read_jsonl(DATA / f) for k, (_, f) in TEST_SETS.items()}

    encoder = E5Encoder()
    selection = select_on_validation(train, encoder)
    print("validation macro-F1:", {m: round(g["val_macro_f1"], 3) for m, g in selection["best"].items()})

    results: dict = {
        "version": __version__,
        "encoder": encoder.name,
        "train_size": len(train),
        "selection": selection,
        "models": {},
    }
    routers = {}
    for name, cfg in selection["best"].items():
        router = make(name, cfg, encoder)
        rows = augment(train) if cfg.get("augment") else train
        t0 = time.perf_counter()
        router.fit(*_xy(rows))
        entry = {"config": cfg, "fit_seconds": round(time.perf_counter() - t0, 2), "tests": {}, "selective": {}}
        for key, test_rows in tests.items():
            texts, gold = _xy(test_rows)
            encoder._cache.clear()  # time cold: every query is embedded, as in production
            t0 = time.perf_counter()
            probs = router.predict_proba(texts)
            ms = (time.perf_counter() - t0) * 1000 / len(texts)
            entry["tests"][key] = scores(router.classes_, probs, gold) | {"ms_per_query": round(ms, 2)}
            entry["selective"][key] = selective(router.classes_, probs, gold)
        results["models"][name] = entry
        routers[name] = router
        print(name, {k: round(v["accuracy"], 3) for k, v in entry["tests"].items()})

    # Serve whichever e5 model won on *validation*.
    served = max(("e5_logreg", "e5_hybrid"), key=lambda m: selection["best"][m]["val_macro_f1"])
    results["served_model"] = served
    routers[served].save(ARTIFACTS / "router.joblib")
    meta = {
        "model": served,
        "version": __version__,
        "encoder": encoder.name,
        **selection["best"][served],
        "test": results["models"][served]["tests"],
    }
    (ARTIFACTS / "router_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    results["v1_leakage"] = v1_leakage_check()
    results["machine"] = f"{platform.system()} {platform.machine()}, CPU only"
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (REPORTS / "eval.md").write_text(render(results), encoding="utf-8")
    print(f"served model: {served}; wrote reports/eval.md and artifacts/router.joblib")


def render(r: dict) -> str:
    names = {
        "tfidf_logreg": "TF-IDF + LogReg",
        "e5_logreg": "e5 embeddings + LogReg",
        "e5_zero_shot": "e5 zero-shot",
        "e5_hybrid": "e5 hybrid (LogReg + zero-shot prior)",
    }
    lines = [
        "# RTI router evaluation",
        "",
        f"Encoder `{r['encoder']}` · trained on {r['train_size']:,} English queries · {r['machine']}.",
        "",
        "| Model | " + " | ".join(label for label, _ in TEST_SETS.values()) + " | ms/query |",
        "|---|" + "---:|" * (len(TEST_SETS) + 1),
    ]
    for key, m in r["models"].items():
        cells = [
            f"{m['tests'][t]['accuracy']:.1%} acc · {m['tests'][t]['macro_f1']:.3f} F1 · {m['tests'][t]['top3_accuracy']:.0%} top-3"
            for t in TEST_SETS
        ]
        ms = np.mean([m["tests"][t]["ms_per_query"] for t in TEST_SETS])
        star = " **(served)**" if key == r["served_model"] else ""
        lines.append(f"| {names[key]}{star} | " + " | ".join(cells) + f" | {ms:.1f} |")
    lines += [
        "",
        "Test sizes: "
        + ", ".join(f"{label} n={r['models']['tfidf_logreg']['tests'][k]['n']}" for k, (label, _) in TEST_SETS.items()),
        "",
    ]
    sel_info = r["selection"]
    lines += [
        "## Model selection",
        "",
        f"Choices (augmentation, regularisation C, blend weight) were made on a validation split carved from training "
        f"({sel_info['fit_size']} fit queries; validation = {sel_info['val_size']['en']} English queries with unseen templates and topics "
        f"+ {sel_info['val_size']['bn']} hand-written Bengali queries kept apart from the Bengali test set). Score = mean of the two macro-F1s. "
        "The test sets above were scored after selection. They have been scored twice: the Bengali validation queries "
        "were added after the first test run, when selecting on English validation alone had picked a model weaker "
        "on Bengali.",
        "",
        "| Model | Chosen config | Val F1 (EN) | Val F1 (BN) |",
        "|---|---|---:|---:|",
    ]
    for m, g in sel_info["best"].items():
        cfg = (
            ", ".join(f"{k}={v}" for k, v in g.items() if k not in ("model", "threshold") and not k.startswith("val_")) or "none"
        )
        lines.append(f"| {names[m]} | {cfg} | {g['val_f1_en']:.3f} | {g['val_f1_bn']:.3f} |")
    lines += [""]
    served_cfg = sel_info["best"][r["served_model"]]
    lines += [
        f"## Confidence gate ({names[r['served_model']]})",
        "",
        "Queries under the threshold go to a human reviewer instead of being auto-routed. "
        f"The API uses **{served_cfg['threshold']}**: the lowest threshold whose auto-routed *validation* queries were "
        f"at least {TARGET_PRECISION:.0%} correct (it auto-routed {served_cfg['val_auto_routed_at_threshold']:.0%} of validation).",
        "",
        "| Threshold | " + " | ".join(f"{label}: routed / accuracy" for label, _ in TEST_SETS.values()) + " |",
        "|---:|" + "---:|" * len(TEST_SETS),
    ]
    sel = r["models"][r["served_model"]]["selective"]
    for i, t in enumerate(THRESHOLDS):
        cells = []
        for k in TEST_SETS:
            row = sel[k][i]
            acc = "n/a" if row["accuracy_when_routed"] is None else f"{row['accuracy_when_routed']:.1%}"
            cells.append(f"{row['auto_routed']:.0%} / {acc}")
        lines.append(f"| {t:.2f} | " + " | ".join(cells) + " |")
    v1 = r["v1_leakage"]
    lines += [
        "",
        "## Why v1's numbers were not trustworthy",
        "",
        f"The original synthetic set ({v1['rows']:,} queries, {v1['labels']} labels) puts the organisation's own name "
        f"inside {v1['label_name_in_query']:.1%} of the queries. A TF-IDF model on a random split scores "
        f"{v1['random_split_accuracy']:.1%}. That number measures string matching, not understanding, so v2 "
        "evaluates only on templates, topics and hand-written queries the model has never seen.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
