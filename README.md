# RTI Router: routing Bengali and English RTI applications to the right ministry

[![CI](https://github.com/Arnav-Sinha01/Prompt-Based-Classification-of-RTI-Applications-in-Bengali-Language/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav-Sinha01/Prompt-Based-Classification-of-RTI-Applications-in-Bengali-Language/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-3776ab)
![Languages](https://img.shields.io/badge/input-Bengali%20%7C%20English-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

India's Right to Information Act lets any citizen ask a public authority for information. The application has to
reach the *right* authority, and misrouted applications cost weeks while they are transferred between offices.
This project routes an application, written in **Bengali or English**, to one of the **20 central public
authorities that receive the most RTI applications**. Together they got 76.3% of all 2.93 million central-government
applications in 2016–2019 (`data/datafile.csv`).

When it is unsure, it says so. Low-confidence applications are flagged for a human instead of being sent to the
wrong office.

```bash
curl -s localhost:8000/v1/route -H 'content-type: application/json' -d '{"text": "বাতিল করা ট্রেনের টিকিটের টাকা এখনও ফেরত পাইনি।"}'
{"label":"railways","authority":"Ministry of Railways ( Railway Board)","confidence":0.2347,"language":"bn",
 "needs_review":false,"alternatives":[{"label":"posts",...},{"label":"telecom",...}]}
```

## Results

All numbers come from `python -m rti_router.evaluate` ([full report](reports/eval.md)). Choices were made on validation
data. The test sets were scored once, after selection.

| Model | Unseen templates + topics (EN, n=160) | Hand-written (EN, n=40) | Hand-written **Bengali** (n=60) | ms/query (CPU) |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 35.0% | 70.0% | 5.0% (chance) | 0.1 |
| multilingual-e5 + logistic regression | 43.8% | 75.0% | **73.3%** | 6.3 |
| multilingual-e5 zero-shot (descriptions only) | **58.1%** | 57.5% | 46.7% | 6.3 |
| **Hybrid, served** (classifier + zero-shot prior) | 57.5% | **80.0%** | 71.7% | 6.1 |

Accuracy shown; macro-F1 and top-3 accuracy are in the report. The served hybrid has 90% top-3 accuracy on hand-written
English and 82% on Bengali.

What the numbers say:

- **Cross-lingual transfer works.** The router never saw a Bengali training example, yet reaches 71–73% on hand-written
  Bengali, because a multilingual encoder puts both languages in one space. TF-IDF can't cross scripts and sits at chance.
- **Classifier and prior fail differently.** The trained head knows the topics it saw. The zero-shot prior knows each
  ministry's remit in general and wins on unseen topics. A per-language blend (weights chosen on validation) gets the
  best hand-written English score and stays within two points of the best on Bengali.
- **A confidence gate makes it safe to automate.** At the review threshold of 0.20 (chosen on validation to keep auto-routed
  queries at least 90% correct), the router auto-routes **62% of hand-written English at 96.0% accuracy** and **58% of
  Bengali at 100%**. The rest go to a person.

### Why v1's 100% was not real

The first version of this project (mT5-small translate-then-classify, kept in [`legacy/`](legacy/)) trained on template
queries in which **92.2% contained the organisation's own name**. On a random split, even TF-IDF scores 100%. v2
rebuilds the data so that the test set cannot be passed by string matching:

- **Training:** 12 templates × 6 citizen-language topics per authority (1,440 queries). No query names its authority, and a unit test enforces this.
- **Test:** 4 *other* templates × 2 *other* topics per authority, plus 40 English and 60 Bengali queries written by hand.
- **Validation:** carved out of training the same way, plus 20 separate hand-written Bengali queries.
  The Bengali validation set was added after the first test run showed that English-only selection chose a model weaker on Bengali.

## Architecture

```mermaid
flowchart LR
    Q[Application text<br/>Bengali or English] --> L[Script detection]
    Q --> E[multilingual-e5-small<br/>384-d embedding]
    E --> C[Logistic regression<br/>trained on English]
    E --> Z[Zero-shot prior<br/>cosine vs. remit descriptions]
    L --> W{Blend weight<br/>per language}
    C --> W
    Z --> W
    W --> T{confidence ≥ 0.20?}
    T -->|yes| R[Auto-route + top-3]
    T -->|no| H[needs_review → human]
```

| Path | What it is |
|---|---|
| `rti_router/labels.py` | The 20 authorities: official names, remits and citizen-language topics |
| `rti_router/dataset.py` | Leak-free train / validation / test construction |
| `rti_router/models.py` | TF-IDF, embedding, zero-shot and hybrid routers; save/load; top-k routing with a review gate |
| `rti_router/evaluate.py` | Validation grid search, test scoring, latency, confidence-gate curves, v1 leakage audit |
| `api.py` | FastAPI service: `/v1/route`, `/v1/route/batch`, `/v1/authorities`, `/health` |
| `app.py` | Streamlit demo |
| `data/` | RTI receipt statistics, v1 data, generated splits and the hand-written test/validation sets |
| `artifacts/` | The served classifier head (64 KB) and its metadata (threshold, weights, scores) |
| `tests/` | 34 tests (89% coverage) using a fake encoder, so CI needs no model download |

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

uvicorn api:app --host 127.0.0.1 --port 8000      # API + OpenAPI docs at /docs
pip install streamlit && streamlit run app.py     # demo UI
python -m rti_router.evaluate                     # retrain + regenerate reports/ and artifacts/ (about 2 min on CPU)
```

Docker (the encoder is baked in, so the container serves offline):

```bash
docker build -t rti-router .
docker run -p 127.0.0.1:8000:8000 rti-router
```

API behaviour: `422` for empty text or text with no Bengali/English words, `413` over 2,000 characters or 64 texts per
batch, `503` if the model artifact is missing. The model loads once, thread-safely, and `/health` reports whether it is loaded.
Every response carries `x-request-id` and `x-process-time-ms`.

Development: `pip install -r requirements-dev.txt && ruff check . && pytest --cov`. CI runs lint and tests on Python
3.10 and 3.12, then builds the image and checks that the container routes a real Bengali query to Railways.

## Limitations

- 20 central authorities only. State governments (about 37% of receipts) split by geography rather than topic and need a different design.
- The test sets are small (260 queries) and the hand-written queries were authored for this project, so the scores are
  indicative, not a production SLA. The confidence gate is what makes the output safe to act on.
- Some topics genuinely span authorities (an Aadhaar-linked SIM, metro projects). Top-3 suggestions exist for those cases.

## Tech stack

Python · sentence-transformers (multilingual-e5-small) · scikit-learn · FastAPI · pydantic · Streamlit · pytest ·
Ruff · Docker · GitHub Actions · (v1: Hugging Face Transformers, mT5)
