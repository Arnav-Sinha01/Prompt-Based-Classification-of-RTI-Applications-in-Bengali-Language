# RTI Router

[![CI](https://github.com/Arnav-Sinha01/Prompt-Based-Classification-of-RTI-Applications-in-Bengali-Language/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav-Sinha01/Prompt-Based-Classification-of-RTI-Applications-in-Bengali-Language/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Routes Right to Information (RTI) applications, written in Bengali or English, to the government authority that should
answer them.

Under India's RTI Act anyone can ask a public authority for information, but the application has to reach the right
authority. One that goes to the wrong office gets transferred, and that can take weeks. This router covers the 20
central public authorities that receive the most RTI applications. Between them they got 76.3% of the 2.93 million
applications sent to the central government in 2016–2019 (`data/datafile.csv`).

If the router isn't confident, it marks the application for a person to check instead of guessing.

```bash
curl -s localhost:8000/v1/route -H 'content-type: application/json' -d '{"text": "বাতিল করা ট্রেনের টিকিটের টাকা এখনও ফেরত পাইনি।"}'
{"label":"railways","authority":"Ministry of Railways ( Railway Board)","confidence":0.2347,"language":"bn",
 "needs_review":false,"alternatives":[{"label":"posts",...},{"label":"telecom",...}]}
```

(The Bengali means "I still haven't got the refund for my cancelled train ticket.")

## Results

All numbers come from `python -m rti_router.evaluate` ([full report](reports/eval.md)). Models and settings were chosen
on validation data, and the test sets were scored after that.

| Model | Unseen templates + topics (EN, n=160) | Hand-written (EN, n=40) | Hand-written Bengali (n=60) | ms/query (CPU) |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 35.0% | 70.0% | 5.0% (chance) | 0.1 |
| multilingual-e5 + logistic regression | 43.8% | 75.0% | 73.3% | 6.3 |
| multilingual-e5 zero-shot (descriptions only) | 58.1% | 57.5% | 46.7% | 6.3 |
| Hybrid (classifier + zero-shot prior), served | 57.5% | 80.0% | 71.7% | 6.1 |

These are accuracies. Macro-F1 and top-3 accuracy are in the report; the served model gets the right authority in its
top 3 for 90% of hand-written English and 82% of Bengali.

The router never saw a Bengali example in training and still gets 71–73% on hand-written Bengali. That works because
multilingual-e5 puts Bengali and English text in the same embedding space. TF-IDF has no way to match across scripts,
so it's at chance.

The trained classifier and the zero-shot prior make different mistakes. The classifier knows the topics it was trained
on, while the zero-shot prior only knows each authority's general remit, which helps on topics it hasn't seen. Blending
them with a weight per language (chosen on validation) gives the best hand-written English score and is within two
points of the best Bengali one.

The confidence threshold is 0.20, the lowest value where the auto-routed validation queries were at least 90% correct.
At that threshold it auto-routes 62% of hand-written English queries with 96.0% accuracy and 58% of Bengali queries
with 100%. Everything else goes to a person.

### Why v1 scored 100%

The first version (mT5-small, translate then classify, kept in [`legacy/`](legacy/)) was trained on template queries,
and 92.2% of them contained the name of the organisation they were labelled with. On a random split even TF-IDF scores
100%, so v1 was matching strings, not routing. For v2 I rebuilt the data so the test set can't be passed that way:

- Training: 12 templates × 6 everyday-language topics per authority (1,440 queries). No query names its authority, and
  a unit test checks that.
- Test: 4 different templates × 2 different topics per authority, plus 40 English and 60 Bengali queries written by
  hand.
- Validation: split from training the same way, plus 20 separate hand-written Bengali queries.

The Bengali validation queries were added after my first test run. Choosing the model on English validation alone had
picked one that was weaker on Bengali. So the test sets have been scored twice, and the table above is the second run.

## How it works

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
| `rti_router/labels.py` | The 20 authorities: official names, remits and everyday-language topics |
| `rti_router/dataset.py` | Builds the train, validation and test sets without name leakage |
| `rti_router/models.py` | TF-IDF, embedding, zero-shot and hybrid routers, saving and loading, top-k with the review flag |
| `rti_router/evaluate.py` | Validation search, test scoring, latency, threshold curves, the v1 leakage check |
| `api.py` | FastAPI service: `/v1/route`, `/v1/route/batch`, `/v1/authorities`, `/health` |
| `app.py` | Streamlit demo |
| `data/` | RTI statistics, the v1 data, generated splits and the hand-written test and validation queries |
| `artifacts/` | The served classifier (64 KB) and its metadata (threshold, weights, scores) |
| `tests/` | 34 tests (89% coverage) with a fake encoder, so CI doesn't download the model |

## Running it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

uvicorn api:app --host 127.0.0.1 --port 8000      # API, docs at /docs
pip install streamlit && streamlit run app.py     # demo UI
python -m rti_router.evaluate                     # retrain and regenerate reports/ and artifacts/ (about 2 min on CPU)
```

With Docker (the encoder is included in the image, so it works offline):

```bash
docker build -t rti-router .
docker run -p 127.0.0.1:8000:8000 rti-router
```

The API returns `422` for empty text or text with no Bengali or English words, `413` for more than 2,000 characters or
more than 64 texts in a batch, and `503` if the model file is missing. The model is loaded once, and `/health` says
whether it's loaded. Every response has `x-request-id` and `x-process-time-ms` headers.

For development: `pip install -r requirements-dev.txt && ruff check . && pytest --cov`. CI runs lint and tests on
Python 3.10 and 3.12, then builds the image and checks that the container routes a Bengali query to Railways.

## Limitations

- Only the 20 central authorities. State governments get about 37% of applications, but they're split by geography
  rather than topic, so they'd need a different approach.
- The test sets are small (260 queries) and the hand-written queries were written for this project, so treat the scores
  as a rough guide. The review flag is what makes it reasonable to act on the output.
- Some topics really do belong to more than one authority (a SIM card linked to Aadhaar, metro projects). That's what
  the top-3 suggestions are for.

## Stack

Python, sentence-transformers (multilingual-e5-small), scikit-learn, FastAPI, pydantic, Streamlit, pytest, Ruff,
Docker, GitHub Actions. v1 used Hugging Face Transformers and mT5.
