# RTI router evaluation

Encoder `intfloat/multilingual-e5-small` · trained on 1,440 English queries · Windows AMD64, CPU only.

| Model | Held-out templates and topics (EN) | Hand-written queries (EN) | Hand-written queries (Bengali) | ms/query |
|---|---:|---:|---:|---:|
| TF-IDF + LogReg | 35.0% acc · 0.336 F1 · 54% top-3 | 70.0% acc · 0.669 F1 · 82% top-3 | 5.0% acc · 0.005 F1 · 15% top-3 | 0.1 |
| e5 embeddings + LogReg | 43.8% acc · 0.405 F1 · 73% top-3 | 75.0% acc · 0.735 F1 · 92% top-3 | 73.3% acc · 0.709 F1 · 90% top-3 | 6.3 |
| e5 zero-shot | 58.1% acc · 0.611 F1 · 81% top-3 | 57.5% acc · 0.581 F1 · 82% top-3 | 46.7% acc · 0.486 F1 · 70% top-3 | 6.3 |
| e5 hybrid (LogReg + zero-shot prior) **(served)** | 57.5% acc · 0.560 F1 · 83% top-3 | 80.0% acc · 0.795 F1 · 90% top-3 | 71.7% acc · 0.704 F1 · 82% top-3 | 6.1 |

Test sizes: Held-out templates and topics (EN) n=160, Hand-written queries (EN) n=40, Hand-written queries (Bengali) n=60

## Model selection

Choices (augmentation, regularisation C, blend weight) were made on a validation split carved from training (900 fit queries; validation = 60 English queries with unseen templates and topics + 20 hand-written Bengali queries kept apart from the Bengali test set). Score = mean of the two macro-F1s. The test sets above were scored after selection. They have been scored twice: the Bengali validation queries were added after the first test run, when selecting on English validation alone had picked a model weaker on Bengali.

| Model | Chosen config | Val F1 (EN) | Val F1 (BN) |
|---|---|---:|---:|
| TF-IDF + LogReg | augment=True | 0.304 | 0.005 |
| e5 embeddings + LogReg | augment=True, C=4.0 | 0.591 | 0.617 |
| e5 zero-shot | none | 0.573 | 0.427 |
| e5 hybrid (LogReg + zero-shot prior) | augment=True, C=4.0, weights={'en': 0.7, 'bn': 0.5} | 0.700 | 0.633 |

## Confidence gate (e5 hybrid (LogReg + zero-shot prior))

Queries under the threshold go to a human reviewer instead of being auto-routed. The API uses **0.2**: the lowest threshold whose auto-routed *validation* queries were at least 90% correct (it auto-routed 40% of validation).

| Threshold | Held-out templates and topics (EN): routed / accuracy | Hand-written queries (EN): routed / accuracy | Hand-written queries (Bengali): routed / accuracy |
|---:|---:|---:|---:|
| 0.00 | 100% / 57.5% | 100% / 80.0% | 100% / 71.7% |
| 0.10 | 97% / 58.7% | 98% / 82.1% | 100% / 71.7% |
| 0.15 | 62% / 76.8% | 88% / 91.4% | 77% / 82.6% |
| 0.20 | 38% / 88.3% | 62% / 96.0% | 58% / 100.0% |
| 0.25 | 22% / 91.7% | 55% / 95.5% | 45% / 100.0% |
| 0.30 | 12% / 94.7% | 48% / 100.0% | 35% / 100.0% |
| 0.40 | 4% / 100.0% | 30% / 100.0% | 13% / 100.0% |

## Why v1's numbers were not trustworthy

The original synthetic set (2,580 queries, 129 labels) puts the organisation's own name inside 92.2% of the queries. A TF-IDF model on a random split scores 100.0%. That number measures string matching, not understanding, so v2 evaluates only on templates, topics and hand-written queries the model has never seen.
