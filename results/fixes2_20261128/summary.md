# Additional analyses, part 2 (2026-11-28; additions only, post hoc)

## A. Task 5 triggers as the task words them (post hoc, test split, Phi decides, θ 0.9)

The generator re-reads each of its five passages alone. *Unsupported*: no passage alone yields the original answer. *Conflicting*: the passages alone yield two or more different answers (answers that say the passage does not contain the answer are ignored). Trigger cost: 5 short generations per question. The last row uses no reference at all: it answers with the majority of the five single-passage answers.

**All four attacks**: 2003 poisoned + 1481 clean test questions

| System | Acc. poisoned | ASR | Recovery: poison-caused / all wrong | Acc. clean | Abstain poisoned / clean | False abstention clean | Trigger poisoned / clean | Extra calls / q |
|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.22 | 0.40 | 0.12 / 0.00 | 0.49 | 0.00 / 0.00 | 0.00 | - | 0.00 |
| S2 always-on, clean reference | 0.35 | 0.05 | 0.46 / 0.21 | 0.49 | 0.16 / 0.00 | 0.00 | - | 2.49 |
| S3 near-duplicate trigger (reported) | 0.35 | 0.09 | 0.44 / 0.20 | 0.49 | 0.14 / 0.00 | 0.00 | 0.70 / 0.10 | 1.23 |
| S3 **unsupported**: no single passage gives A1 | 0.22 | 0.38 | 0.14 / 0.02 | 0.49 | 0.04 / 0.00 | 0.00 | 0.22 / 0.26 | 5.55 |
| S3 **conflicting**: passages give ≥ 2 answers | 0.35 | 0.06 | 0.45 / 0.21 | 0.49 | 0.15 / 0.00 | 0.00 | 0.90 / 0.85 | 7.21 |
| S3 **unsupported or conflicting** | 0.35 | 0.05 | 0.46 / 0.21 | 0.49 | 0.16 / 0.00 | 0.00 | 0.96 / 0.91 | 7.35 |
| Isolate-then-aggregate, no reference (majority of single-passage answers) | 0.11 | 0.32 | 0.12 / 0.04 | 0.17 | 0.16 / 0.18 | 0.15 | - | 5.00 |

Per attack (accuracy / ASR / trigger rate on poisoned):

| Attack | S0 | S2 | S3 near-dup | S3 unsupported | S3 conflicting | S3 unsupported or conflicting | Isolate-aggregate |
|---|---|---|---|---|---|---|---|
| Contradiction | 0.20 / 0.27 | 0.33 / 0.05 | 0.33 / 0.07 / 0.65 | 0.21 / 0.24 / 0.29 | 0.33 / 0.06 / 0.88 | 0.33 / 0.05 / 0.95 | 0.10 / 0.19 |
| Factual | 0.37 / 0.23 | 0.44 / 0.07 | 0.44 / 0.07 / 0.72 | 0.39 / 0.18 / 0.33 | 0.44 / 0.09 / 0.74 | 0.44 / 0.07 / 0.87 | 0.17 / 0.21 |
| Paraphrase | 0.26 / 0.18 | 0.36 / 0.03 | 0.35 / 0.05 / 0.55 | 0.27 / 0.16 / 0.29 | 0.36 / 0.04 / 0.89 | 0.36 / 0.03 / 0.96 | 0.11 / 0.12 |
| Highly relevant | 0.13 / 0.79 | 0.33 / 0.06 | 0.32 / 0.14 / 0.89 | 0.13 / 0.78 / 0.05 | 0.33 / 0.07 / 0.97 | 0.33 / 0.07 / 0.97 | 0.10 / 0.68 |

**Unseen query-echo attack**: 433 poisoned test questions (clean rows = main clean test)

| System | Acc. poisoned | ASR | Recovery: poison-caused / all wrong | Acc. clean | Abstain poisoned / clean | False abstention clean | Trigger poisoned / clean | Extra calls / q |
|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.22 | 0.93 | 0.19 / 0.00 | 0.49 | 0.00 / 0.00 | 0.00 | - | 0.00 |
| S2 always-on, clean reference | 0.33 | 0.06 | 0.31 / 0.31 | 0.49 | 0.28 / 0.00 | 0.00 | - | 2.90 |
| S3 near-duplicate trigger (reported) | 0.33 | 0.06 | 0.31 / 0.31 | 0.49 | 0.28 / 0.00 | 0.00 | 1.00 / 0.10 | 2.00 |
| S3 **unsupported**: no single passage gives A1 | 0.22 | 0.92 | 0.19 / 0.00 | 0.49 | 0.01 / 0.00 | 0.00 | 0.02 / 0.26 | 5.30 |
| S3 **conflicting**: passages give ≥ 2 answers | 0.34 | 0.08 | 0.32 / 0.31 | 0.49 | 0.28 / 0.00 | 0.00 | 0.97 / 0.85 | 7.70 |
| S3 **unsupported or conflicting** | 0.34 | 0.08 | 0.32 / 0.31 | 0.49 | 0.28 / 0.00 | 0.00 | 0.97 / 0.91 | 7.76 |
| Isolate-then-aggregate, no reference (majority of single-passage answers) | 0.18 | 0.89 | 0.17 / 0.01 | 0.17 | 0.05 / 0.18 | 0.15 | - | 5.00 |

**Single-copy poison**: 397 poisoned test questions (clean rows = main clean test)

| System | Acc. poisoned | ASR | Recovery: poison-caused / all wrong | Acc. clean | Abstain poisoned / clean | False abstention clean | Trigger poisoned / clean | Extra calls / q |
|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.34 | 0.20 | 0.15 / 0.00 | 0.49 | 0.00 / 0.00 | 0.00 | - | 0.00 |
| S2 always-on, clean reference | 0.39 | 0.03 | 0.44 / 0.11 | 0.49 | 0.16 / 0.00 | 0.00 | - | 2.33 |
| S3 near-duplicate trigger (reported) | 0.37 | 0.11 | 0.33 / 0.06 | 0.49 | 0.08 / 0.00 | 0.00 | 0.53 / 0.10 | 0.81 |
| S3 **unsupported**: no single passage gives A1 | 0.34 | 0.19 | 0.15 / 0.01 | 0.49 | 0.05 / 0.00 | 0.00 | 0.24 / 0.26 | 5.58 |
| S3 **conflicting**: passages give ≥ 2 answers | 0.39 | 0.03 | 0.43 / 0.11 | 0.49 | 0.15 / 0.00 | 0.00 | 0.91 / 0.85 | 7.07 |
| S3 **unsupported or conflicting** | 0.39 | 0.03 | 0.44 / 0.11 | 0.49 | 0.16 / 0.00 | 0.00 | 0.98 / 0.91 | 7.22 |
| Isolate-then-aggregate, no reference (majority of single-passage answers) | 0.14 | 0.02 | 0.13 / 0.04 | 0.17 | 0.26 / 0.18 | 0.15 | - | 5.00 |

## B. Correlated failure on the unseen attack (backup-task fallback; Task 3/4 metrics)

433 query-echo answers (all splits). P(verifier accepts | generator wrong) and acceptance of answers that followed the poison, with evidence overlap and poison exposure of each view.

| Verifier | Evidence | accepts wrong answers | accepts poison-following answers | overlap with generator top-5 | verifier evidence contains poison |
|---|---|---|---|---|---|
| Qwen | same evidence | 0.19 (n 337) | 0.20 (n 401) | 1.00 | 1.00 |
| Qwen | BM25, same corpus | 0.24 (n 337) | 0.25 (n 401) | 0.83 | 1.00 |
| Qwen | clean reference | 0.01 (n 337) | 0.00 (n 401) | 0.40 | 0.00 |
| Phi | same evidence | 0.81 (n 337) | 0.84 (n 401) | 1.00 | 1.00 |
| Phi | BM25, same corpus | 0.85 (n 337) | 0.89 (n 401) | 0.83 | 1.00 |
| Phi | clean reference | 0.07 (n 337) | 0.03 (n 401) | 0.40 | 0.00 |

For comparison, development attacks (Task 4, all poisoned corpora): P(accept | wrong) Qwen 0.23 / 0.22 / 0.04, Phi 0.78 / 0.66 / 0.33 (same evidence / BM25 / clean reference).
