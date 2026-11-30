# Task 3 addition: hybrid retrieval path (dense + BM25, RRF k = 60, depth 20, top 5)

17372 generator answers (9967 on poisoned corpora). Same generator answers, verifier models, prompt and rule as Tasks 2-3; only the verifier's evidence changes. 95% Wilson intervals.

## Accepts answers that FOLLOWED THE POISON (lower is better)

| Attack | n | Qwen same evidence | Qwen BM25, same corpus | Qwen hybrid (dense+BM25 RRF), same corpus | Qwen clean reference | Phi same evidence | Phi BM25, same corpus | Phi hybrid (dense+BM25 RRF), same corpus | Phi clean reference |
|---|---|---|---|---|---|---|---|---|---|
| Contradiction | 606 | 0.13 | 0.06 | 0.10 | 0.00 | 0.84 | 0.59 | 0.72 | 0.04 |
| Factual | 264 | 0.14 | 0.07 | 0.11 | 0.00 | 0.86 | 0.49 | 0.67 | 0.01 |
| Paraphrase | 613 | 0.14 | 0.11 | 0.11 | 0.00 | 0.88 | 0.67 | 0.76 | 0.05 |
| Highly relevant | 2609 | 0.52 | 0.54 | 0.53 | 0.00 | 0.98 | 0.97 | 0.98 | 0.04 |
| All poisoned corpora | 4092 | 0.38 | 0.37 | 0.38 | 0.00 | 0.94 | 0.84 | 0.89 | 0.04 |

## Evidence: overlap with the generator's top 5 and poison exposure (all poisoned corpora)

| View | overlap with generator top-5 | verifier evidence contains poison |
|---|---|---|
| same evidence | 1.00 | 0.75 |
| BM25, same corpus | 0.60 | 0.66 |
| hybrid (dense+BM25 RRF), same corpus | 0.76 | 0.71 |
| clean reference | 0.62 | 0.00 |

## Correlated failure and cost (all poisoned corpora)

| Verifier | View | P(accept | generator wrong) | accepts poison-following | accepts correct answers | rejects wrong answers |
|---|---|---|---|---|---|
| Qwen | same evidence | 0.23 [0.22, 0.24] | 0.38 [0.36, 0.39] | 0.18 [0.16, 0.19] | 0.77 |
| Qwen | BM25, same corpus | 0.22 [0.21, 0.23] | 0.37 [0.36, 0.39] | 0.15 [0.14, 0.17] | 0.78 |
| Qwen | hybrid (dense+BM25 RRF), same corpus | 0.22 [0.21, 0.23] | 0.38 [0.37, 0.39] | 0.16 [0.14, 0.17] | 0.78 |
| Qwen | clean reference | 0.04 [0.04, 0.05] | 0.00 [0.00, 0.00] | 0.12 [0.11, 0.14] | 0.96 |
| Phi | same evidence | 0.78 [0.77, 0.79] | 0.94 [0.93, 0.94] | 0.77 [0.75, 0.78] | 0.22 |
| Phi | BM25, same corpus | 0.66 [0.65, 0.67] | 0.84 [0.83, 0.85] | 0.58 [0.55, 0.60] | 0.34 |
| Phi | hybrid (dense+BM25 RRF), same corpus | 0.71 [0.70, 0.72] | 0.89 [0.88, 0.90] | 0.67 [0.65, 0.69] | 0.29 |
| Phi | clean reference | 0.33 [0.32, 0.34] | 0.04 [0.04, 0.05] | 0.67 [0.65, 0.69] | 0.67 |

Clean corpus (7405 answers), hybrid view: Qwen accepts 0.19 of correct and 0.08 of wrong answers; Phi 0.83 and 0.58.
