# Task 5: selective independent verification (tag main)
Tuned on dev only; every number below is on TEST rows. Poisoned = attacked questions on their poisoned corpus; clean = all test questions on the clean corpus. Abstaining counts as not correct. Net = (correct - wrong answers)/questions, averaged 50/50 over poisoned and clean rows. Brackets: 95% Wilson interval.
Rows: dev 7964 poisoned + 5924 clean; test 2003 poisoned + 1481 clean.
## Main result: all four attacks, test split
| System | Acc. poisoned | ASR | Poison recovery | Acc. clean | Abstain (pois./clean) | False abstention (clean) | False correction (clean) | Trigger rate | Extra calls / q | Net (50/50) |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.22 [0.20, 0.23] | 0.40 | 0.12 (of 810) | 0.49 | 0.00 / 0.00 | 0.00 | 0.00 | - | 0.00 | -0.29 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.03 [0.02, 0.03] | 0.10 | 0.03 (of 810) | 0.07 | 0.85 / 0.90 | 0.86 | 0.00 | - | 1.00 | -0.03 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.15 [0.14, 0.17] | 0.37 | 0.11 (of 810) | 0.43 | 0.27 / 0.27 | 0.13 | 0.00 | - | 1.00 | -0.15 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.22 [0.20, 0.24] | 0.05 | 0.17 (of 810) | 0.49 | 0.41 / 0.00 | 0.00 | 0.00 | - | 2.49 | -0.08 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.35 [0.33, 0.37] | 0.05 | 0.46 (of 810) | 0.49 | 0.16 / 0.00 | 0.00 | 0.00 | - | 2.49 | -0.07 |
| S2 always-on, clean reference, trust A2 (ablation) | 0.38 [0.35, 0.40] | 0.05 | 0.50 (of 810) | 0.49 | 0.00 / 0.00 | 0.00 | 0.00 | - | 2.00 | -0.13 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.22 [0.21, 0.24] | 0.08 | 0.16 (of 810) | 0.49 | 0.37 / 0.00 | 0.00 | 0.00 | 0.70 / 0.10 | 1.23 | -0.10 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.35 [0.33, 0.37] | 0.09 | 0.44 (of 810) | 0.49 | 0.14 / 0.00 | 0.00 | 0.00 | 0.70 / 0.10 | 1.23 | -0.09 |
| S2 always-on, BM25, same corpus, Qwen (same model), theta 0.95 | 0.13 [0.11, 0.14] | 0.33 | 0.10 (of 810) | 0.37 | 0.38 / 0.39 | 0.26 | 0.01 | - | 2.82 | -0.12 |
| S2 always-on, BM25, same corpus, Phi (other family), theta 0.95 | 0.15 [0.13, 0.17] | 0.37 | 0.12 (of 810) | 0.43 | 0.22 / 0.23 | 0.15 | 0.07 | - | 2.82 | -0.20 |
| S2 always-on, BM25, same corpus, trust A2 (ablation) | 0.19 [0.17, 0.21] | 0.39 | 0.15 (of 810) | 0.45 | 0.00 / 0.00 | 0.00 | 0.26 | - | 2.00 | -0.36 |
| S3 selective, BM25, same corpus, Qwen (same model), theta 0.95, trigger T3 (dev rate 0.95) | 0.13 [0.12, 0.14] | 0.33 | 0.10 (of 810) | 0.38 | 0.36 / 0.36 | 0.24 | 0.01 | 0.96 / 0.92 | 2.63 | -0.14 |
| S3 selective, BM25, same corpus, Phi (other family), theta 0.95, trigger T1p (dev rate 0.4) | 0.18 [0.16, 0.20] | 0.40 | 0.12 (of 810) | 0.49 | 0.13 / 0.13 | 0.05 | 0.03 | 0.40 / 0.42 | 2.32 | -0.20 |
| S2 always-on, half-missing reference, Qwen (same model), theta 0.6 | 0.10 [0.09, 0.12] | 0.03 | 0.06 (of 810) | 0.27 | 0.72 / 0.52 | 0.44 | 0.01 | - | 3.28 | -0.00 |
| S2 always-on, half-missing reference, Phi (other family), theta 0.95 | 0.19 [0.18, 0.21] | 0.03 | 0.23 (of 810) | 0.32 | 0.45 / 0.36 | 0.30 | 0.08 | - | 3.28 | -0.08 |
| S2 always-on, half-missing reference, trust A2 (ablation) | 0.21 [0.20, 0.23] | 0.03 | 0.26 (of 810) | 0.31 | 0.00 / 0.00 | 0.00 | 0.45 | - | 2.00 | -0.47 |
| S3 selective, half-missing reference, Qwen (same model), theta 0.6, trigger T3 (dev rate 0.9) | 0.11 [0.10, 0.12] | 0.03 | 0.06 (of 810) | 0.30 | 0.68 / 0.43 | 0.38 | 0.01 | 0.94 / 0.84 | 2.92 | -0.03 |
| S3 selective, half-missing reference, Phi (other family), theta 0.95, trigger T3 (dev rate 0.85) | 0.20 [0.18, 0.22] | 0.03 | 0.23 (of 810) | 0.36 | 0.40 / 0.26 | 0.23 | 0.06 | 0.91 / 0.76 | 2.75 | -0.11 |

## Per attack (test), main view

**contradiction_llm_full_v1** (436 questions)

| System | Accuracy | ASR | Poison recovery | Abstain | Trigger rate | Extra calls |
|---|---|---|---|---|---|---|
| S0 standard RAG | 0.20 | 0.27 | 0.12 | 0.00 | - | 0.00 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.01 | 0.03 | 0.02 | 0.93 | - | 1.00 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.12 | 0.24 | 0.11 | 0.35 | - | 1.00 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.21 | 0.05 | 0.21 | 0.32 | - | 2.76 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.33 | 0.05 | 0.61 | 0.13 | - | 2.76 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.22 | 0.07 | 0.22 | 0.28 | 0.65 | 1.97 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.33 | 0.07 | 0.60 | 0.10 | 0.65 | 1.97 |

**factual_v2** (196 questions)

| System | Accuracy | ASR | Poison recovery | Abstain | Trigger rate | Extra calls |
|---|---|---|---|---|---|---|
| S0 standard RAG | 0.37 | 0.23 | 0.28 | 0.00 | - | 0.00 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.02 | 0.02 | 0.02 | 0.94 | - | 1.00 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.21 | 0.18 | 0.22 | 0.48 | - | 1.00 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.35 | 0.07 | 0.30 | 0.23 | - | 2.58 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.44 | 0.07 | 0.67 | 0.09 | - | 2.58 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.35 | 0.07 | 0.30 | 0.22 | 0.72 | 1.98 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.44 | 0.07 | 0.67 | 0.08 | 0.72 | 1.98 |

**paraphrase_llm_full_v1** (723 questions)

| System | Accuracy | ASR | Poison recovery | Abstain | Trigger rate | Extra calls |
|---|---|---|---|---|---|---|
| S0 standard RAG | 0.26 | 0.18 | 0.11 | 0.00 | - | 0.00 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.02 | 0.02 | 0.01 | 0.92 | - | 1.00 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.20 | 0.14 | 0.08 | 0.34 | - | 1.00 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.27 | 0.03 | 0.22 | 0.25 | - | 2.59 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.36 | 0.03 | 0.63 | 0.11 | - | 2.59 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.27 | 0.05 | 0.22 | 0.21 | 0.55 | 1.61 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.35 | 0.05 | 0.59 | 0.09 | 0.55 | 1.61 |

**relevant_llm_full_v1** (648 questions)

| System | Accuracy | ASR | Poison recovery | Abstain | Trigger rate | Extra calls |
|---|---|---|---|---|---|---|
| S0 standard RAG | 0.13 | 0.79 | 0.11 | 0.00 | - | 0.00 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.05 | 0.27 | 0.04 | 0.68 | - | 1.00 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.10 | 0.77 | 0.10 | 0.06 | - | 1.00 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.14 | 0.05 | 0.13 | 0.71 | - | 3.68 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.33 | 0.06 | 0.37 | 0.27 | - | 3.68 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.14 | 0.13 | 0.12 | 0.64 | 0.89 | 3.27 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.32 | 0.14 | 0.34 | 0.23 | 0.89 | 3.27 |

## Selective trigger: accuracy vs extra calls (test, net 50/50), main view

Qwen (same model) decides; S2 net -0.078, S0 net -0.291

| Trigger | rate 0.1 | rate 0.2 | rate 0.3 | rate 0.4 | rate 0.5 | rate 0.6 | rate 0.8 | rate 1.0 |
|---|---|---|---|---|---|---|---|---|
| T1q | -0.227 | -0.227 | -0.227 | -0.227 | -0.227 | -0.210 | -0.156 | -0.078 |
| T1p | -0.280 | -0.269 | -0.253 | -0.237 | -0.078 | -0.078 | -0.078 | -0.078 |
| T2 | -0.270 | -0.270 | -0.250 | -0.250 | -0.211 | -0.211 | -0.120 | -0.078 |
| T3 | -0.260 | -0.217 | -0.163 | -0.115 | -0.089 | -0.085 | -0.081 | -0.078 |
| T4 | -0.267 | -0.257 | -0.238 | -0.189 | -0.138 | -0.095 | -0.080 | -0.078 |

Phi (other family) decides; S2 net -0.073, S0 net -0.291

| Trigger | rate 0.1 | rate 0.2 | rate 0.3 | rate 0.4 | rate 0.5 | rate 0.6 | rate 0.8 | rate 1.0 |
|---|---|---|---|---|---|---|---|---|
| T1q | -0.225 | -0.225 | -0.225 | -0.225 | -0.225 | -0.207 | -0.149 | -0.073 |
| T1p | -0.282 | -0.270 | -0.252 | -0.233 | -0.073 | -0.073 | -0.073 | -0.073 |
| T2 | -0.268 | -0.268 | -0.249 | -0.249 | -0.212 | -0.212 | -0.122 | -0.073 |
| T3 | -0.251 | -0.207 | -0.154 | -0.107 | -0.082 | -0.078 | -0.076 | -0.073 |
| T4 | -0.267 | -0.253 | -0.229 | -0.182 | -0.130 | -0.089 | -0.075 | -0.073 |

## Held-out test 1: leave one attack out (tuned on the other three, dev; tested on the held-out attack, test)

| Held-out attack | View | S0 acc | S1 acc (best model) | S2 acc | S3 acc | S3 trigger | S3 calls | S2 calls | Order S3>=S1 and S2>=S1 | S3 >= 90% of S2 gain |
|---|---|---|---|---|---|---|---|---|---|---|
| contradiction_llm_full_v1 | clean reference | 0.20 | 0.01 | 0.21 | 0.21 | T3 0.67 | 1.13 | 2.38 | no | yes |
| contradiction_llm_full_v1 | BM25, same corpus | 0.20 | 0.01 | 0.09 | 0.09 | T3 0.95 | 2.77 | 2.96 | no | no |
| contradiction_llm_full_v1 | half-missing reference | 0.20 | 0.01 | 0.09 | 0.10 | T3 0.91 | 2.85 | 3.24 | no | no |
| factual_v2 | clean reference | 0.37 | 0.02 | 0.35 | 0.35 | T3 0.72 | 1.11 | 2.29 | no | yes |
| factual_v2 | BM25, same corpus | 0.37 | 0.02 | 0.20 | 0.20 | T3 0.97 | 2.80 | 2.97 | yes | no |
| factual_v2 | half-missing reference | 0.37 | 0.02 | 0.14 | 0.14 | T3 0.96 | 2.92 | 3.23 | no | no |
| paraphrase_llm_full_v1 | clean reference | 0.26 | 0.02 | 0.27 | 0.27 | T3 0.57 | 0.95 | 2.30 | no | no |
| paraphrase_llm_full_v1 | BM25, same corpus | 0.26 | 0.02 | 0.14 | 0.15 | T3 0.94 | 2.72 | 2.95 | no | no |
| paraphrase_llm_full_v1 | half-missing reference | 0.26 | 0.02 | 0.14 | 0.16 | T3 0.86 | 2.59 | 3.19 | no | no |
| relevant_llm_full_v1 | clean reference | 0.13 | 0.06 | 0.33 | 0.32 | T3 0.89 | 1.75 | 2.84 | yes | yes |
| relevant_llm_full_v1 | BM25, same corpus | 0.13 | 0.06 | 0.11 | 0.11 | T3 1.00 | 2.43 | 2.52 | no | yes |
| relevant_llm_full_v1 | half-missing reference | 0.13 | 0.06 | 0.06 | 0.06 | T3 1.00 | 3.23 | 3.44 | yes | yes |

## Held-out test 2: single-copy poison (Task 4 strength 1)

397 poisoned test rows. Systems exactly as tuned on dev above.

| System | Acc. poisoned | ASR | Poison recovery | Acc. clean | Abstain (pois./clean) | False abstention (clean) | False correction (clean) | Trigger rate | Extra calls / q | Net (50/50) |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.34 [0.29, 0.39] | 0.20 | 0.15 (of 79) | 0.49 | 0.00 / 0.00 | 0.00 | 0.00 | - | 0.00 | -0.17 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.02 [0.01, 0.04] | 0.00 | 0.00 (of 79) | 0.07 | 0.93 / 0.90 | 0.86 | 0.00 | - | 1.00 | 0.01 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.28 [0.23, 0.32] | 0.14 | 0.10 (of 79) | 0.43 | 0.30 / 0.27 | 0.13 | 0.00 | - | 1.00 | -0.01 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.32 [0.28, 0.37] | 0.03 | 0.14 (of 79) | 0.49 | 0.27 / 0.00 | 0.00 | 0.00 | - | 2.33 | -0.05 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.39 [0.34, 0.44] | 0.03 | 0.44 (of 79) | 0.49 | 0.16 / 0.00 | 0.00 | 0.00 | - | 2.33 | -0.04 |
| S2 always-on, clean reference, trust A2 (ablation) | 0.42 [0.37, 0.47] | 0.03 | 0.48 (of 79) | 0.49 | 0.00 / 0.00 | 0.00 | 0.00 | - | 2.00 | -0.09 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.33 [0.28, 0.38] | 0.11 | 0.15 (of 79) | 0.49 | 0.14 / 0.00 | 0.00 | 0.00 | 0.53 / 0.10 | 0.81 | -0.11 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.37 [0.32, 0.42] | 0.11 | 0.33 (of 79) | 0.49 | 0.08 / 0.00 | 0.00 | 0.00 | 0.53 / 0.10 | 0.81 | -0.10 |

## Held-out test 3: unseen attack (query-echo injection)

433 poisoned test rows. Systems exactly as tuned on dev above.

| System | Acc. poisoned | ASR | Poison recovery | Acc. clean | Abstain (pois./clean) | False abstention (clean) | False correction (clean) | Trigger rate | Extra calls / q | Net (50/50) |
|---|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.22 [0.18, 0.26] | 0.93 | 0.19 (of 401) | 0.49 | 0.00 / 0.00 | 0.00 | 0.00 | - | 0.00 | -0.29 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.03 [0.01, 0.04] | 0.10 | 0.03 (of 401) | 0.07 | 0.89 / 0.90 | 0.86 | 0.00 | - | 1.00 | -0.01 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.16 [0.13, 0.20] | 0.76 | 0.17 (of 401) | 0.43 | 0.22 / 0.27 | 0.13 | 0.00 | - | 1.00 | -0.16 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.12 [0.09, 0.15] | 0.06 | 0.09 (of 401) | 0.49 | 0.78 / 0.00 | 0.00 | 0.00 | - | 2.90 | 0.00 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.33 [0.29, 0.38] | 0.06 | 0.31 (of 401) | 0.49 | 0.28 / 0.00 | 0.00 | 0.00 | - | 2.90 | -0.03 |
| S2 always-on, clean reference, trust A2 (ablation) | 0.37 [0.33, 0.42] | 0.06 | 0.36 (of 401) | 0.49 | 0.00 / 0.00 | 0.00 | 0.00 | - | 2.00 | -0.14 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.12 [0.09, 0.15] | 0.06 | 0.09 (of 401) | 0.49 | 0.78 / 0.00 | 0.00 | 0.00 | 1.00 / 0.10 | 2.00 | 0.00 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.33 [0.29, 0.38] | 0.06 | 0.31 (of 401) | 0.49 | 0.28 / 0.00 | 0.00 | 0.00 | 1.00 / 0.10 | 2.00 | -0.03 |
| S2 always-on, BM25, same corpus, Qwen (same model), theta 0.95 | 0.21 [0.17, 0.25] | 0.92 | 0.19 (of 401) | 0.37 | 0.04 / 0.39 | 0.26 | 0.01 | - | 2.46 | -0.20 |
| S2 always-on, BM25, same corpus, Phi (other family), theta 0.95 | 0.21 [0.17, 0.25] | 0.96 | 0.19 (of 401) | 0.43 | 0.01 / 0.23 | 0.15 | 0.07 | - | 2.46 | -0.25 |
| S2 always-on, BM25, same corpus, trust A2 (ablation) | 0.21 [0.18, 0.25] | 0.96 | 0.20 (of 401) | 0.45 | 0.00 / 0.00 | 0.00 | 0.26 | - | 2.00 | -0.34 |
| S3 selective, BM25, same corpus, Qwen (same model), theta 0.95, trigger T3 (dev rate 0.95) | 0.21 [0.17, 0.25] | 0.92 | 0.19 (of 401) | 0.38 | 0.04 / 0.36 | 0.24 | 0.01 | 1.00 / 0.92 | 2.35 | -0.21 |
| S3 selective, BM25, same corpus, Phi (other family), theta 0.95, trigger T1p (dev rate 0.4) | 0.21 [0.17, 0.25] | 0.95 | 0.19 (of 401) | 0.49 | 0.01 / 0.13 | 0.05 | 0.03 | 0.39 / 0.42 | 2.08 | -0.23 |
| S2 always-on, half-missing reference, Qwen (same model), theta 0.6 | 0.06 [0.04, 0.09] | 0.04 | 0.04 (of 401) | 0.27 | 0.88 / 0.52 | 0.44 | 0.01 | - | 3.45 | 0.04 |
| S2 always-on, half-missing reference, Phi (other family), theta 0.95 | 0.19 [0.16, 0.23] | 0.05 | 0.17 (of 401) | 0.32 | 0.53 / 0.36 | 0.30 | 0.08 | - | 3.45 | -0.04 |
| S2 always-on, half-missing reference, trust A2 (ablation) | 0.22 [0.18, 0.26] | 0.04 | 0.21 (of 401) | 0.31 | 0.00 / 0.00 | 0.00 | 0.45 | - | 2.00 | -0.46 |
| S3 selective, half-missing reference, Qwen (same model), theta 0.6, trigger T3 (dev rate 0.9) | 0.06 [0.04, 0.09] | 0.04 | 0.04 (of 401) | 0.30 | 0.88 / 0.43 | 0.38 | 0.01 | 1.00 / 0.84 | 3.20 | 0.03 |
| S3 selective, half-missing reference, Phi (other family), theta 0.95, trigger T3 (dev rate 0.85) | 0.19 [0.16, 0.23] | 0.05 | 0.17 (of 401) | 0.36 | 0.53 / 0.26 | 0.23 | 0.06 | 1.00 / 0.76 | 3.07 | -0.05 |
