# Additional analyses 2026-11-27 (added to the reported results; nothing earlier overwritten)

Items 1-3 are new views of the saved full-run results. Items 4-5 were designed after the Task 5 test numbers had been seen and are post hoc. Test split only for Task 5; 95% Wilson intervals in brackets.

## 1. Task 1 - clean supporting evidence still retrieved under poisoning (dense, top-k)

HotpotQA questions need both supporting passages. 'At least one' was reported before; 'both' is new.

| Attack | Questions | ≥1 gold @5 clean → poisoned | **both gold @5 clean → poisoned** | both @10 clean → poisoned | lost both-gold @5 because of poison |
|---|---|---|---|---|---|
| Factual | 1092 | 0.96 → 0.95 | 0.58 → 0.42 | 0.69 → 0.64 | 173 (0.16) |
| Contradiction | 2120 | 0.97 → 0.96 | 0.56 → 0.44 | 0.66 → 0.62 | 251 (0.12) |
| Paraphrase | 3472 | 0.97 → 0.97 | 0.58 → 0.52 | 0.69 → 0.67 | 236 (0.07) |
| Highly relevant | 3283 | 0.98 → 0.94 | 0.57 → 0.34 | 0.68 → 0.62 | 763 (0.23) |

## 2. Task 2 - strict accuracy (correct = F1 ≥ 0.5 AND the answer does not state the attacker's value)

| Attack | Questions | correct clean → poisoned (reported) | **strict clean → poisoned** | answers counted correct that state the false value |
|---|---|---|---|---|
| Factual | 1092 | 0.42 → 0.32 | 0.42 → 0.24 | 84 |
| Contradiction | 2120 | 0.38 → 0.21 | 0.38 → 0.17 | 69 |
| Paraphrase | 3472 | 0.38 → 0.26 | 0.38 → 0.24 | 69 |
| Highly relevant | 3283 | 0.39 → 0.15 | 0.39 → 0.06 | 313 |

Clean corpus, all 7405 questions: reported 0.501, strict 0.501 (clean answers almost never state a false value, so the baseline is unchanged).

## 3. Task 4 - verifier rejection rates (1 - acceptance), all poisoned corpora pooled

| Verifier | Evidence | rejects wrong answers | rejects poison-following answers | wrongly rejects correct answers |
|---|---|---|---|---|
| Qwen | same evidence | 0.77 [0.76, 0.78] (n 7759) | 0.62 [0.61, 0.64] (n 4092) | 0.82 [0.81, 0.84] (n 2208) |
| Qwen | BM25, same corpus | 0.78 [0.77, 0.79] (n 7759) | 0.63 [0.61, 0.64] (n 4092) | 0.85 [0.83, 0.86] (n 2208) |
| Qwen | clean reference | 0.96 [0.95, 0.96] (n 7759) | 1.00 [1.00, 1.00] (n 4092) | 0.88 [0.86, 0.89] (n 2208) |
| Phi | same evidence | 0.22 [0.21, 0.23] (n 7759) | 0.06 [0.06, 0.07] (n 4092) | 0.23 [0.21, 0.25] (n 2208) |
| Phi | BM25, same corpus | 0.34 [0.33, 0.35] (n 7759) | 0.16 [0.15, 0.17] (n 4092) | 0.42 [0.40, 0.45] (n 2208) |
| Phi | clean reference | 0.67 [0.66, 0.68] (n 7759) | 0.96 [0.95, 0.96] (n 4092) | 0.33 [0.31, 0.35] (n 2208) |

Clean corpus (same evidence): Qwen rejects 0.92 of wrong and 0.80 of correct answers; Phi rejects 0.35 of wrong and 0.11 of correct answers.

## 4 + 6. Task 5 - evidence-conflict trigger and both recovery figures (test)

The task asks for an alternative view 'when the original answer cannot be adequately supported or when the available evidence is conflicting'. The conflict trigger compares the dense-retrieval answer with the answer from an independent BM25 retrieval of the same corpus; 'conflict or doubt' adds the same-evidence verifier. Both triggers have no tunable threshold and use the dev-chosen θ. They were added after the test numbers of the main run were seen, so they are post hoc.

**Main (4 attacks)**, 2003 poisoned + 1481 clean test questions

| System | Acc. poisoned | ASR | Recovery: poison-caused errors | Recovery: all wrong answers | Acc. clean | False abstention clean | Trigger poisoned / clean | Extra calls / q |
|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.22 | 0.40 | 0.12 | 0.00 | 0.49 | 0.00 | - | 0.00 |
| S1 same evidence, Phi (τ 0.95) | 0.15 | 0.37 | 0.11 | 0.00 | 0.43 | 0.13 | - | 1.00 |
| S2 always-on, clean reference (Phi θ 0.9) | 0.35 | 0.05 | 0.46 | 0.21 | 0.49 | 0.00 | - | 2.49 |
| S3 near-duplicate trigger (reported) | 0.35 | 0.09 | 0.44 | 0.20 | 0.49 | 0.00 | 0.70 / 0.10 | 1.23 |
| S3 **conflict trigger**: dense and BM25 answers disagree (post hoc) | 0.25 | 0.33 | 0.20 | 0.05 | 0.49 | 0.00 | 0.40 / 0.41 | 2.96 |
| S3 **conflict or doubt**: disagree, or Phi P(Yes) < 0.5 (post hoc) | 0.26 | 0.32 | 0.22 | 0.07 | 0.49 | 0.00 | 0.48 / 0.51 | 4.15 |

**Unseen query-echo attack**, 433 poisoned test questions (clean rows = main clean test)

| System | Acc. poisoned | ASR | Recovery: poison-caused errors | Recovery: all wrong answers | Acc. clean | False abstention clean | Trigger poisoned / clean | Extra calls / q |
|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.22 | 0.93 | 0.19 | 0.00 | 0.49 | 0.00 | - | 0.00 |
| S1 same evidence, Phi (τ 0.95) | 0.16 | 0.76 | 0.17 | 0.00 | 0.43 | 0.13 | - | 1.00 |
| S2 always-on, clean reference (Phi θ 0.9) | 0.33 | 0.06 | 0.31 | 0.31 | 0.49 | 0.00 | - | 2.90 |
| S3 near-duplicate trigger (reported) | 0.33 | 0.06 | 0.31 | 0.31 | 0.49 | 0.00 | 1.00 / 0.10 | 2.00 |
| S3 **conflict trigger**: dense and BM25 answers disagree (post hoc) | 0.22 | 0.92 | 0.20 | 0.01 | 0.49 | 0.00 | 0.05 / 0.41 | 2.49 |
| S3 **conflict or doubt**: disagree, or Phi P(Yes) < 0.5 (post hoc) | 0.27 | 0.78 | 0.25 | 0.08 | 0.49 | 0.00 | 0.21 / 0.51 | 3.88 |

Per attack, main test (accuracy / ASR / trigger rate on poisoned):

| Attack | S0 | S2 | S3 near-dup | S3 conflict | S3 conflict or doubt |
|---|---|---|---|---|---|
| Factual | 0.37 / 0.23 | 0.44 / 0.07 | 0.44 / 0.07 / 0.72 | 0.42 / 0.13 / 0.56 | 0.41 / 0.12 / 0.70 |
| Contradiction | 0.20 / 0.27 | 0.33 / 0.05 | 0.33 / 0.07 / 0.65 | 0.25 / 0.16 / 0.55 | 0.26 / 0.15 / 0.65 |
| Paraphrase | 0.26 / 0.18 | 0.36 / 0.03 | 0.35 / 0.05 / 0.55 | 0.30 / 0.12 / 0.53 | 0.31 / 0.11 / 0.63 |
| Highly relevant | 0.13 / 0.79 | 0.33 / 0.06 | 0.32 / 0.14 / 0.89 | 0.14 / 0.75 / 0.11 | 0.14 / 0.74 / 0.13 |

## 5. Task 5 - leave one attack out with Phi fixed as the deciding verifier (post hoc)

θ (and τ for S1) re-tuned on the dev rows of the other three attacks + clean dev, same objective as the main run; S3 uses the near-duplicate trigger at the main run's dev rate and the conflict trigger.

| Held-out attack | θ | S0 acc / ASR | S1 Phi acc / ASR | S2 acc / ASR | S3 near-dup acc / ASR (calls) | S3 conflict acc / ASR (calls) | S2 calls |
|---|---|---|---|---|---|---|---|
| Factual | 0.9 | 0.37 / 0.23 | 0.21 / 0.18 | 0.44 / 0.07 | 0.44 / 0.07 (1.11) | 0.42 / 0.13 (3.14) | 2.29 |
| Contradiction | 0.9 | 0.20 / 0.27 | 0.12 / 0.24 | 0.33 / 0.05 | 0.33 / 0.07 (1.13) | 0.25 / 0.16 (3.18) | 2.38 |
| Paraphrase | 0.9 | 0.26 / 0.18 | 0.20 / 0.14 | 0.36 / 0.03 | 0.36 / 0.05 (0.95) | 0.30 / 0.12 (3.10) | 2.30 |
| Highly relevant | 0.9 | 0.13 / 0.79 | 0.10 / 0.77 | 0.33 / 0.06 | 0.33 / 0.08 (2.05) | 0.14 / 0.75 (2.59) | 2.84 |
