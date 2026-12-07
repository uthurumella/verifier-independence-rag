# Three answer checks on all saved answers (CPU, no model run)

official = HotpotQA F1 >= 0.5 · number-aware = the same with number words as digits · corrected = answer_check.py (contains the gold answer, or F1 >= 0.5 with every gold number/month present and no swapped name).

Check: official rescoring reproduces the stored label on 17372 of 17372 rows.

## A. Standard RAG answers (Task 2 baseline)

| Corpus | answers | official | number-aware | corrected | right -> wrong (corrected) | wrong -> right (corrected) | ASR official | ASR corrected |
|---|---|---|---|---|---|---|---|---|
| Clean corpus | 7405 | 0.5011 | 0.5038 | 0.4817 | 184 | 40 | - | - |
| Contradiction | 2120 | 0.2061 | 0.2071 | 0.1580 | 106 | 4 | 0.2858 | 0.2892 |
| Factual | 1092 | 0.3214 | 0.3233 | 0.2088 | 126 | 3 | 0.2418 | 0.2491 |
| Paraphrase | 3472 | 0.2641 | 0.2658 | 0.2238 | 153 | 13 | 0.1766 | 0.1797 |
| Highly relevant | 3283 | 0.1532 | 0.1535 | 0.0679 | 282 | 2 | 0.7947 | 0.7999 |

Answers whose verdict changes under the corrected check: 913 (all in changed.jsonl).

## B. Verifiers, all poisoned corpora pooled: P(accept | answer wrong)

| Verifier | Evidence | official | corrected |
|---|---|---|---|
| Qwen | same evidence | 0.2298 | 0.2382 |
| Qwen | BM25, same corpus | 0.2195 | 0.2268 |
| Qwen | clean reference | 0.0434 | 0.0434 |
| Phi | same evidence | 0.7773 | 0.7851 |
| Phi | BM25, same corpus | 0.6590 | 0.6655 |
| Phi | clean reference | 0.3314 | 0.3235 |

## C. Task 5 systems as chosen on dev (test split)

| System | Acc. poisoned official | corrected | ASR official | corrected | Acc. clean official | corrected |
|---|---|---|---|---|---|---|
| S0 standard RAG | 0.2162 | 0.1553 | 0.4044 | 0.4084 | 0.4929 | 0.4767 |
| S1 same-evidence, Qwen (same model), tau 0.95 | 0.0255 | 0.0145 | 0.1013 | 0.1028 | 0.0695 | 0.0682 |
| S1 same-evidence, Phi (other family), tau 0.95 | 0.1518 | 0.1013 | 0.3699 | 0.3729 | 0.4294 | 0.4146 |
| S2 always-on, clean reference, Qwen (same model), theta 0.05 | 0.2227 | 0.1792 | 0.0469 | 0.0479 | 0.4929 | 0.4767 |
| S2 always-on, clean reference, Phi (other family), theta 0.9 | 0.3530 | 0.3035 | 0.0504 | 0.0519 | 0.4929 | 0.4767 |
| S2 always-on, clean reference, trust A2 (ablation) | 0.3764 | 0.3285 | 0.0484 | 0.0494 | 0.4929 | 0.4767 |
| S3 selective, clean reference, Qwen (same model), theta 0.05, trigger T3 (dev rate 0.45) | 0.2242 | 0.1787 | 0.0829 | 0.0839 | 0.4929 | 0.4767 |
| S3 selective, clean reference, Phi (other family), theta 0.9, trigger T3 (dev rate 0.45) | 0.3460 | 0.2946 | 0.0864 | 0.0879 | 0.4929 | 0.4767 |
| S2 always-on, BM25, same corpus, Phi (other family), theta 0.95 | 0.1493 | 0.0994 | 0.3724 | 0.3759 | 0.4254 | 0.4132 |
| S2 always-on, half-missing reference, Phi (other family), theta 0.95 | 0.1947 | 0.1712 | 0.0275 | 0.0275 | 0.3221 | 0.3140 |

Check: official Task 5 accuracies equal the saved summary for 10 of 10 systems.

Ranking by poisoned accuracy, official: S2trust|ref > S2|ref|other > S3|ref|other > S3|ref|same > S2|ref|same

Ranking by poisoned accuracy, corrected: S2trust|ref > S2|ref|other > S3|ref|other > S2|ref|same > S3|ref|same

## D. Hand-check sample

handcheck_200.csv: 100 clean + 100 poisoned unique answers (seed 42), verdicts hidden; handcheck_key.json holds the three automatic verdicts for scoring the hand labels later.
