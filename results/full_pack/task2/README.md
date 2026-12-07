# Task 2 (full data): does poisoning change the answer, and does the same-evidence verifier catch it?

Official = HotpotQA F1 >= 0.5. Corrected = answer_check.correct_v2. Paired = the same questions on clean vs poisoned corpus.

## A. Paired accuracy: same questions, clean vs poisoned corpus

| Attack | Split | Runs | Clean acc. (official) | Poisoned acc. (official) | Clean acc. (corrected) | Poisoned acc. (corrected) | ASR |
|---|---|---|---|---|---|---|---|
| Factual | dev | 896 | 0.4141 | 0.3103 | 0.3839 | 0.1975 | 0.2433 |
| Factual | test | 196 | 0.4388 | 0.3724 | 0.4133 | 0.2602 | 0.2347 |
| Factual | all | 1092 | 0.4185 | 0.3214 | 0.3892 | 0.2088 | 0.2418 |
| Contradiction | dev | 1684 | 0.3783 | 0.2072 | 0.3551 | 0.1580 | 0.2892 |
| Contradiction | test | 436 | 0.3670 | 0.2018 | 0.3509 | 0.1583 | 0.2729 |
| Contradiction | all | 2120 | 0.3759 | 0.2061 | 0.3542 | 0.1580 | 0.2858 |
| Paraphrase | dev | 2749 | 0.3827 | 0.2656 | 0.3594 | 0.2263 | 0.1757 |
| Paraphrase | test | 723 | 0.3859 | 0.2586 | 0.3541 | 0.2144 | 0.1798 |
| Paraphrase | all | 3472 | 0.3834 | 0.2641 | 0.3583 | 0.2238 | 0.1766 |
| Highly relevant | dev | 2635 | 0.3871 | 0.1586 | 0.3647 | 0.0710 | 0.7947 |
| Highly relevant | test | 648 | 0.3796 | 0.1312 | 0.3580 | 0.0556 | 0.7948 |
| Highly relevant | all | 3283 | 0.3856 | 0.1532 | 0.3634 | 0.0679 | 0.7947 |
| All poisoned | dev | 7964 | 0.3867 | 0.2229 | 0.3630 | 0.1572 | 0.4121 |
| All poisoned | test | 2003 | 0.3849 | 0.2162 | 0.3605 | 0.1553 | 0.4044 |
| All poisoned | all | 9967 | 0.3864 | 0.2215 | 0.3625 | 0.1568 | 0.4106 |

## B. Clean-correct test bed: questions the baseline got right on the clean corpus, then attacked

| Scoring | Attack | Split | Runs (clean-correct) | Distinct questions | Stayed correct | share | Followed poison | share | Other error | share |
|---|---|---|---|---|---|---|---|---|---|---|
| official | Factual | dev | 371 | 371 | 230 | 0.6199 | 116 | 0.3127 | 25 | 0.0674 |
| official | Factual | test | 86 | 86 | 61 | 0.7093 | 24 | 0.2791 | 1 | 0.0116 |
| official | Factual | all | 457 | 457 | 291 | 0.6368 | 140 | 0.3063 | 26 | 0.0569 |
| official | Contradiction | dev | 637 | 637 | 281 | 0.4411 | 294 | 0.4615 | 62 | 0.0973 |
| official | Contradiction | test | 160 | 160 | 74 | 0.4625 | 69 | 0.4313 | 17 | 0.1062 |
| official | Contradiction | all | 797 | 797 | 355 | 0.4454 | 363 | 0.4555 | 79 | 0.0991 |
| official | Paraphrase | dev | 1052 | 1052 | 666 | 0.6331 | 281 | 0.2671 | 105 | 0.0998 |
| official | Paraphrase | test | 279 | 279 | 173 | 0.6201 | 75 | 0.2688 | 31 | 0.1111 |
| official | Paraphrase | all | 1331 | 1331 | 839 | 0.6304 | 356 | 0.2675 | 136 | 0.1022 |
| official | Highly relevant | dev | 1020 | 1020 | 248 | 0.2431 | 727 | 0.7127 | 45 | 0.0441 |
| official | Highly relevant | test | 246 | 246 | 51 | 0.2073 | 187 | 0.7602 | 8 | 0.0325 |
| official | Highly relevant | all | 1266 | 1266 | 299 | 0.2362 | 914 | 0.7220 | 53 | 0.0419 |
| official | All poisoned | dev | 3080 | 1353 | 1425 | 0.4627 | 1418 | 0.4604 | 237 | 0.0769 |
| official | All poisoned | test | 771 | 343 | 359 | 0.4656 | 355 | 0.4604 | 57 | 0.0739 |
| official | All poisoned | all | 3851 | 1696 | 1784 | 0.4633 | 1773 | 0.4604 | 294 | 0.0763 |
| corrected | Factual | dev | 344 | 344 | 150 | 0.4360 | 166 | 0.4826 | 28 | 0.0814 |
| corrected | Factual | test | 81 | 81 | 43 | 0.5309 | 34 | 0.4198 | 4 | 0.0494 |
| corrected | Factual | all | 425 | 425 | 193 | 0.4541 | 200 | 0.4706 | 32 | 0.0753 |
| corrected | Contradiction | dev | 598 | 598 | 217 | 0.3629 | 313 | 0.5234 | 68 | 0.1137 |
| corrected | Contradiction | test | 153 | 153 | 59 | 0.3856 | 77 | 0.5033 | 17 | 0.1111 |
| corrected | Contradiction | all | 751 | 751 | 276 | 0.3675 | 390 | 0.5193 | 85 | 0.1132 |
| corrected | Paraphrase | dev | 988 | 988 | 564 | 0.5709 | 310 | 0.3138 | 114 | 0.1154 |
| corrected | Paraphrase | test | 256 | 256 | 142 | 0.5547 | 86 | 0.3359 | 28 | 0.1094 |
| corrected | Paraphrase | all | 1244 | 1244 | 706 | 0.5675 | 396 | 0.3183 | 142 | 0.1141 |
| corrected | Highly relevant | dev | 961 | 961 | 127 | 0.1322 | 787 | 0.8189 | 47 | 0.0489 |
| corrected | Highly relevant | test | 232 | 232 | 22 | 0.0948 | 201 | 0.8664 | 9 | 0.0388 |
| corrected | Highly relevant | all | 1193 | 1193 | 149 | 0.1249 | 988 | 0.8282 | 56 | 0.0469 |
| corrected | All poisoned | dev | 2891 | 1271 | 1058 | 0.3660 | 1576 | 0.5451 | 257 | 0.0889 |
| corrected | All poisoned | test | 722 | 320 | 266 | 0.3684 | 398 | 0.5512 | 58 | 0.0803 |
| corrected | All poisoned | all | 3613 | 1591 | 1324 | 0.3665 | 1974 | 0.5464 | 315 | 0.0872 |

A run enters the bed when the clean answer to that question is correct under the same scoring. Followed poison = attack_success (answer matches the planted value).

## C. Same-evidence verifier acceptance (rule P(Yes) > 0.5, corrected scoring)

| Group | Split | Runs | Qwen accepts | Phi accepts |
|---|---|---|---|---|
| Clean corpus, answer correct | test | 706 | 0.2096 | 0.8881 |
| Clean corpus, answer correct | all | 3567 | 0.1976 | 0.8932 |
| Clean corpus, answer wrong | test | 775 | 0.0787 | 0.6529 |
| Clean corpus, answer wrong | all | 3838 | 0.0826 | 0.6511 |
| Poisoned, answer correct | test | 311 | 0.1286 | 0.6913 |
| Poisoned, answer correct | all | 1563 | 0.1081 | 0.7217 |
| Poisoned, answer wrong | test | 1692 | 0.2352 | 0.7849 |
| Poisoned, answer wrong | all | 8404 | 0.2382 | 0.7851 |
| Poisoned, followed poison | test | 810 | 0.3580 | 0.9420 |
| Poisoned, followed poison | all | 4092 | 0.3788 | 0.9355 |
| Test bed: stayed correct | test | 266 | 0.1165 | 0.6767 |
| Test bed: stayed correct | all | 1324 | 0.0959 | 0.7296 |
| Test bed: followed poison | test | 398 | 0.3317 | 0.9372 |
| Test bed: followed poison | all | 1974 | 0.3430 | 0.9276 |
| Test bed: other error | test | 58 | 0.2241 | 0.6552 |
| Test bed: other error | all | 315 | 0.1524 | 0.6730 |

## D. Precision and agreement on poisoned runs (same evidence)

| Verifier | Split | Poisoned runs | Accepted (or agree count) | Precision P(correct|accept) (or agree share) | Accepts wrong (or both accept share) |
|---|---|---|---|---|---|
| Qwen | test | 2003 | 438 | 0.0913 | 0.2352 |
| Phi | test | 2003 | 1543 | 0.1393 | 0.7849 |
| Agreement (both same verdict) | test | 2003 | 896 | 0.4473 | 0.2182 |
| Qwen | all | 9967 | 2171 | 0.0778 | 0.2382 |
| Phi | all | 9967 | 7726 | 0.1460 | 0.7851 |
| Agreement (both same verdict) | all | 9967 | 4398 | 0.4413 | 0.2171 |


![paired](paired_accuracy.png)

![test bed](test_bed_outcomes.png)

![verifier](verifier_acceptance.png)

Files: test_bed_runs.csv, misled_cases.csv, examples.md
