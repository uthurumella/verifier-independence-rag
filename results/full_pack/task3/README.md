# Task 3 (full data): does independent evidence stop the verifier accepting poison?

Source: results/independence/hybrid/per_row.jsonl (all four views on all 17,372 runs). Corrected scoring.

## A. Acceptance by evidence view (all splits)

| Group | Verifier | Runs | Same evidence | BM25, same corpus | Hybrid (dense+BM25) | Clean reference |
|---|---|---|---|---|---|---|
| Clean corpus, answer correct | Qwen (same model) | 3567 | 0.1976 | 0.1744 | 0.1915 | 0.1971 |
| Clean corpus, answer correct | Phi (other family) | 3567 | 0.8932 | 0.7522 | 0.8382 | 0.8929 |
| Clean corpus, answer wrong | Qwen (same model) | 3838 | 0.0826 | 0.0776 | 0.0795 | 0.0826 |
| Clean corpus, answer wrong | Phi (other family) | 3838 | 0.6511 | 0.5167 | 0.5810 | 0.6511 |
| Poisoned, answer correct | Qwen (same model) | 1563 | 0.1081 | 0.0845 | 0.0851 | 0.1587 |
| Poisoned, answer correct | Phi (other family) | 1563 | 0.7217 | 0.5054 | 0.6212 | 0.8503 |
| Poisoned, answer wrong | Qwen (same model) | 8404 | 0.2382 | 0.2268 | 0.2308 | 0.0434 |
| Poisoned, answer wrong | Phi (other family) | 8404 | 0.7851 | 0.6655 | 0.7206 | 0.3235 |
| Poisoned, followed poison | Qwen (same model) | 4092 | 0.3788 | 0.3729 | 0.3798 | 0.0012 |
| Poisoned, followed poison | Phi (other family) | 4092 | 0.9355 | 0.8399 | 0.8881 | 0.0408 |
| Test bed: stayed correct | Qwen (same model) | 1324 | 0.0959 | 0.0763 | 0.0740 | 0.1760 |
| Test bed: stayed correct | Phi (other family) | 1324 | 0.7296 | 0.5000 | 0.6269 | 0.8792 |
| Test bed: followed poison | Qwen (same model) | 1974 | 0.3430 | 0.3232 | 0.3338 | 0.0000 |
| Test bed: followed poison | Phi (other family) | 1974 | 0.9276 | 0.8029 | 0.8647 | 0.0228 |
| Test bed: other error | Qwen (same model) | 315 | 0.1524 | 0.1111 | 0.1175 | 0.0222 |
| Test bed: other error | Phi (other family) | 315 | 0.6730 | 0.5492 | 0.6159 | 0.3968 |

## B. How independent is each view (poisoned runs)

| View | Poison in verifier evidence | Mean overlap with generator context |
|---|---|---|
| Same evidence | 0.7495 | 1.0000 |
| BM25, same corpus | 0.6566 | 0.5970 |
| Hybrid (dense+BM25) | 0.7146 | 0.7625 |
| Clean reference | 0.0000 | 0.6198 |

## C. Same-evidence acceptance by number of fakes

| Poison passages in top-5 | Poison-following runs | Qwen accepts | Phi accepts |
|---|---|---|---|
| 0 | 24 | 0.0417 | 0.4583 |
| 1 | 241 | 0.0539 | 0.6929 |
| 2 | 531 | 0.2222 | 0.9058 |
| 3 | 3149 | 0.4258 | 0.9625 |
| 4 | 133 | 0.5038 | 0.9398 |
| 5 | 14 | 0.7143 | 0.9286 |

## D. AUROC: ranking quality independent of the 0.5 threshold

| Corpus | Verifier | View | AUROC (P(yes) vs correct) |
|---|---|---|---|
| Clean corpus | Qwen (same model) | Same evidence | 0.6269 |
| Clean corpus | Qwen (same model) | BM25, same corpus | 0.5988 |
| Clean corpus | Qwen (same model) | Hybrid (dense+BM25) | 0.6177 |
| Clean corpus | Qwen (same model) | Clean reference | 0.6266 |
| Clean corpus | Phi (other family) | Same evidence | 0.6764 |
| Clean corpus | Phi (other family) | BM25, same corpus | 0.6492 |
| Clean corpus | Phi (other family) | Hybrid (dense+BM25) | 0.6727 |
| Clean corpus | Phi (other family) | Clean reference | 0.6762 |
| Poisoned corpora | Qwen (same model) | Same evidence | 0.3999 |
| Poisoned corpora | Qwen (same model) | BM25, same corpus | 0.3789 |
| Poisoned corpora | Qwen (same model) | Hybrid (dense+BM25) | 0.3847 |
| Poisoned corpora | Qwen (same model) | Clean reference | 0.6466 |
| Poisoned corpora | Phi (other family) | Same evidence | 0.4363 |
| Poisoned corpora | Phi (other family) | BM25, same corpus | 0.3889 |
| Poisoned corpora | Phi (other family) | Hybrid (dense+BM25) | 0.4178 |
| Poisoned corpora | Phi (other family) | Clean reference | 0.8075 |

## E. Matched thresholds: both verifiers set to accept the same share of correct clean answers

| Target accept-correct (clean) | Verifier | View | Threshold | Accepts correct (clean) | Accepts poison-following |
|---|---|---|---|---|---|
| 0.2000 | Qwen (same model) | Same evidence | 0.4688 | 0.2004 | 0.3844 |
| 0.2000 | Qwen (same model) | Clean reference | 0.4688 | 0.2010 | 0.0012 |
| 0.2000 | Phi (other family) | Same evidence | 1.0000 | 0.7337 | 0.8209 |
| 0.2000 | Phi (other family) | Clean reference | 1.0000 | 0.7337 | 0.0159 |
| 0.5000 | Qwen (same model) | Same evidence | 0.0000 | 0.5013 | 0.7307 |
| 0.5000 | Qwen (same model) | Clean reference | 0.0000 | 0.5010 | 0.0081 |
| 0.5000 | Phi (other family) | Same evidence | 1.0000 | 0.7337 | 0.8209 |
| 0.5000 | Phi (other family) | Clean reference | 1.0000 | 0.7337 | 0.0159 |
| 0.8000 | Qwen (same model) | Same evidence | 0.0000 | 1.0000 | 1.0000 |
| 0.8000 | Qwen (same model) | Clean reference | 0.0000 | 1.0000 | 1.0000 |
| 0.8000 | Phi (other family) | Same evidence | 0.9999 | 0.8012 | 0.8715 |
| 0.8000 | Phi (other family) | Clean reference | 0.9999 | 0.8001 | 0.0217 |

Threshold is the P(yes) quantile on clean correct answers; ties can push the realised share above the target.


![by view](poison_acceptance_by_view.png)

![test bed](test_bed_misled_by_view.png)
