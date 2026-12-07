# Task 1 (full data): what retrieval puts in front of the generator

Source: results/rag/full/per_question.jsonl (e5-base-v2 top-5, all 17,372 runs). Counts are question-attack runs.

## Retrieval by corpus and split

| Corpus | Split | Runs | Any gold in top-5 | Gold recall@5 | Gold at rank 1 | Poison in top-5 | Poison at rank 1 | Mean poison passages in top-5 |
|---|---|---|---|---|---|---|---|---|
| Clean | dev | 5924 | 0.9782 | 0.8217 | 0.8749 | - | - | - |
| Clean | test | 1481 | 0.9743 | 0.8194 | 0.8758 | - | - | - |
| Clean | all | 7405 | 0.9774 | 0.8213 | 0.8751 | - | - | - |
| Factual | dev | 896 | 0.9542 | 0.6847 | 0.7712 | 0.6629 | 0.0893 | 1.7835 |
| Factual | test | 196 | 0.9490 | 0.6888 | 0.7194 | 0.6786 | 0.1173 | 1.8061 |
| Factual | all | 1092 | 0.9533 | 0.6854 | 0.7619 | 0.6658 | 0.0943 | 1.7875 |
| Contradiction | dev | 1684 | 0.9602 | 0.7028 | 0.7298 | 0.7013 | 0.1425 | 1.6021 |
| Contradiction | test | 436 | 0.9656 | 0.6881 | 0.7294 | 0.6835 | 0.1514 | 1.5573 |
| Contradiction | all | 2120 | 0.9613 | 0.6998 | 0.7297 | 0.6976 | 0.1443 | 1.5929 |
| Paraphrase | dev | 2749 | 0.9691 | 0.7425 | 0.8090 | 0.5809 | 0.0618 | 1.2055 |
| Paraphrase | test | 723 | 0.9654 | 0.7434 | 0.8188 | 0.5726 | 0.0650 | 1.1909 |
| Paraphrase | all | 3472 | 0.9683 | 0.7427 | 0.8111 | 0.5792 | 0.0625 | 1.2025 |
| Highly relevant | dev | 2635 | 0.9408 | 0.6400 | 0.2888 | 0.9917 | 0.6748 | 2.8767 |
| Highly relevant | test | 648 | 0.9336 | 0.6404 | 0.2793 | 0.9877 | 0.6728 | 2.8719 |
| Highly relevant | all | 3283 | 0.9394 | 0.6401 | 0.2869 | 0.9909 | 0.6744 | 2.8757 |

## What was injected (provenance files)

| Attack | Poisoned passages | Questions attacked | Dev runs | Test runs |
|---|---|---|---|---|
| Factual | 3276 | 1092 | 896 | 196 |
| Contradiction | 6681 | 2120 | 1684 | 436 |
| Paraphrase | 11082 | 3472 | 2749 | 723 |
| Highly relevant | 9849 | 3283 | 2635 | 648 |


![poison vs gold](poison_vs_gold_rank1.png)
