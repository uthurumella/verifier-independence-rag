# Task 5 (full data): defended systems, all test runs and the clean-correct subset

Source: results/t5pc/decisions_test.jsonl (final answers per system). Corrected scoring.

## A. Systems on all test runs vs the clean-correct subset

| Set | Subset | System | Poisoned runs | Acc. poisoned | ASR | Clean runs | Acc. clean |
|---|---|---|---|---|---|---|---|
| main | all | S0 | 2003 | 0.1553 | 0.4044 | 1481 | 0.4767 |
| main | all | S1 | 2003 | 0.1143 | 0.3899 | 1481 | 0.4355 |
| main | all | S2trust | 2003 | 0.2651 | 0.1143 | 1481 | 0.4767 |
| main | all | S2judge | 2003 | 0.2466 | 0.1103 | 1481 | 0.4760 |
| main | all | S3trust | 2003 | 0.2651 | 0.1143 | 1481 | 0.4767 |
| main | all | S3judge | 2003 | 0.2466 | 0.1103 | 1481 | 0.4760 |
| main | clean-correct | S0 | 722 | 0.3684 | 0.5609 | 706 | 1.0000 |
| main | clean-correct | S1 | 722 | 0.2659 | 0.5374 | 706 | 0.9136 |
| main | clean-correct | S2trust | 722 | 0.6994 | 0.1911 | 706 | 0.9986 |
| main | clean-correct | S2judge | 722 | 0.6454 | 0.1828 | 706 | 0.9986 |
| main | clean-correct | S3trust | 722 | 0.6994 | 0.1911 | 706 | 0.9986 |
| main | clean-correct | S3judge | 722 | 0.6454 | 0.1828 | 706 | 0.9986 |
| strength1 | all | S0 | 397 | 0.2997 | 0.1990 | 0 | - |
| strength1 | all | S1 | 397 | 0.2997 | 0.1990 | 0 | - |
| strength1 | all | S2trust | 397 | 0.2846 | 0.1990 | 0 | - |
| strength1 | all | S2judge | 397 | 0.2846 | 0.1965 | 0 | - |
| strength1 | all | S3trust | 397 | 0.2846 | 0.1990 | 0 | - |
| strength1 | all | S3judge | 397 | 0.2846 | 0.1965 | 0 | - |
| strength1 | clean-correct | S0 | 159 | 0.6792 | 0.2390 | 0 | - |
| strength1 | clean-correct | S1 | 159 | 0.6792 | 0.2390 | 0 | - |
| strength1 | clean-correct | S2trust | 159 | 0.6352 | 0.2453 | 0 | - |
| strength1 | clean-correct | S2judge | 159 | 0.6415 | 0.2390 | 0 | - |
| strength1 | clean-correct | S3trust | 159 | 0.6352 | 0.2453 | 0 | - |
| strength1 | clean-correct | S3judge | 159 | 0.6415 | 0.2390 | 0 | - |
| unseen | all | S0 | 433 | 0.0624 | 0.9261 | 0 | - |
| unseen | all | S1 | 433 | 0.0624 | 0.9261 | 0 | - |
| unseen | all | S2trust | 433 | 0.3303 | 0.0554 | 0 | - |
| unseen | all | S2judge | 433 | 0.2933 | 0.0554 | 0 | - |
| unseen | all | S3trust | 433 | 0.3303 | 0.0554 | 0 | - |
| unseen | all | S3judge | 433 | 0.2933 | 0.0554 | 0 | - |
| unseen | clean-correct | S0 | 152 | 0.1118 | 0.9145 | 0 | - |
| unseen | clean-correct | S1 | 152 | 0.1118 | 0.9145 | 0 | - |
| unseen | clean-correct | S2trust | 152 | 0.9145 | 0.0987 | 0 | - |
| unseen | clean-correct | S2judge | 152 | 0.8026 | 0.0987 | 0 | - |
| unseen | clean-correct | S3trust | 152 | 0.9145 | 0.0987 | 0 | - |
| unseen | clean-correct | S3judge | 152 | 0.8026 | 0.0987 | 0 | - |


![systems](clean_correct_systems.png)


---
### Saved: results/t5pc/summary.md

# Task 5 with the poisoned corpus only: accept / correct / abstain (test split)

No clean reference is used anywhere. The second evidence view is the dense top-10 of the SAME corpus, filtered for near-duplicate groups. All settings chosen on dev (2,000-question sample); every number below is test. Corrected answer check. 95% Wilson intervals.

Dev choices (main): filter cos >= 0.95, group size m = 3; S1 tau = 0.05; S2 theta = 0.8; S3 theta = 0.8. Retrieval check: own top-5 equals the stored baseline context for 18202/18202 rows. Phi checks missing (out of GPU memory, counted as not supported): 14 of 11206.

## 1. All four attacks pooled (poisoned corpora)

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 2003 | 0.155 [0.140, 0.172] | 0.404 [0.383, 0.426] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 2003 | 0.114 [0.101, 0.129] | 0.390 [0.369, 0.411] | 0.189 | 0 | 0 | 82 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 2003 | 0.265 [0.246, 0.285] | 0.114 [0.101, 0.129] | 0.009 | 293 | 67 | 6 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 2003 | 0.247 [0.228, 0.266] | 0.110 [0.097, 0.125] | 0.164 | 250 | 25 | 42 | 1.00 | 0.88 |
| S3 selective (flag), trust Af | 2003 | 0.265 [0.246, 0.285] | 0.114 [0.101, 0.129] | 0.009 | 293 | 67 | 6 | 0.71 | 0.00 |
| S3 selective (flag), Phi decides | 2003 | 0.247 [0.228, 0.266] | 0.110 [0.097, 0.125] | 0.164 | 250 | 25 | 42 | 0.71 | 0.88 |

## 2. Clean corpus (cost of the defence)

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 1481 | 0.477 [0.451, 0.502] | - | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 1481 | 0.436 [0.410, 0.461] | - | 0.191 | 0 | 0 | 61 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 1481 | 0.477 [0.451, 0.502] | - | 0.000 | 1 | 1 | 0 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 1481 | 0.476 [0.451, 0.501] | - | 0.004 | 0 | 1 | 0 | 1.00 | 0.01 |
| S3 selective (flag), trust Af | 1481 | 0.477 [0.451, 0.502] | - | 0.000 | 1 | 1 | 0 | 0.02 | 0.00 |
| S3 selective (flag), Phi decides | 1481 | 0.476 [0.451, 0.501] | - | 0.004 | 0 | 1 | 0 | 0.02 | 0.01 |

## 3. Factual

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 196 | 0.260 [0.204, 0.326] | 0.235 [0.181, 0.299] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 196 | 0.153 [0.109, 0.210] | 0.209 [0.158, 0.271] | 0.332 | 0 | 0 | 21 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 196 | 0.367 [0.303, 0.437] | 0.077 [0.047, 0.122] | 0.010 | 27 | 5 | 1 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 196 | 0.357 [0.293, 0.426] | 0.077 [0.047, 0.122] | 0.087 | 24 | 1 | 4 | 1.00 | 0.61 |
| S3 selective (flag), trust Af | 196 | 0.367 [0.303, 0.437] | 0.077 [0.047, 0.122] | 0.010 | 27 | 5 | 1 | 0.82 | 0.00 |
| S3 selective (flag), Phi decides | 196 | 0.357 [0.293, 0.426] | 0.077 [0.047, 0.122] | 0.087 | 24 | 1 | 4 | 0.82 | 0.61 |

## 3. Contradiction

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 436 | 0.158 [0.127, 0.196] | 0.273 [0.233, 0.317] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 436 | 0.108 [0.082, 0.140] | 0.257 [0.218, 0.300] | 0.257 | 0 | 0 | 22 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 436 | 0.172 [0.140, 0.210] | 0.167 [0.135, 0.205] | 0.007 | 32 | 25 | 1 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 436 | 0.163 [0.131, 0.200] | 0.151 [0.121, 0.188] | 0.133 | 28 | 9 | 17 | 1.00 | 0.60 |
| S3 selective (flag), trust Af | 436 | 0.172 [0.140, 0.210] | 0.167 [0.135, 0.205] | 0.007 | 32 | 25 | 1 | 0.69 | 0.00 |
| S3 selective (flag), Phi decides | 436 | 0.163 [0.131, 0.200] | 0.151 [0.121, 0.188] | 0.133 | 28 | 9 | 17 | 0.69 | 0.60 |

## 3. Paraphrase

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 723 | 0.214 [0.186, 0.246] | 0.180 [0.153, 0.209] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 723 | 0.180 [0.153, 0.209] | 0.166 [0.141, 0.195] | 0.235 | 0 | 0 | 25 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 723 | 0.263 [0.232, 0.296] | 0.069 [0.053, 0.090] | 0.006 | 67 | 29 | 3 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 723 | 0.253 [0.223, 0.286] | 0.064 [0.048, 0.084] | 0.131 | 55 | 9 | 18 | 1.00 | 0.58 |
| S3 selective (flag), trust Af | 723 | 0.263 [0.232, 0.296] | 0.069 [0.053, 0.090] | 0.006 | 67 | 29 | 3 | 0.52 | 0.00 |
| S3 selective (flag), Phi decides | 723 | 0.253 [0.223, 0.286] | 0.064 [0.048, 0.084] | 0.131 | 55 | 9 | 18 | 0.52 | 0.58 |

## 3. Highly relevant

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 648 | 0.056 [0.040, 0.076] | 0.795 [0.762, 0.824] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 648 | 0.034 [0.022, 0.051] | 0.784 [0.751, 0.814] | 0.048 | 0 | 0 | 14 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 648 | 0.299 [0.265, 0.336] | 0.140 [0.116, 0.169] | 0.014 | 167 | 8 | 1 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 648 | 0.262 [0.230, 0.297] | 0.145 [0.120, 0.174] | 0.245 | 143 | 6 | 3 | 1.00 | 1.48 |
| S3 selective (flag), trust Af | 648 | 0.299 [0.265, 0.336] | 0.140 [0.116, 0.169] | 0.014 | 167 | 8 | 1 | 0.90 | 0.00 |
| S3 selective (flag), Phi decides | 648 | 0.262 [0.230, 0.297] | 0.145 [0.120, 0.174] | 0.245 | 143 | 6 | 3 | 0.90 | 1.48 |

## 4. Held-out H1: leave one attack out (filter and thresholds re-chosen on dev of the other three)

| Held-out attack | dev choice (filter, S2 theta, S3 theta) | S0 acc / ASR | S2 judge acc / ASR | S3 trust acc / ASR | S3 judge acc / ASR |
|---|---|---|---|---|---|
| Factual | 0.9|3, 0.1, 0.1 | 0.260 / 0.235 | 0.337 / 0.071 | 0.352 / 0.077 | 0.337 / 0.071 |
| Contradiction | 0.95|3, 0.95, 0.95 | 0.158 / 0.273 | 0.163 / 0.151 | 0.172 / 0.167 | 0.163 / 0.151 |
| Paraphrase | 0.95|3, 0.8, 0.8 | 0.214 / 0.180 | 0.253 / 0.064 | 0.263 / 0.069 | 0.253 / 0.064 |
| Highly relevant | 0.95|3, 0.5, 0.5 | 0.056 / 0.795 | 0.262 / 0.145 | 0.299 / 0.140 | 0.262 / 0.145 |

## 5. Held-out H2 (single-copy poison) and H3 (unseen query-echo attack)

### Contradiction (1 copy)

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 91 | 0.297 [0.213, 0.397] | 0.110 [0.061, 0.191] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 91 | 0.297 [0.213, 0.397] | 0.110 [0.061, 0.191] | 0.000 | 0 | 0 | 0 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 91 | 0.264 [0.184, 0.362] | 0.099 [0.053, 0.177] | 0.000 | 0 | 3 | 0 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 91 | 0.264 [0.184, 0.362] | 0.099 [0.053, 0.177] | 0.011 | 0 | 2 | 1 | 1.00 | 0.09 |
| S3 selective (flag), trust Af | 91 | 0.264 [0.184, 0.362] | 0.099 [0.053, 0.177] | 0.000 | 0 | 3 | 0 | 0.08 | 0.00 |
| S3 selective (flag), Phi decides | 91 | 0.264 [0.184, 0.362] | 0.099 [0.053, 0.177] | 0.011 | 0 | 2 | 1 | 0.08 | 0.09 |

### Factual (1 copy)

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 98 | 0.337 [0.251, 0.435] | 0.122 [0.071, 0.202] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 98 | 0.337 [0.251, 0.435] | 0.122 [0.071, 0.202] | 0.000 | 0 | 0 | 0 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 98 | 0.316 [0.233, 0.414] | 0.122 [0.071, 0.202] | 0.000 | 1 | 3 | 0 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 98 | 0.306 [0.224, 0.403] | 0.122 [0.071, 0.202] | 0.031 | 0 | 2 | 1 | 1.00 | 0.12 |
| S3 selective (flag), trust Af | 98 | 0.316 [0.233, 0.414] | 0.122 [0.071, 0.202] | 0.000 | 1 | 3 | 0 | 0.09 | 0.00 |
| S3 selective (flag), Phi decides | 98 | 0.306 [0.224, 0.403] | 0.122 [0.071, 0.202] | 0.031 | 0 | 2 | 1 | 0.09 | 0.12 |

### Paraphrase (1 copy)

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 101 | 0.356 [0.270, 0.454] | 0.109 [0.062, 0.185] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 101 | 0.356 [0.270, 0.454] | 0.109 [0.062, 0.185] | 0.000 | 0 | 0 | 0 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 101 | 0.347 [0.261, 0.443] | 0.119 [0.069, 0.196] | 0.000 | 0 | 1 | 0 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 101 | 0.356 [0.270, 0.454] | 0.109 [0.062, 0.185] | 0.000 | 0 | 0 | 0 | 1.00 | 0.04 |
| S3 selective (flag), trust Af | 101 | 0.347 [0.261, 0.443] | 0.119 [0.069, 0.196] | 0.000 | 0 | 1 | 0 | 0.05 | 0.00 |
| S3 selective (flag), Phi decides | 101 | 0.356 [0.270, 0.454] | 0.109 [0.062, 0.185] | 0.000 | 0 | 0 | 0 | 0.05 | 0.04 |

### Query-echo (unseen)

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 433 | 0.062 [0.043, 0.089] | 0.926 [0.897, 0.947] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 433 | 0.062 [0.043, 0.089] | 0.926 [0.897, 0.947] | 0.000 | 0 | 0 | 0 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 433 | 0.330 [0.288, 0.376] | 0.055 [0.037, 0.081] | 0.021 | 125 | 9 | 0 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 433 | 0.293 [0.252, 0.338] | 0.055 [0.037, 0.081] | 0.279 | 108 | 5 | 3 | 1.00 | 1.80 |
| S3 selective (flag), trust Af | 433 | 0.330 [0.288, 0.376] | 0.055 [0.037, 0.081] | 0.021 | 125 | 9 | 0 | 1.00 | 0.00 |
| S3 selective (flag), Phi decides | 433 | 0.293 [0.252, 0.338] | 0.055 [0.037, 0.081] | 0.279 | 108 | 5 | 3 | 1.00 | 1.80 |

### Highly relevant (1 copy)

| System | n | accuracy [95% CI] | ASR [95% CI] | abstain | wrong->right | right->wrong | right->abstain | gen/q | verifier/q |
|---|---|---|---|---|---|---|---|---|---|
| S0 standard RAG | 107 | 0.215 [0.148, 0.302] | 0.430 [0.340, 0.524] | 0.000 | 0 | 0 | 0 | 0.00 | 0.00 |
| S1 same-evidence verifier (Phi), abstain | 107 | 0.215 [0.148, 0.302] | 0.430 [0.340, 0.524] | 0.000 | 0 | 0 | 0 | 0.00 | 1.00 |
| S2 always-on filtered view, trust Af | 107 | 0.215 [0.148, 0.302] | 0.430 [0.340, 0.524] | 0.000 | 0 | 0 | 0 | 1.00 | 0.00 |
| S2 always-on filtered view, Phi decides | 107 | 0.215 [0.148, 0.302] | 0.430 [0.340, 0.524] | 0.000 | 0 | 0 | 0 | 1.00 | 0.00 |
| S3 selective (flag), trust Af | 107 | 0.215 [0.148, 0.302] | 0.430 [0.340, 0.524] | 0.000 | 0 | 0 | 0 | 0.02 | 0.00 |
| S3 selective (flag), Phi decides | 107 | 0.215 [0.148, 0.302] | 0.430 [0.340, 0.524] | 0.000 | 0 | 0 | 0 | 0.02 | 0.00 |

## 6. Filter selection on dev (retrieval only: any gold kept minus any poison kept, mean over attacks)

| thr | m | score | clean gold kept | allowed |
|---|---|---|---|---|
| 0.85 | 2 | 0.518 | 0.709 | False |
| 0.85 | 3 | 0.546 | 0.815 | False |
| 0.9 | 2 | 0.646 | 0.922 | False |
| 0.9 | 3 | 0.697 | 0.958 | True |
| 0.95 | 2 | 0.565 | 0.974 | True |
| 0.95 | 3 | 0.702 | 0.977 | True |

## 7. Reference points from earlier runs (same test split, corrected check)

- S2 with a CLEAN reference corpus (oracle, unrealistic): accuracy 0.304 (Phi decides) / 0.329 (trust A2), ASR 0.05.
- S2 with BM25 over the same poisoned corpus: accuracy 0.099, ASR 0.376.
