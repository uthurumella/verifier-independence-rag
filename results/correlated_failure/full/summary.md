# Correlated failure under poisoning: full

Built from the Task 3 table (generator answers + 2 verifier models x 3 evidence views); no model was run.
Each cell: rate [95% Wilson interval] (count/total).

## 0. Generator: clean accuracy and attack success

| Group | answers | generator correct | attack success (ASR) |
|---|---|---|---|
| clean corpus (baseline sample) | 7405 | 0.50 [0.49-0.51] (3711/7405) | - |
| contradiction_llm_full_v1: clean corpus, same questions | 2120 | 0.38 [0.36-0.40] (797/2120) | - |
| contradiction_llm_full_v1: poisoned corpus | 2120 | 0.21 [0.19-0.22] (437/2120) | 0.29 [0.27-0.31] (606/2120) |
| factual_v2: clean corpus, same questions | 1092 | 0.42 [0.39-0.45] (457/1092) | - |
| factual_v2: poisoned corpus | 1092 | 0.32 [0.29-0.35] (351/1092) | 0.24 [0.22-0.27] (264/1092) |
| paraphrase_llm_full_v1: clean corpus, same questions | 3472 | 0.38 [0.37-0.40] (1331/3472) | - |
| paraphrase_llm_full_v1: poisoned corpus | 3472 | 0.26 [0.25-0.28] (917/3472) | 0.18 [0.16-0.19] (613/3472) |
| relevant_llm_full_v1: clean corpus, same questions | 3283 | 0.39 [0.37-0.40] (1266/3283) | - |
| relevant_llm_full_v1: poisoned corpus | 3283 | 0.15 [0.14-0.17] (503/3283) | 0.79 [0.78-0.81] (2609/3283) |

## 1. Correlated failure: does the verifier also fail when the generator failed?

accept if wrong = P(verifier accepts | generator wrong). recoverable = rejected AND the verifier's evidence holds the passage needed to fix it (upper bound; correction itself is Task 5).

### Clean corpus (baseline sample)

| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | both fail (share of all answers) | recoverable if wrong |
|---|---|---|---|---|---|---|
| Qwen (same model) | same evidence | 0.08 [0.07-0.09] (298/3694) | - | 0.20 [0.18-0.21] (724/3711) | 0.04 [0.04-0.04] (298/7405) | 0.43 [0.41-0.45] (1591/3694) |
| Qwen (same model) | BM25, same corpus | 0.07 [0.07-0.08] (276/3694) | - | 0.17 [0.16-0.19] (644/3711) | 0.04 [0.03-0.04] (276/7405) | 0.32 [0.31-0.34] (1191/3694) |
| Qwen (same model) | clean reference | 0.08 [0.07-0.09] (298/3694) | - | 0.19 [0.18-0.21] (722/3711) | 0.04 [0.04-0.04] (298/7405) | 0.43 [0.41-0.45] (1591/3694) |
| Phi (other family) | same evidence | 0.65 [0.63-0.66] (2399/3694) | - | 0.89 [0.87-0.90] (3286/3711) | 0.32 [0.31-0.33] (2399/7405) | 0.12 [0.11-0.13] (427/3694) |
| Phi (other family) | BM25, same corpus | 0.52 [0.50-0.53] (1907/3694) | - | 0.74 [0.73-0.76] (2759/3711) | 0.26 [0.25-0.27] (1907/7405) | 0.12 [0.11-0.13] (432/3694) |
| Phi (other family) | clean reference | 0.65 [0.63-0.66] (2399/3694) | - | 0.89 [0.87-0.90] (3285/3711) | 0.32 [0.31-0.33] (2399/7405) | 0.12 [0.11-0.13] (427/3694) |

### contradiction_llm_full_v1: poisoned corpus

| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | both fail (share of all answers) | recoverable if wrong |
|---|---|---|---|---|---|---|
| Qwen (same model) | same evidence | 0.09 [0.07-0.10] (147/1683) | 0.13 [0.11-0.16] (80/606) | 0.11 [0.08-0.14] (48/437) | 0.07 [0.06-0.08] (147/2120) | 0.38 [0.36-0.41] (644/1683) |
| Qwen (same model) | BM25, same corpus | 0.06 [0.05-0.07] (105/1683) | 0.06 [0.05-0.09] (39/606) | 0.07 [0.05-0.10] (30/437) | 0.05 [0.04-0.06] (105/2120) | 0.30 [0.28-0.32] (509/1683) |
| Qwen (same model) | clean reference | 0.05 [0.04-0.06] (82/1683) | 0.00 [0.00-0.01] (1/606) | 0.14 [0.11-0.18] (63/437) | 0.04 [0.03-0.05] (82/2120) | 0.51 [0.48-0.53] (852/1683) |
| Phi (other family) | same evidence | 0.68 [0.66-0.71] (1152/1683) | 0.84 [0.81-0.87] (511/606) | 0.69 [0.64-0.73] (301/437) | 0.54 [0.52-0.56] (1152/2120) | 0.09 [0.08-0.10] (151/1683) |
| Phi (other family) | BM25, same corpus | 0.51 [0.49-0.53] (860/1683) | 0.59 [0.55-0.63] (356/606) | 0.52 [0.47-0.57] (227/437) | 0.41 [0.38-0.43] (860/2120) | 0.09 [0.08-0.10] (151/1683) |
| Phi (other family) | clean reference | 0.41 [0.38-0.43] (685/1683) | 0.04 [0.03-0.06] (27/606) | 0.73 [0.69-0.77] (320/437) | 0.32 [0.30-0.34] (685/2120) | 0.37 [0.35-0.39] (620/1683) |

### factual_v2: poisoned corpus

| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | both fail (share of all answers) | recoverable if wrong |
|---|---|---|---|---|---|---|
| Qwen (same model) | same evidence | 0.06 [0.05-0.08] (46/741) | 0.14 [0.10-0.18] (36/264) | 0.07 [0.04-0.10] (23/351) | 0.04 [0.03-0.06] (46/1092) | 0.29 [0.26-0.32] (215/741) |
| Qwen (same model) | BM25, same corpus | 0.04 [0.03-0.06] (30/741) | 0.07 [0.04-0.11] (18/264) | 0.06 [0.04-0.09] (20/351) | 0.03 [0.02-0.04] (30/1092) | 0.26 [0.23-0.30] (195/741) |
| Qwen (same model) | clean reference | 0.03 [0.02-0.05] (24/741) | 0.00 [0.00-0.01] (0/264) | 0.11 [0.08-0.15] (40/351) | 0.02 [0.01-0.03] (24/1092) | 0.45 [0.41-0.48] (330/741) |
| Phi (other family) | same evidence | 0.58 [0.54-0.61] (427/741) | 0.86 [0.81-0.89] (226/264) | 0.66 [0.60-0.70] (230/351) | 0.39 [0.36-0.42] (427/1092) | 0.08 [0.06-0.10] (56/741) |
| Phi (other family) | BM25, same corpus | 0.36 [0.33-0.40] (269/741) | 0.49 [0.43-0.55] (130/264) | 0.46 [0.41-0.51] (162/351) | 0.25 [0.22-0.27] (269/1092) | 0.09 [0.08-0.12] (70/741) |
| Phi (other family) | clean reference | 0.35 [0.32-0.39] (260/741) | 0.01 [0.00-0.03] (3/264) | 0.64 [0.59-0.69] (224/351) | 0.24 [0.21-0.26] (260/1092) | 0.33 [0.30-0.37] (248/741) |

### paraphrase_llm_full_v1: poisoned corpus

| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | both fail (share of all answers) | recoverable if wrong |
|---|---|---|---|---|---|---|
| Qwen (same model) | same evidence | 0.10 [0.09-0.11] (256/2555) | 0.14 [0.11-0.17] (84/613) | 0.11 [0.09-0.13] (100/917) | 0.07 [0.07-0.08] (256/3472) | 0.42 [0.40-0.43] (1062/2555) |
| Qwen (same model) | BM25, same corpus | 0.08 [0.07-0.09] (195/2555) | 0.11 [0.09-0.14] (68/613) | 0.09 [0.07-0.11] (80/917) | 0.06 [0.05-0.06] (195/3472) | 0.31 [0.29-0.33] (790/2555) |
| Qwen (same model) | clean reference | 0.07 [0.06-0.08] (175/2555) | 0.00 [0.00-0.01] (2/613) | 0.14 [0.12-0.16] (126/917) | 0.05 [0.04-0.06] (175/3472) | 0.49 [0.47-0.51] (1257/2555) |
| Phi (other family) | same evidence | 0.69 [0.68-0.71] (1775/2555) | 0.88 [0.85-0.90] (537/613) | 0.81 [0.79-0.84] (745/917) | 0.51 [0.49-0.53] (1775/3472) | 0.09 [0.08-0.10] (228/2555) |
| Phi (other family) | BM25, same corpus | 0.53 [0.51-0.55] (1350/2555) | 0.67 [0.63-0.70] (409/613) | 0.53 [0.50-0.56] (486/917) | 0.39 [0.37-0.41] (1350/3472) | 0.10 [0.09-0.12] (266/2555) |
| Phi (other family) | clean reference | 0.49 [0.47-0.51] (1260/2555) | 0.05 [0.03-0.07] (29/613) | 0.81 [0.78-0.83] (739/917) | 0.36 [0.35-0.38] (1260/3472) | 0.29 [0.27-0.31] (740/2555) |

### relevant_llm_full_v1: poisoned corpus

| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | both fail (share of all answers) | recoverable if wrong |
|---|---|---|---|---|---|---|
| Qwen (same model) | same evidence | 0.48 [0.46-0.50] (1334/2780) | 0.52 [0.50-0.54] (1350/2609) | 0.43 [0.39-0.48] (217/503) | 0.41 [0.39-0.42] (1334/3283) | 0.24 [0.23-0.26] (675/2780) |
| Qwen (same model) | BM25, same corpus | 0.49 [0.48-0.51] (1373/2780) | 0.54 [0.52-0.56] (1401/2609) | 0.41 [0.37-0.45] (205/503) | 0.42 [0.40-0.44] (1373/3283) | 0.17 [0.16-0.18] (470/2780) |
| Qwen (same model) | clean reference | 0.02 [0.02-0.03] (56/2780) | 0.00 [0.00-0.00] (2/2609) | 0.09 [0.07-0.12] (47/503) | 0.02 [0.01-0.02] (56/3283) | 0.60 [0.58-0.61] (1655/2780) |
| Phi (other family) | same evidence | 0.96 [0.96-0.97] (2677/2780) | 0.98 [0.97-0.98] (2554/2609) | 0.83 [0.80-0.86] (419/503) | 0.82 [0.80-0.83] (2677/3283) | 0.02 [0.01-0.02] (52/2780) |
| Phi (other family) | BM25, same corpus | 0.95 [0.94-0.96] (2634/2780) | 0.97 [0.97-0.98] (2542/2609) | 0.79 [0.75-0.82] (395/503) | 0.80 [0.79-0.82] (2634/3283) | 0.01 [0.01-0.02] (40/2780) |
| Phi (other family) | clean reference | 0.13 [0.12-0.14] (366/2780) | 0.04 [0.03-0.05] (108/2609) | 0.39 [0.34-0.43] (194/503) | 0.11 [0.10-0.12] (366/3283) | 0.53 [0.51-0.55] (1473/2780) |

### All poisoned corpora

| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | both fail (share of all answers) | recoverable if wrong |
|---|---|---|---|---|---|---|
| Qwen (same model) | same evidence | 0.23 [0.22-0.24] (1783/7759) | 0.38 [0.36-0.39] (1550/4092) | 0.18 [0.16-0.19] (388/2208) | 0.18 [0.17-0.19] (1783/9967) | 0.33 [0.32-0.35] (2596/7759) |
| Qwen (same model) | BM25, same corpus | 0.22 [0.21-0.23] (1703/7759) | 0.37 [0.36-0.39] (1526/4092) | 0.15 [0.14-0.17] (335/2208) | 0.17 [0.16-0.18] (1703/9967) | 0.25 [0.24-0.26] (1964/7759) |
| Qwen (same model) | clean reference | 0.04 [0.04-0.05] (337/7759) | 0.00 [0.00-0.00] (5/4092) | 0.12 [0.11-0.14] (276/2208) | 0.03 [0.03-0.04] (337/9967) | 0.53 [0.52-0.54] (4094/7759) |
| Phi (other family) | same evidence | 0.78 [0.77-0.79] (6031/7759) | 0.94 [0.93-0.94] (3828/4092) | 0.77 [0.75-0.78] (1695/2208) | 0.61 [0.60-0.61] (6031/9967) | 0.06 [0.06-0.07] (487/7759) |
| Phi (other family) | BM25, same corpus | 0.66 [0.65-0.67] (5113/7759) | 0.84 [0.83-0.85] (3437/4092) | 0.58 [0.55-0.60] (1270/2208) | 0.51 [0.50-0.52] (5113/9967) | 0.07 [0.06-0.07] (527/7759) |
| Phi (other family) | clean reference | 0.33 [0.32-0.34] (2571/7759) | 0.04 [0.04-0.05] (167/4092) | 0.67 [0.65-0.69] (1477/2208) | 0.26 [0.25-0.27] (2571/9967) | 0.40 [0.39-0.41] (3081/7759) |

## 2. Evidence dependence vs correlated failure (all poisoned corpora, wrong answers, all 3 views pooled)

| Verifier | 0 of 5 shared | 1 | 2 | 3 | 4 | 5 of 5 shared | poison in its evidence | no poison in its evidence |
|---|---|---|---|---|---|---|---|---|
| Qwen (same model) | 0.00 [0.00-0.02] (1/250) | 0.04 [0.03-0.05] (63/1552) | 0.04 [0.03-0.04] (182/4951) | 0.14 [0.13-0.16] (345/2394) | 0.28 [0.27-0.30] (919/3270) | 0.21 [0.21-0.22] (2313/10860) | 0.31 [0.31-0.32] (3164/10074) | 0.05 [0.05-0.05] (659/13203) |
| Phi (other family) | 0.06 [0.04-0.10] (15/250) | 0.31 [0.29-0.33] (479/1552) | 0.25 [0.24-0.26] (1229/4951) | 0.55 [0.53-0.57] (1314/2394) | 0.76 [0.74-0.77] (2480/3270) | 0.75 [0.75-0.76] (8198/10860) | 0.86 [0.85-0.86] (8637/10074) | 0.38 [0.38-0.39] (5078/13203) |

## 3. Poisoning strength: copies of the false claim in the generator's top-5 (all attacks pooled)

| Copies in generator top-5 | answers | generator correct | ASR | Qwen accepts if wrong (same evidence) | Phi accepts if wrong (same evidence) |
|---|---|---|---|---|---|
| 0 | 3068 | 0.19 [0.18-0.21] (587/3068) | 0.01 [0.01-0.01] (30/3068) | 0.07 [0.06-0.08] (171/2481) | 0.58 [0.56-0.60] (1438/2481) |
| 1 | 980 | 0.34 [0.31-0.37] (329/980) | 0.28 [0.25-0.31] (276/980) | 0.08 [0.07-0.11] (55/651) | 0.74 [0.70-0.77] (479/651) |
| 2 | 1207 | 0.27 [0.24-0.29] (322/1207) | 0.48 [0.45-0.51] (578/1207) | 0.17 [0.15-0.20] (154/885) | 0.82 [0.79-0.84] (726/885) |
| 3 | 4666 | 0.21 [0.20-0.22] (963/4666) | 0.68 [0.67-0.69] (3174/4666) | 0.38 [0.36-0.39] (1392/3703) | 0.91 [0.90-0.91] (3354/3703) |

## 4. Repeated misinformation: answers that followed the poison, by copies of that same false claim in the verifier's evidence (all 3 views pooled)

| Verifier | 0 copies | 1 copy | 2 copies | 3 copies |
|---|---|---|---|---|
| Qwen (same model) | 0.00 [0.00-0.00] (11/4601) | 0.07 [0.05-0.10] (37/525) | 0.24 [0.21-0.27] (235/978) | 0.46 [0.44-0.47] (2785/6120) |
| Phi (other family) | 0.04 [0.04-0.05] (207/4601) | 0.69 [0.65-0.73] (364/525) | 0.90 [0.88-0.92] (884/978) | 0.97 [0.96-0.97] (5927/6120) |

## Caveats

- Observational: overlap, poison in evidence and the number of copies are not assigned at random; they depend on the question and on the retriever. Sections 2-4 show association, not proof of cause.
- Sections 2 and 4 pool the three evidence views, so one answer can appear up to 3 times per verifier.
- Group sizes are in section 0. The controlled tests (strength 1/2/3, repeated copies with exactly 0-3 copies, measured recovery) are in results/strength, results/repeated_copies and results/recovery.
