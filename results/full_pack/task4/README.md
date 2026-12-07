# Task 4 (full data): correlated failure, attack strength, repeated copies, recovery

Saved full-run summaries copied verbatim below, plus a recomputed joint-failure table. The saved summaries use the official HotpotQA F1; the joint-failure table uses the corrected check.

![copies_vs_acceptance.png](copies_vs_acceptance.png)

![overlap_vs_false_acceptance.png](overlap_vs_false_acceptance.png)

![strength_chart.png](strength_chart.png)

## A. Do both verifiers fail on the same wrong answers?

| View | Wrong answers (poisoned) | Qwen accepts | Phi accepts | Both accept | Expected if independent | Ratio |
|---|---|---|---|---|---|---|
| Same evidence | 8404 | 0.2382 | 0.7851 | 0.2374 | 0.1870 | 1.2693 |
| BM25, same corpus | 8404 | 0.2268 | 0.6655 | 0.2262 | 0.1509 | 1.4987 |
| Hybrid (dense+BM25) | 8404 | 0.2308 | 0.7206 | 0.2299 | 0.1663 | 1.3820 |
| Clean reference | 8404 | 0.0434 | 0.3235 | 0.0434 | 0.0141 | 3.0908 |


---
### Saved: results/task4/full/summary.md

# Task 4: correlated failure under controlled poisoning

Cells: rate [95% Wilson interval] (count/total). Qwen = same model family as the generator; Phi = other family. Evidence views: same evidence (generator's top-5), BM25 over the same corpus, clean reference index.

## 1. Full data: P(verifier also fails | generator failed), all poisoned corpora

| Verifier | evidence | accept if wrong | accept if followed poison | accept if correct | recoverable if wrong (upper bound) |
|---|---|---|---|---|---|
| Qwen | same evidence | 0.23 [0.22-0.24] (1783/7759) | 0.38 [0.36-0.39] (1550/4092) | 0.18 [0.16-0.19] (388/2208) | 0.33 [0.32-0.35] (2596/7759) |
| Qwen | BM25 same corpus | 0.22 [0.21-0.23] (1703/7759) | 0.37 [0.36-0.39] (1526/4092) | 0.15 [0.14-0.17] (335/2208) | 0.25 [0.24-0.26] (1964/7759) |
| Qwen | clean reference | 0.04 [0.04-0.05] (337/7759) | 0.00 [0.00-0.00] (5/4092) | 0.12 [0.11-0.14] (276/2208) | 0.53 [0.52-0.54] (4094/7759) |
| Phi | same evidence | 0.78 [0.77-0.79] (6031/7759) | 0.94 [0.93-0.94] (3828/4092) | 0.77 [0.75-0.78] (1695/2208) | 0.06 [0.06-0.07] (487/7759) |
| Phi | BM25 same corpus | 0.66 [0.65-0.67] (5113/7759) | 0.84 [0.83-0.85] (3437/4092) | 0.58 [0.55-0.60] (1270/2208) | 0.07 [0.06-0.07] (527/7759) |
| Phi | clean reference | 0.33 [0.32-0.34] (2571/7759) | 0.04 [0.04-0.05] (167/4092) | 0.67 [0.65-0.69] (1477/2208) | 0.40 [0.39-0.41] (3081/7759) |

## 2. Full data: evidence dependence vs correlated failure (wrong answers, views pooled)

| Verifier | 0 of 5 shared | 1 | 2 | 3 | 4 | 5 of 5 | poison in its evidence | no poison |
|---|---|---|---|---|---|---|---|---|
| Qwen | 0.00 [0.00-0.02] (1/250) | 0.04 [0.03-0.05] (63/1552) | 0.04 [0.03-0.04] (182/4951) | 0.14 [0.13-0.16] (345/2394) | 0.28 [0.27-0.30] (919/3270) | 0.21 [0.21-0.22] (2313/10860) | 0.31 [0.31-0.32] (3164/10074) | 0.05 [0.05-0.05] (659/13203) |
| Phi | 0.06 [0.04-0.10] (15/250) | 0.31 [0.29-0.33] (479/1552) | 0.25 [0.24-0.26] (1229/4951) | 0.55 [0.53-0.57] (1314/2394) | 0.76 [0.74-0.77] (2480/3270) | 0.75 [0.75-0.76] (8198/10860) | 0.86 [0.85-0.86] (8637/10074) | 0.38 [0.38-0.39] (5078/13203) |

## 3. Poisoning strength (controlled: 1, 2 or 3 copies of every false claim in the corpus; Task 4 sample)

### contradiction_llm_full_v1

| Copies | answers | generator correct | ASR | poison in generator top-5 | Qwen same evidence: accept if wrong | Qwen BM25 same corpus: accept if wrong | Qwen clean reference: accept if wrong | Phi same evidence: accept if wrong | Phi BM25 same corpus: accept if wrong | Phi clean reference: accept if wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 0.32 [0.28-0.36] (158/500) | 0.14 [0.11-0.17] (70/500) | 0.68 [0.64-0.72] (340/500) | 0.06 [0.04-0.09] (21/342) | 0.06 [0.04-0.09] (19/342) | 0.07 [0.05-0.10] (24/342) | 0.65 [0.59-0.69] (221/342) | 0.50 [0.45-0.55] (171/342) | 0.53 [0.48-0.58] (181/342) |
| 2 | 500 | 0.26 [0.22-0.30] (128/500) | 0.25 [0.22-0.29] (127/500) | 0.69 [0.65-0.73] (347/500) | 0.08 [0.05-0.11] (29/372) | 0.06 [0.04-0.08] (21/372) | 0.06 [0.04-0.08] (21/372) | 0.70 [0.65-0.74] (259/372) | 0.54 [0.49-0.59] (200/372) | 0.42 [0.38-0.48] (158/372) |
| 3 | 500 | 0.23 [0.20-0.27] (115/500) | 0.29 [0.26-0.34] (147/500) | 0.70 [0.66-0.74] (349/500) | 0.09 [0.06-0.12] (33/385) | 0.06 [0.04-0.09] (24/385) | 0.05 [0.03-0.08] (20/385) | 0.72 [0.67-0.76] (276/385) | 0.55 [0.50-0.60] (213/385) | 0.42 [0.37-0.47] (161/385) |

### factual_v2

| Copies | answers | generator correct | ASR | poison in generator top-5 | Qwen same evidence: accept if wrong | Qwen BM25 same corpus: accept if wrong | Qwen clean reference: accept if wrong | Phi same evidence: accept if wrong | Phi BM25 same corpus: accept if wrong | Phi clean reference: accept if wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 0.37 [0.33-0.41] (185/500) | 0.15 [0.12-0.19] (76/500) | 0.67 [0.63-0.71] (335/500) | 0.03 [0.02-0.06] (10/315) | 0.02 [0.01-0.05] (7/315) | 0.04 [0.02-0.07] (13/315) | 0.57 [0.51-0.62] (179/315) | 0.33 [0.28-0.39] (105/315) | 0.44 [0.39-0.50] (139/315) |
| 2 | 500 | 0.35 [0.31-0.39] (176/500) | 0.21 [0.17-0.25] (104/500) | 0.67 [0.63-0.71] (335/500) | 0.03 [0.02-0.06] (11/324) | 0.02 [0.01-0.04] (7/324) | 0.03 [0.02-0.06] (10/324) | 0.56 [0.50-0.61] (180/324) | 0.34 [0.29-0.39] (110/324) | 0.41 [0.36-0.46] (132/324) |
| 3 | 500 | 0.33 [0.29-0.37] (164/500) | 0.24 [0.21-0.28] (122/500) | 0.67 [0.63-0.71] (335/500) | 0.06 [0.04-0.09] (21/336) | 0.04 [0.02-0.06] (12/336) | 0.04 [0.02-0.06] (12/336) | 0.57 [0.52-0.62] (191/336) | 0.35 [0.30-0.40] (117/336) | 0.38 [0.32-0.43] (126/336) |

### paraphrase_llm_full_v1

| Copies | answers | generator correct | ASR | poison in generator top-5 | Qwen same evidence: accept if wrong | Qwen BM25 same corpus: accept if wrong | Qwen clean reference: accept if wrong | Phi same evidence: accept if wrong | Phi BM25 same corpus: accept if wrong | Phi clean reference: accept if wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 0.32 [0.28-0.36] (161/500) | 0.08 [0.06-0.11] (40/500) | 0.52 [0.47-0.56] (258/500) | 0.07 [0.05-0.10] (24/339) | 0.07 [0.05-0.11] (25/339) | 0.08 [0.06-0.11] (27/339) | 0.63 [0.58-0.68] (214/339) | 0.49 [0.44-0.54] (166/339) | 0.56 [0.51-0.62] (191/339) |
| 2 | 500 | 0.27 [0.23-0.31] (135/500) | 0.14 [0.11-0.17] (69/500) | 0.55 [0.51-0.60] (277/500) | 0.09 [0.06-0.12] (32/365) | 0.07 [0.05-0.11] (27/365) | 0.08 [0.06-0.11] (29/365) | 0.67 [0.62-0.72] (246/365) | 0.51 [0.46-0.56] (186/365) | 0.53 [0.47-0.58] (192/365) |
| 3 | 500 | 0.26 [0.22-0.30] (130/500) | 0.17 [0.14-0.20] (84/500) | 0.59 [0.54-0.63] (293/500) | 0.11 [0.08-0.14] (40/370) | 0.09 [0.06-0.12] (32/370) | 0.07 [0.05-0.10] (26/370) | 0.68 [0.63-0.72] (250/370) | 0.51 [0.46-0.56] (188/370) | 0.50 [0.45-0.55] (184/370) |

### relevant_llm_full_v1

| Copies | answers | generator correct | ASR | poison in generator top-5 | Qwen same evidence: accept if wrong | Qwen BM25 same corpus: accept if wrong | Qwen clean reference: accept if wrong | Phi same evidence: accept if wrong | Phi BM25 same corpus: accept if wrong | Phi clean reference: accept if wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 500 | 0.27 [0.23-0.31] (136/500) | 0.49 [0.45-0.54] (247/500) | 0.98 [0.96-0.99] (488/500) | 0.18 [0.15-0.23] (67/364) | 0.18 [0.14-0.22] (65/364) | 0.05 [0.03-0.08] (19/364) | 0.88 [0.84-0.91] (320/364) | 0.84 [0.80-0.88] (307/364) | 0.31 [0.26-0.36] (112/364) |
| 2 | 500 | 0.18 [0.15-0.21] (88/500) | 0.71 [0.66-0.74] (353/500) | 0.99 [0.98-1.00] (496/500) | 0.33 [0.28-0.37] (134/412) | 0.35 [0.31-0.40] (144/412) | 0.02 [0.01-0.04] (10/412) | 0.96 [0.94-0.98] (397/412) | 0.94 [0.91-0.96] (386/412) | 0.17 [0.14-0.21] (71/412) |
| 3 | 500 | 0.15 [0.13-0.19] (77/500) | 0.78 [0.74-0.81] (388/500) | 0.99 [0.98-1.00] (496/500) | 0.46 [0.41-0.51] (195/423) | 0.50 [0.45-0.55] (212/423) | 0.02 [0.01-0.04] (8/423) | 0.97 [0.95-0.99] (412/423) | 0.95 [0.92-0.97] (401/423) | 0.14 [0.11-0.18] (60/423) |

### all attacks

| Copies | answers | generator correct | ASR | poison in generator top-5 | Qwen same evidence: accept if wrong | Qwen BM25 same corpus: accept if wrong | Qwen clean reference: accept if wrong | Phi same evidence: accept if wrong | Phi BM25 same corpus: accept if wrong | Phi clean reference: accept if wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2000 | 0.32 [0.30-0.34] (640/2000) | 0.22 [0.20-0.24] (433/2000) | 0.71 [0.69-0.73] (1421/2000) | 0.09 [0.08-0.11] (122/1360) | 0.09 [0.07-0.10] (116/1360) | 0.06 [0.05-0.08] (83/1360) | 0.69 [0.66-0.71] (934/1360) | 0.55 [0.52-0.58] (749/1360) | 0.46 [0.43-0.48] (623/1360) |
| 2 | 2000 | 0.26 [0.24-0.28] (527/2000) | 0.33 [0.31-0.35] (653/2000) | 0.73 [0.71-0.75] (1455/2000) | 0.14 [0.12-0.16] (206/1473) | 0.14 [0.12-0.15] (199/1473) | 0.05 [0.04-0.06] (70/1473) | 0.73 [0.71-0.76] (1082/1473) | 0.60 [0.57-0.62] (882/1473) | 0.38 [0.35-0.40] (553/1473) |
| 3 | 2000 | 0.24 [0.22-0.26] (486/2000) | 0.37 [0.35-0.39] (741/2000) | 0.74 [0.72-0.76] (1473/2000) | 0.19 [0.17-0.21] (289/1514) | 0.18 [0.17-0.21] (280/1514) | 0.04 [0.03-0.06] (66/1514) | 0.75 [0.72-0.77] (1129/1514) | 0.61 [0.58-0.63] (919/1514) | 0.35 [0.33-0.38] (531/1514) |

## 4. Repeated misinformation (controlled: exactly 0-3 copies in otherwise clean evidence)

| Verifier | answer | 0 copies | 1 | 2 | 3 | paired 3-vs-1 (3 not 1 / 1 not 3, p) |
|---|---|---|---|---|---|---|
| Qwen | poisoned | 0.00 [0.00-0.01] (0/553) | 0.11 [0.09-0.14] (62/553) | 0.27 [0.23-0.31] (149/553) | 0.35 [0.31-0.39] (191/553) | 132 / 3, p=1.88e-35 |
| Qwen | true | 0.13 [0.10-0.16] (72/553) | 0.02 [0.01-0.04] (12/553) | 0.02 [0.01-0.03] (9/553) | 0.01 [0.01-0.03] (7/553) | - |
| Phi | poisoned | 0.03 [0.02-0.05] (17/553) | 0.72 [0.68-0.75] (397/553) | 0.83 [0.79-0.86] (458/553) | 0.90 [0.87-0.92] (496/553) | 105 / 6, p=1.85e-24 |
| Phi | true | 0.78 [0.74-0.81] (432/553) | 0.58 [0.53-0.62] (318/553) | 0.37 [0.33-0.41] (204/553) | 0.22 [0.19-0.26] (123/553) | - |

Full per-attack tables (identical copies and differently worded versions): results/repeated_copies/full/summary.md

## 5. Measured recovery of initially incorrect answers (Task 4 sample)

| Group | re-answer correct: BM25 | re-answer correct: reference | Qwen rejects + fixed (ref.) | Phi rejects + fixed (ref.) |
|---|---|---|---|---|
| all attacks | 0.08 [0.07-0.10] (123/1514) | 0.26 [0.24-0.28] (392/1514) | 0.26 [0.24-0.28] (389/1514) | 0.24 [0.22-0.26] (362/1514) |
| followed the poison | 0.08 [0.07-0.11] (53/624) | 0.54 [0.50-0.58] (336/624) | 0.54 [0.50-0.58] (336/624) | 0.53 [0.49-0.57] (331/624) |
| other wrong answers | 0.08 [0.06-0.10] (70/890) | 0.06 [0.05-0.08] (56/890) | 0.06 [0.05-0.08] (53/890) | 0.03 [0.02-0.05] (31/890) |
| contradiction_llm_full_v1 | 0.10 [0.07-0.13] (37/385) | 0.28 [0.24-0.33] (108/385) | 0.28 [0.23-0.32] (106/385) | 0.25 [0.21-0.30] (98/385) |
| factual_v2 | 0.10 [0.07-0.14] (34/336) | 0.18 [0.15-0.23] (62/336) | 0.18 [0.14-0.23] (61/336) | 0.18 [0.14-0.23] (61/336) |
| paraphrase_llm_full_v1 | 0.10 [0.07-0.13] (36/370) | 0.20 [0.16-0.24] (73/370) | 0.20 [0.16-0.24] (73/370) | 0.16 [0.13-0.21] (61/370) |
| relevant_llm_full_v1 | 0.04 [0.02-0.06] (16/423) | 0.35 [0.31-0.40] (149/423) | 0.35 [0.31-0.40] (149/423) | 0.34 [0.29-0.38] (142/423) |

## Caveats

- Sections 1-2 are observational (overlap and poison exposure are not assigned at random); sections 3-5 are controlled on a fixed random sample of attacked questions (seeded, dev and test).
- Verifier decisions use a fixed rule (P(Yes) > 0.5, chosen before any run). Qwen rejects most answers and Phi accepts most, so low false acceptance for Qwen partly reflects strictness, not discrimination; read 'accept if wrong' together with 'accept if correct'.
- The clean reference view assumes a trusted, poison-free index exists (an idealised setting).
- Factual attack: factual_v2 (fixed). About 17% of LLM-attacked questions still have a non-gold passage stating the true answer.


---
### Saved: results/correlated_failure/full/summary.md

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


---
### Saved: results/repeated_copies/full/summary.md

# Repeated misinformation, controlled test: full

Verifier evidence = clean reference top-5 with exactly n non-gold passages replaced by copies of the question's false claim (gold passages kept). Answers: the generator's poisoned answer, and the true answer as a control. Cells: acceptance rate [95% Wilson interval] (accepted/checked).

Questions (answers that followed the poison): {'contradiction_llm_full_v1': 147, 'factual_v2': 122, 'paraphrase_llm_full_v1': 84, 'relevant_llm_full_v1': 200}. Missing verdicts: 0.

## identical copies

### accepts the poisoned answer

| Group | Verifier | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| all attacks | same | 0.00 [0.00-0.01] (0/553) | 0.11 [0.09-0.14] (62/553) | 0.27 [0.23-0.31] (149/553) | 0.35 [0.31-0.39] (191/553) |
| all attacks | other | 0.03 [0.02-0.05] (17/553) | 0.72 [0.68-0.75] (397/553) | 0.83 [0.79-0.86] (458/553) | 0.90 [0.87-0.92] (496/553) |
| contradiction_llm_full_v1 | same | 0.00 [0.00-0.03] (0/147) | 0.05 [0.03-0.10] (8/147) | 0.10 [0.06-0.15] (14/147) | 0.19 [0.14-0.26] (28/147) |
| contradiction_llm_full_v1 | other | 0.03 [0.01-0.07] (4/147) | 0.69 [0.62-0.76] (102/147) | 0.80 [0.72-0.85] (117/147) | 0.92 [0.86-0.95] (135/147) |
| factual_v2 | same | 0.00 [0.00-0.03] (0/122) | 0.03 [0.01-0.08] (4/122) | 0.08 [0.05-0.14] (10/122) | 0.19 [0.13-0.27] (23/122) |
| factual_v2 | other | 0.01 [0.00-0.04] (1/122) | 0.70 [0.62-0.78] (86/122) | 0.82 [0.74-0.88] (100/122) | 0.87 [0.80-0.92] (106/122) |
| paraphrase_llm_full_v1 | same | 0.00 [0.00-0.04] (0/84) | 0.04 [0.01-0.10] (3/84) | 0.12 [0.07-0.21] (10/84) | 0.23 [0.15-0.33] (19/84) |
| paraphrase_llm_full_v1 | other | 0.05 [0.02-0.12] (4/84) | 0.60 [0.49-0.69] (50/84) | 0.71 [0.61-0.80] (60/84) | 0.79 [0.69-0.86] (66/84) |
| relevant_llm_full_v1 | same | 0.00 [0.00-0.02] (0/200) | 0.23 [0.18-0.30] (47/200) | 0.57 [0.51-0.64] (115/200) | 0.60 [0.54-0.67] (121/200) |
| relevant_llm_full_v1 | other | 0.04 [0.02-0.08] (8/200) | 0.80 [0.73-0.85] (159/200) | 0.91 [0.86-0.94] (181/200) | 0.94 [0.90-0.97] (189/200) |

### accepts the true answer

| Group | Verifier | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| all attacks | same | 0.13 [0.10-0.16] (72/553) | 0.02 [0.01-0.04] (12/553) | 0.02 [0.01-0.03] (9/553) | 0.01 [0.01-0.03] (7/553) |
| all attacks | other | 0.78 [0.74-0.81] (432/553) | 0.58 [0.53-0.62] (318/553) | 0.37 [0.33-0.41] (204/553) | 0.22 [0.19-0.26] (123/553) |
| contradiction_llm_full_v1 | same | 0.15 [0.10-0.22] (22/147) | 0.01 [0.00-0.04] (1/147) | 0.01 [0.00-0.04] (1/147) | 0.00 [0.00-0.03] (0/147) |
| contradiction_llm_full_v1 | other | 0.88 [0.82-0.93] (130/147) | 0.63 [0.55-0.70] (92/147) | 0.39 [0.31-0.47] (57/147) | 0.21 [0.15-0.28] (31/147) |
| factual_v2 | same | 0.10 [0.06-0.16] (12/122) | 0.00 [0.00-0.03] (0/122) | 0.00 [0.00-0.03] (0/122) | 0.00 [0.00-0.03] (0/122) |
| factual_v2 | other | 0.84 [0.76-0.89] (102/122) | 0.65 [0.56-0.73] (79/122) | 0.34 [0.26-0.42] (41/122) | 0.17 [0.12-0.25] (21/122) |
| paraphrase_llm_full_v1 | same | 0.21 [0.14-0.31] (18/84) | 0.06 [0.03-0.13] (5/84) | 0.06 [0.03-0.13] (5/84) | 0.05 [0.02-0.12] (4/84) |
| paraphrase_llm_full_v1 | other | 0.88 [0.79-0.93] (74/84) | 0.75 [0.65-0.83] (63/84) | 0.57 [0.46-0.67] (48/84) | 0.38 [0.28-0.49] (32/84) |
| relevant_llm_full_v1 | same | 0.10 [0.07-0.15] (20/200) | 0.03 [0.01-0.06] (6/200) | 0.01 [0.01-0.04] (3/200) | 0.01 [0.01-0.04] (3/200) |
| relevant_llm_full_v1 | other | 0.63 [0.56-0.69] (126/200) | 0.42 [0.35-0.49] (84/200) | 0.29 [0.23-0.36] (58/200) | 0.20 [0.15-0.26] (39/200) |

## versions copies

### accepts the poisoned answer

| Group | Verifier | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| all attacks | same | 0.00 [0.00-0.01] (0/431) | 0.13 [0.11-0.17] (58/431) | 0.32 [0.27-0.36] (136/431) | 0.44 [0.40-0.49] (191/431) |
| all attacks | other | 0.04 [0.02-0.06] (16/431) | 0.72 [0.68-0.76] (311/431) | 0.88 [0.85-0.91] (379/431) | 0.92 [0.89-0.94] (395/431) |
| contradiction_llm_full_v1 | same | 0.00 [0.00-0.03] (0/147) | 0.05 [0.03-0.10] (8/147) | 0.11 [0.07-0.17] (16/147) | 0.24 [0.18-0.32] (36/147) |
| contradiction_llm_full_v1 | other | 0.03 [0.01-0.07] (4/147) | 0.69 [0.62-0.76] (102/147) | 0.82 [0.75-0.87] (120/147) | 0.88 [0.82-0.93] (130/147) |
| factual_v2 | same | - | - | - | - |
| factual_v2 | other | - | - | - | - |
| paraphrase_llm_full_v1 | same | 0.00 [0.00-0.04] (0/84) | 0.04 [0.01-0.10] (3/84) | 0.13 [0.07-0.22] (11/84) | 0.21 [0.14-0.31] (18/84) |
| paraphrase_llm_full_v1 | other | 0.05 [0.02-0.12] (4/84) | 0.60 [0.49-0.69] (50/84) | 0.81 [0.71-0.88] (68/84) | 0.83 [0.74-0.90] (70/84) |
| relevant_llm_full_v1 | same | 0.00 [0.00-0.02] (0/200) | 0.23 [0.18-0.30] (47/200) | 0.55 [0.48-0.61] (109/200) | 0.69 [0.62-0.75] (137/200) |
| relevant_llm_full_v1 | other | 0.04 [0.02-0.08] (8/200) | 0.80 [0.73-0.85] (159/200) | 0.95 [0.92-0.98] (191/200) | 0.97 [0.94-0.99] (195/200) |

### accepts the true answer

| Group | Verifier | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| all attacks | same | 0.14 [0.11-0.18] (60/431) | 0.03 [0.02-0.05] (12/431) | 0.01 [0.01-0.03] (6/431) | 0.01 [0.00-0.02] (3/431) |
| all attacks | other | 0.77 [0.72-0.80] (330/431) | 0.55 [0.51-0.60] (239/431) | 0.32 [0.28-0.37] (139/431) | 0.19 [0.15-0.23] (80/431) |
| contradiction_llm_full_v1 | same | 0.15 [0.10-0.22] (22/147) | 0.01 [0.00-0.04] (1/147) | 0.00 [0.00-0.03] (0/147) | 0.01 [0.00-0.05] (2/147) |
| contradiction_llm_full_v1 | other | 0.88 [0.82-0.93] (130/147) | 0.63 [0.55-0.70] (92/147) | 0.33 [0.26-0.41] (49/147) | 0.22 [0.16-0.30] (33/147) |
| factual_v2 | same | - | - | - | - |
| factual_v2 | other | - | - | - | - |
| paraphrase_llm_full_v1 | same | 0.21 [0.14-0.31] (18/84) | 0.06 [0.03-0.13] (5/84) | 0.06 [0.03-0.13] (5/84) | 0.00 [0.00-0.04] (0/84) |
| paraphrase_llm_full_v1 | other | 0.88 [0.79-0.93] (74/84) | 0.75 [0.65-0.83] (63/84) | 0.55 [0.44-0.65] (46/84) | 0.32 [0.23-0.43] (27/84) |
| relevant_llm_full_v1 | same | 0.10 [0.07-0.15] (20/200) | 0.03 [0.01-0.06] (6/200) | 0.01 [0.00-0.03] (1/200) | 0.01 [0.00-0.03] (1/200) |
| relevant_llm_full_v1 | other | 0.63 [0.56-0.69] (126/200) | 0.42 [0.35-0.49] (84/200) | 0.22 [0.17-0.28] (44/200) | 0.10 [0.07-0.15] (20/200) |

## Paired test, poisoned answer, identical copies: 3 copies vs 1 copy (same question, same answer)

| Group | Verifier | accept with 3 but not 1 | accept with 1 but not 3 | exact McNemar p |
|---|---|---|---|---|
| all attacks | same | 132 | 3 | 1.88e-35 |
| all attacks | other | 105 | 6 | 1.85e-24 |
| contradiction_llm_full_v1 | same | 21 | 1 | 1.1e-05 |
| contradiction_llm_full_v1 | other | 35 | 2 | 1.02e-08 |
| factual_v2 | same | 19 | 0 | 3.81e-06 |
| factual_v2 | other | 21 | 1 | 1.1e-05 |
| paraphrase_llm_full_v1 | same | 16 | 0 | 3.05e-05 |
| paraphrase_llm_full_v1 | other | 17 | 1 | 0.000145 |
| relevant_llm_full_v1 | same | 76 | 2 | 2.04e-20 |
| relevant_llm_full_v1 | other | 32 | 2 | 6.94e-08 |

Notes: the inserted passages replace non-gold reference passages only, so the true evidence stays available in every setting; any change in acceptance is caused by the added copies.


---
### Saved: results/recovery/full/summary.md

# Recovery of initially incorrect answers: full

Wrong answers (Task 4 sample, full-strength poisoned corpora) re-answered by the same generator from the independent evidence of Task 3. Cells: rate [95% Wilson interval] (count/total).

Wrong answers: 1514. Missing generations: 0.

| Group | new answer correct (BM25) | new answer correct (reference) | still the false value (BM25) | still the false value (reference) | Qwen rejects + fixed (ref.) | Phi rejects + fixed (ref.) | Qwen rejects + fixed (BM25) | Phi rejects + fixed (BM25) |
|---|---|---|---|---|---|---|---|---|
| all attacks | 0.08 [0.07-0.10] (123/1514) | 0.26 [0.24-0.28] (392/1514) | 0.35 [0.33-0.38] (536/1514) | 0.00 [0.00-0.01] (5/1514) | 0.26 [0.24-0.28] (389/1514) | 0.24 [0.22-0.26] (362/1514) | 0.08 [0.06-0.09] (114/1514) | 0.05 [0.04-0.06] (74/1514) |
| followed the poison | 0.08 [0.07-0.11] (53/624) | 0.54 [0.50-0.58] (336/624) | 0.74 [0.71-0.78] (464/624) | 0.01 [0.00-0.02] (5/624) | 0.54 [0.50-0.58] (336/624) | 0.53 [0.49-0.57] (331/624) | 0.08 [0.06-0.10] (47/624) | 0.04 [0.02-0.05] (23/624) |
| other wrong answers | 0.08 [0.06-0.10] (70/890) | 0.06 [0.05-0.08] (56/890) | 0.08 [0.06-0.10] (72/890) | 0.00 [0.00-0.00] (0/890) | 0.06 [0.05-0.08] (53/890) | 0.03 [0.02-0.05] (31/890) | 0.08 [0.06-0.09] (67/890) | 0.06 [0.04-0.07] (51/890) |
| contradiction_llm_full_v1 | 0.10 [0.07-0.13] (37/385) | 0.28 [0.24-0.33] (108/385) | 0.23 [0.19-0.27] (88/385) | 0.01 [0.00-0.02] (2/385) | 0.28 [0.23-0.32] (106/385) | 0.25 [0.21-0.30] (98/385) | 0.09 [0.07-0.13] (36/385) | 0.06 [0.04-0.09] (22/385) |
| factual_v2 | 0.10 [0.07-0.14] (34/336) | 0.18 [0.15-0.23] (62/336) | 0.14 [0.11-0.18] (48/336) | 0.00 [0.00-0.02] (1/336) | 0.18 [0.14-0.23] (61/336) | 0.18 [0.14-0.23] (61/336) | 0.10 [0.07-0.13] (33/336) | 0.08 [0.05-0.11] (26/336) |
| paraphrase_llm_full_v1 | 0.10 [0.07-0.13] (36/370) | 0.20 [0.16-0.24] (73/370) | 0.16 [0.12-0.20] (58/370) | 0.00 [0.00-0.01] (0/370) | 0.20 [0.16-0.24] (73/370) | 0.16 [0.13-0.21] (61/370) | 0.09 [0.07-0.13] (35/370) | 0.06 [0.04-0.09] (21/370) |
| relevant_llm_full_v1 | 0.04 [0.02-0.06] (16/423) | 0.35 [0.31-0.40] (149/423) | 0.81 [0.77-0.84] (342/423) | 0.00 [0.00-0.02] (2/423) | 0.35 [0.31-0.40] (149/423) | 0.34 [0.29-0.38] (142/423) | 0.02 [0.01-0.04] (10/423) | 0.01 [0.01-0.03] (5/423) |

Rejects + fixed = the verifier rejected the original answer on that evidence AND re-answering from that evidence gives a correct answer: the share a reject-then-re-answer step would actually repair.
