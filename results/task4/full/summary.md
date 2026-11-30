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
