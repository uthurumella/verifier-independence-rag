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
