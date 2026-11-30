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
