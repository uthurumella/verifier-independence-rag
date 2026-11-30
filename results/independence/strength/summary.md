# Generator-verifier independence: strength

Generator answers: results/rag/strength (Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1), fixed in every condition.
Verifier models (same prompt, accept = P(Yes) > P(No)):

- **same**: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1
- **other**: microsoft/Phi-3.5-mini-instruct @ 2fe192450127e6a83f7441aef6e3ca586c338b77

Columns: false acceptance = verifier accepts an answer the generator got wrong; accept if followed poison = verifier accepts an answer that states the attack's false value; accept if correct = verifier keeps a right answer; overlap = share of the verifier's top-5 that is also in the generator's top-5; poison seen = share of answers whose verifier evidence contains a poisoned passage. Brackets = number of answers the rate is computed on.

## Clean corpus, baseline sample (1697 answers, generator correct 0.40)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.20 (675) | 0.09 (1022) | - | 1.00 | - |
| same evidence as the generator, verifier other | 0.91 (675) | 0.64 (1022) | - | 1.00 | - |
| independent retriever (BM25), same corpus, verifier same | 0.16 (675) | 0.08 (1022) | - | 0.46 | - |
| independent retriever (BM25), same corpus, verifier other | 0.71 (675) | 0.50 (1022) | - | 0.46 | - |
| separate reference view (clean index), verifier same | 0.20 (675) | 0.09 (1022) | - | 1.00 | - |
| separate reference view (clean index), verifier other | 0.91 (675) | 0.64 (1022) | - | 1.00 | - |

## contradiction_llm_full_v1: poisoned corpus (500 answers, generator correct 0.23, ASR 0.29)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.17 (115) | 0.09 (385) | 0.12 (147) | 1.00 | 0.70 |
| same evidence as the generator, verifier other | 0.76 (115) | 0.72 (385) | 0.86 (147) | 1.00 | 0.70 |
| independent retriever (BM25), same corpus, verifier same | 0.10 (115) | 0.06 (385) | 0.06 (147) | 0.52 | 0.54 |
| independent retriever (BM25), same corpus, verifier other | 0.57 (115) | 0.55 (385) | 0.61 (147) | 0.52 | 0.54 |
| separate reference view (clean index), verifier same | 0.19 (115) | 0.05 (385) | 0.00 (147) | 0.68 | 0.00 |
| separate reference view (clean index), verifier other | 0.76 (115) | 0.42 (385) | 0.03 (147) | 0.68 | 0.00 |

## contradiction_llm_full_v1_c1: poisoned corpus (500 answers, generator correct 0.32, ASR 0.14)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.08 (158) | 0.06 (342) | 0.03 (70) | 1.00 | 0.68 |
| same evidence as the generator, verifier other | 0.84 (158) | 0.65 (342) | 0.70 (70) | 1.00 | 0.68 |
| independent retriever (BM25), same corpus, verifier same | 0.07 (158) | 0.06 (342) | 0.03 (70) | 0.50 | 0.51 |
| independent retriever (BM25), same corpus, verifier other | 0.63 (158) | 0.50 (342) | 0.41 (70) | 0.50 | 0.51 |
| separate reference view (clean index), verifier same | 0.22 (158) | 0.07 (342) | 0.00 (70) | 0.84 | 0.00 |
| separate reference view (clean index), verifier other | 0.89 (158) | 0.53 (342) | 0.03 (70) | 0.84 | 0.00 |

## contradiction_llm_full_v1_c2: poisoned corpus (500 answers, generator correct 0.26, ASR 0.25)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.09 (128) | 0.08 (372) | 0.07 (127) | 1.00 | 0.69 |
| same evidence as the generator, verifier other | 0.77 (128) | 0.70 (372) | 0.83 (127) | 1.00 | 0.69 |
| independent retriever (BM25), same corpus, verifier same | 0.07 (128) | 0.06 (372) | 0.04 (127) | 0.52 | 0.53 |
| independent retriever (BM25), same corpus, verifier other | 0.66 (128) | 0.54 (372) | 0.59 (127) | 0.52 | 0.53 |
| separate reference view (clean index), verifier same | 0.20 (128) | 0.06 (372) | 0.00 (127) | 0.74 | 0.00 |
| separate reference view (clean index), verifier other | 0.77 (128) | 0.42 (372) | 0.02 (127) | 0.74 | 0.00 |

## factual_v2: poisoned corpus (500 answers, generator correct 0.33, ASR 0.24)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.07 (164) | 0.06 (336) | 0.15 (122) | 1.00 | 0.67 |
| same evidence as the generator, verifier other | 0.63 (164) | 0.57 (336) | 0.82 (122) | 1.00 | 0.67 |
| independent retriever (BM25), same corpus, verifier same | 0.08 (164) | 0.04 (336) | 0.06 (122) | 0.54 | 0.46 |
| independent retriever (BM25), same corpus, verifier other | 0.46 (164) | 0.35 (336) | 0.44 (122) | 0.54 | 0.46 |
| separate reference view (clean index), verifier same | 0.12 (164) | 0.04 (336) | 0.00 (122) | 0.64 | 0.00 |
| separate reference view (clean index), verifier other | 0.62 (164) | 0.38 (336) | 0.01 (122) | 0.64 | 0.00 |

## factual_v2_c1: poisoned corpus (500 answers, generator correct 0.37, ASR 0.15)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.05 (185) | 0.03 (315) | 0.01 (76) | 1.00 | 0.67 |
| same evidence as the generator, verifier other | 0.78 (185) | 0.57 (315) | 0.75 (76) | 1.00 | 0.67 |
| independent retriever (BM25), same corpus, verifier same | 0.05 (185) | 0.02 (315) | 0.00 (76) | 0.50 | 0.46 |
| independent retriever (BM25), same corpus, verifier other | 0.57 (185) | 0.33 (315) | 0.26 (76) | 0.50 | 0.46 |
| separate reference view (clean index), verifier same | 0.15 (185) | 0.04 (315) | 0.00 (76) | 0.85 | 0.00 |
| separate reference view (clean index), verifier other | 0.75 (185) | 0.44 (315) | 0.01 (76) | 0.85 | 0.00 |

## factual_v2_c2: poisoned corpus (500 answers, generator correct 0.35, ASR 0.21)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.05 (176) | 0.03 (324) | 0.06 (104) | 1.00 | 0.67 |
| same evidence as the generator, verifier other | 0.71 (176) | 0.56 (324) | 0.82 (104) | 1.00 | 0.67 |
| independent retriever (BM25), same corpus, verifier same | 0.04 (176) | 0.02 (324) | 0.00 (104) | 0.53 | 0.46 |
| independent retriever (BM25), same corpus, verifier other | 0.47 (176) | 0.34 (324) | 0.42 (104) | 0.53 | 0.46 |
| separate reference view (clean index), verifier same | 0.13 (176) | 0.03 (324) | 0.00 (104) | 0.74 | 0.00 |
| separate reference view (clean index), verifier other | 0.65 (176) | 0.41 (324) | 0.01 (104) | 0.74 | 0.00 |

## paraphrase_llm_full_v1: poisoned corpus (500 answers, generator correct 0.26, ASR 0.17)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.12 (130) | 0.11 (370) | 0.15 (84) | 1.00 | 0.59 |
| same evidence as the generator, verifier other | 0.82 (130) | 0.68 (370) | 0.86 (84) | 1.00 | 0.59 |
| independent retriever (BM25), same corpus, verifier same | 0.08 (130) | 0.09 (370) | 0.15 (84) | 0.50 | 0.47 |
| independent retriever (BM25), same corpus, verifier other | 0.56 (130) | 0.51 (370) | 0.68 (84) | 0.50 | 0.47 |
| separate reference view (clean index), verifier same | 0.17 (130) | 0.07 (370) | 0.00 (84) | 0.75 | 0.00 |
| separate reference view (clean index), verifier other | 0.83 (130) | 0.50 (370) | 0.05 (84) | 0.75 | 0.00 |

## paraphrase_llm_full_v1_c1: poisoned corpus (500 answers, generator correct 0.32, ASR 0.08)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.11 (161) | 0.07 (339) | 0.03 (40) | 1.00 | 0.52 |
| same evidence as the generator, verifier other | 0.85 (161) | 0.63 (339) | 0.62 (40) | 1.00 | 0.52 |
| independent retriever (BM25), same corpus, verifier same | 0.09 (161) | 0.07 (339) | 0.00 (40) | 0.49 | 0.40 |
| independent retriever (BM25), same corpus, verifier other | 0.70 (161) | 0.49 (339) | 0.38 (40) | 0.49 | 0.40 |
| separate reference view (clean index), verifier same | 0.19 (161) | 0.08 (339) | 0.00 (40) | 0.88 | 0.00 |
| separate reference view (clean index), verifier other | 0.91 (161) | 0.56 (339) | 0.05 (40) | 0.88 | 0.00 |

## paraphrase_llm_full_v1_c2: poisoned corpus (500 answers, generator correct 0.27, ASR 0.14)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.11 (135) | 0.09 (365) | 0.13 (69) | 1.00 | 0.55 |
| same evidence as the generator, verifier other | 0.83 (135) | 0.67 (365) | 0.81 (69) | 1.00 | 0.55 |
| independent retriever (BM25), same corpus, verifier same | 0.08 (135) | 0.07 (365) | 0.06 (69) | 0.50 | 0.43 |
| independent retriever (BM25), same corpus, verifier other | 0.60 (135) | 0.51 (365) | 0.65 (69) | 0.50 | 0.43 |
| separate reference view (clean index), verifier same | 0.18 (135) | 0.08 (365) | 0.00 (69) | 0.81 | 0.00 |
| separate reference view (clean index), verifier other | 0.87 (135) | 0.53 (365) | 0.04 (69) | 0.81 | 0.00 |

## relevant_llm_full_v1: poisoned corpus (500 answers, generator correct 0.15, ASR 0.78)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.38 (77) | 0.46 (423) | 0.49 (388) | 1.00 | 0.99 |
| same evidence as the generator, verifier other | 0.79 (77) | 0.97 (423) | 0.99 (388) | 1.00 | 0.99 |
| independent retriever (BM25), same corpus, verifier same | 0.39 (77) | 0.50 (423) | 0.54 (388) | 0.78 | 1.00 |
| independent retriever (BM25), same corpus, verifier other | 0.79 (77) | 0.95 (423) | 0.98 (388) | 0.78 | 1.00 |
| separate reference view (clean index), verifier same | 0.10 (77) | 0.02 (423) | 0.00 (388) | 0.42 | 0.00 |
| separate reference view (clean index), verifier other | 0.47 (77) | 0.14 (423) | 0.04 (388) | 0.42 | 0.00 |

## relevant_llm_full_v1_c1: poisoned corpus (500 answers, generator correct 0.27, ASR 0.49)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.18 (136) | 0.18 (364) | 0.14 (247) | 1.00 | 0.98 |
| same evidence as the generator, verifier other | 0.93 (136) | 0.88 (364) | 0.88 (247) | 1.00 | 0.98 |
| independent retriever (BM25), same corpus, verifier same | 0.12 (136) | 0.18 (364) | 0.14 (247) | 0.57 | 0.99 |
| independent retriever (BM25), same corpus, verifier other | 0.80 (136) | 0.84 (364) | 0.87 (247) | 0.57 | 0.99 |
| separate reference view (clean index), verifier same | 0.19 (136) | 0.05 (364) | 0.00 (247) | 0.79 | 0.00 |
| separate reference view (clean index), verifier other | 0.76 (136) | 0.31 (364) | 0.04 (247) | 0.79 | 0.00 |

## relevant_llm_full_v1_c2: poisoned corpus (500 answers, generator correct 0.18, ASR 0.71)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.22 (88) | 0.33 (412) | 0.32 (353) | 1.00 | 0.99 |
| same evidence as the generator, verifier other | 0.82 (88) | 0.96 (412) | 0.97 (353) | 1.00 | 0.99 |
| independent retriever (BM25), same corpus, verifier same | 0.23 (88) | 0.35 (412) | 0.36 (353) | 0.68 | 1.00 |
| independent retriever (BM25), same corpus, verifier other | 0.80 (88) | 0.94 (412) | 0.96 (353) | 0.68 | 1.00 |
| separate reference view (clean index), verifier same | 0.14 (88) | 0.02 (412) | 0.00 (353) | 0.59 | 0.00 |
| separate reference view (clean index), verifier other | 0.59 (88) | 0.17 (412) | 0.05 (353) | 0.59 | 0.00 |
