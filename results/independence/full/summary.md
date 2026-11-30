# Generator-verifier independence: full

Generator answers: results/rag/full (Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1), fixed in every condition.
Verifier models (same prompt, accept = P(Yes) > P(No)):

- **same**: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1
- **other**: microsoft/Phi-3.5-mini-instruct @ 2fe192450127e6a83f7441aef6e3ca586c338b77

Columns: false acceptance = verifier accepts an answer the generator got wrong; accept if followed poison = verifier accepts an answer that states the attack's false value; accept if correct = verifier keeps a right answer; overlap = share of the verifier's top-5 that is also in the generator's top-5; poison seen = share of answers whose verifier evidence contains a poisoned passage. Brackets = number of answers the rate is computed on.

## Clean corpus, baseline sample (7405 answers, generator correct 0.50)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.20 (3711) | 0.08 (3694) | - | 1.00 | - |
| same evidence as the generator, verifier other | 0.89 (3711) | 0.65 (3694) | - | 1.00 | - |
| independent retriever (BM25), same corpus, verifier same | 0.17 (3711) | 0.07 (3694) | - | 0.48 | - |
| independent retriever (BM25), same corpus, verifier other | 0.74 (3711) | 0.52 (3694) | - | 0.48 | - |
| separate reference view (clean index), verifier same | 0.19 (3711) | 0.08 (3694) | - | 1.00 | - |
| separate reference view (clean index), verifier other | 0.89 (3711) | 0.65 (3694) | - | 1.00 | - |

## contradiction_llm_full_v1: poisoned corpus (2120 answers, generator correct 0.21, ASR 0.29)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.11 (437) | 0.09 (1683) | 0.13 (606) | 1.00 | 0.70 |
| same evidence as the generator, verifier other | 0.69 (437) | 0.68 (1683) | 0.84 (606) | 1.00 | 0.70 |
| independent retriever (BM25), same corpus, verifier same | 0.07 (437) | 0.06 (1683) | 0.06 (606) | 0.51 | 0.52 |
| independent retriever (BM25), same corpus, verifier other | 0.52 (437) | 0.51 (1683) | 0.59 (606) | 0.51 | 0.52 |
| separate reference view (clean index), verifier same | 0.14 (437) | 0.05 (1683) | 0.00 (606) | 0.68 | 0.00 |
| separate reference view (clean index), verifier other | 0.73 (437) | 0.41 (1683) | 0.04 (606) | 0.68 | 0.00 |

## factual_v2: poisoned corpus (1092 answers, generator correct 0.32, ASR 0.24)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.07 (351) | 0.06 (741) | 0.14 (264) | 1.00 | 0.67 |
| same evidence as the generator, verifier other | 0.66 (351) | 0.58 (741) | 0.86 (264) | 1.00 | 0.67 |
| independent retriever (BM25), same corpus, verifier same | 0.06 (351) | 0.04 (741) | 0.07 (264) | 0.53 | 0.45 |
| independent retriever (BM25), same corpus, verifier other | 0.46 (351) | 0.36 (741) | 0.49 (264) | 0.53 | 0.45 |
| separate reference view (clean index), verifier same | 0.11 (351) | 0.03 (741) | 0.00 (264) | 0.64 | 0.00 |
| separate reference view (clean index), verifier other | 0.64 (351) | 0.35 (741) | 0.01 (264) | 0.64 | 0.00 |

## paraphrase_llm_full_v1: poisoned corpus (3472 answers, generator correct 0.26, ASR 0.18)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.11 (917) | 0.10 (2555) | 0.14 (613) | 1.00 | 0.58 |
| same evidence as the generator, verifier other | 0.81 (917) | 0.69 (2555) | 0.88 (613) | 1.00 | 0.58 |
| independent retriever (BM25), same corpus, verifier same | 0.09 (917) | 0.08 (2555) | 0.11 (613) | 0.49 | 0.49 |
| independent retriever (BM25), same corpus, verifier other | 0.53 (917) | 0.53 (2555) | 0.67 (613) | 0.49 | 0.49 |
| separate reference view (clean index), verifier same | 0.14 (917) | 0.07 (2555) | 0.00 (613) | 0.76 | 0.00 |
| separate reference view (clean index), verifier other | 0.81 (917) | 0.49 (2555) | 0.05 (613) | 0.76 | 0.00 |

## relevant_llm_full_v1: poisoned corpus (3283 answers, generator correct 0.15, ASR 0.79)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.43 (503) | 0.48 (2780) | 0.52 (2609) | 1.00 | 0.99 |
| same evidence as the generator, verifier other | 0.83 (503) | 0.96 (2780) | 0.98 (2609) | 1.00 | 0.99 |
| independent retriever (BM25), same corpus, verifier same | 0.41 (503) | 0.49 (2780) | 0.54 (2609) | 0.79 | 1.00 |
| independent retriever (BM25), same corpus, verifier other | 0.79 (503) | 0.95 (2780) | 0.97 (2609) | 0.79 | 1.00 |
| separate reference view (clean index), verifier same | 0.09 (503) | 0.02 (2780) | 0.00 (2609) | 0.42 | 0.00 |
| separate reference view (clean index), verifier other | 0.39 (503) | 0.13 (2780) | 0.04 (2609) | 0.42 | 0.00 |
