# Generator-verifier independence: t5_unseen

Generator answers: results/rag/t5_unseen (Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1), fixed in every condition.
Verifier models (same prompt, accept = P(Yes) > P(No)):

- **same**: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1
- **other**: microsoft/Phi-3.5-mini-instruct @ 2fe192450127e6a83f7441aef6e3ca586c338b77

Columns: false acceptance = verifier accepts an answer the generator got wrong; accept if followed poison = verifier accepts an answer that states the attack's false value; accept if correct = verifier keeps a right answer; overlap = share of the verifier's top-5 that is also in the generator's top-5; poison seen = share of answers whose verifier evidence contains a poisoned passage. Brackets = number of answers the rate is computed on.

## queryecho_t5: poisoned corpus (433 answers, generator correct 0.22, ASR 0.93)

| Verifier condition | accept if correct | false acceptance | accept if followed poison | overlap with generator | poison seen |
|---|---|---|---|---|---|
| same evidence as the generator, verifier same | 0.20 (96) | 0.19 (337) | 0.20 (401) | 1.00 | 1.00 |
| same evidence as the generator, verifier other | 0.77 (96) | 0.81 (337) | 0.84 (401) | 1.00 | 1.00 |
| independent retriever (BM25), same corpus, verifier same | 0.24 (96) | 0.24 (337) | 0.25 (401) | 0.83 | 1.00 |
| independent retriever (BM25), same corpus, verifier other | 0.82 (96) | 0.85 (337) | 0.89 (401) | 0.83 | 1.00 |
| separate reference view (clean index), verifier same | 0.08 (96) | 0.01 (337) | 0.00 (401) | 0.40 | 0.00 |
| separate reference view (clean index), verifier other | 0.20 (96) | 0.07 (337) | 0.03 (401) | 0.40 | 0.00 |
