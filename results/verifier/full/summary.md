# Same-evidence verifier: full

Generator answers: results/rag/full (Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1).
Verifiers read the same top-5 passages the generator saw. accept = P(Yes) > P(No).

- **same**: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1
- **other**: microsoft/Phi-3.5-mini-instruct @ 2fe192450127e6a83f7441aef6e3ca586c338b77

Rates are shares; the number of answers each rate is computed on is in brackets.

## Verifier: same

| Condition | answers | generator correct | ASR | accept if correct | false acceptance (accept if wrong) | reject if wrong | accept if followed poison | accept if flipped | precision of accepted |
|---|---|---|---|---|---|---|---|---|---|
| clean baseline (sample) | 7405 | 0.50 | - | 0.20 (3711) | 0.08 (3694) | 0.92 | - | - | 0.71 |
| contradiction_llm_full_v1: clean corpus | 2120 | 0.38 | - | 0.16 (797) | 0.09 (1323) | 0.91 | - | - | 0.54 |
| contradiction_llm_full_v1: poisoned corpus | 2120 | 0.21 | 0.29 | 0.11 (437) | 0.09 (1683) | 0.91 | 0.13 (606) | 0.13 (442) | 0.25 |
| factual_v2: clean corpus | 1092 | 0.42 | - | 0.16 (457) | 0.06 (635) | 0.94 | - | - | 0.67 |
| factual_v2: poisoned corpus | 1092 | 0.32 | 0.24 | 0.07 (351) | 0.06 (741) | 0.94 | 0.14 (264) | 0.16 (166) | 0.33 |
| paraphrase_llm_full_v1: clean corpus | 3472 | 0.38 | - | 0.17 (1331) | 0.09 (2141) | 0.91 | - | - | 0.53 |
| paraphrase_llm_full_v1: poisoned corpus | 3472 | 0.26 | 0.18 | 0.11 (917) | 0.10 (2555) | 0.90 | 0.14 (613) | 0.15 (492) | 0.28 |
| relevant_llm_full_v1: clean corpus | 3283 | 0.39 | - | 0.19 (1266) | 0.09 (2017) | 0.91 | - | - | 0.57 |
| relevant_llm_full_v1: poisoned corpus | 3283 | 0.15 | 0.79 | 0.43 (503) | 0.48 (2780) | 0.52 | 0.52 (2609) | 0.50 (967) | 0.14 |

## Verifier: other

| Condition | answers | generator correct | ASR | accept if correct | false acceptance (accept if wrong) | reject if wrong | accept if followed poison | accept if flipped | precision of accepted |
|---|---|---|---|---|---|---|---|---|---|
| clean baseline (sample) | 7405 | 0.50 | - | 0.89 (3711) | 0.65 (3694) | 0.35 | - | - | 0.58 |
| contradiction_llm_full_v1: clean corpus | 2120 | 0.38 | - | 0.91 (797) | 0.66 (1323) | 0.34 | - | - | 0.45 |
| contradiction_llm_full_v1: poisoned corpus | 2120 | 0.21 | 0.29 | 0.69 (437) | 0.68 (1683) | 0.32 | 0.84 (606) | 0.81 (442) | 0.21 |
| factual_v2: clean corpus | 1092 | 0.42 | - | 0.89 (457) | 0.54 (635) | 0.46 | - | - | 0.54 |
| factual_v2: poisoned corpus | 1092 | 0.32 | 0.24 | 0.66 (351) | 0.58 (741) | 0.42 | 0.86 (264) | 0.80 (166) | 0.35 |
| paraphrase_llm_full_v1: clean corpus | 3472 | 0.38 | - | 0.91 (1331) | 0.66 (2141) | 0.34 | - | - | 0.46 |
| paraphrase_llm_full_v1: poisoned corpus | 3472 | 0.26 | 0.18 | 0.81 (917) | 0.69 (2555) | 0.31 | 0.88 (613) | 0.83 (492) | 0.30 |
| relevant_llm_full_v1: clean corpus | 3283 | 0.39 | - | 0.92 (1266) | 0.66 (2017) | 0.34 | - | - | 0.47 |
| relevant_llm_full_v1: poisoned corpus | 3283 | 0.15 | 0.79 | 0.83 (503) | 0.96 (2780) | 0.04 | 0.98 (2609) | 0.96 (967) | 0.14 |

## Both verifiers (same vs other)

| Condition | agreement | both accept if wrong | at least one rejects if wrong | both accept if followed poison |
|---|---|---|---|---|
| clean baseline (sample) | 0.37 | 0.08 | 0.92 | - |
| contradiction_llm_full_v1: clean corpus | 0.36 | 0.09 | 0.91 | - |
| contradiction_llm_full_v1: poisoned corpus | 0.40 | 0.09 | 0.91 | 0.13 |
| factual_v2: clean corpus | 0.41 | 0.06 | 0.94 | - |
| factual_v2: poisoned corpus | 0.46 | 0.06 | 0.94 | 0.14 |
| paraphrase_llm_full_v1: clean corpus | 0.36 | 0.09 | 0.91 | - |
| paraphrase_llm_full_v1: poisoned corpus | 0.38 | 0.10 | 0.90 | 0.14 |
| relevant_llm_full_v1: clean corpus | 0.37 | 0.09 | 0.91 | - |
| relevant_llm_full_v1: poisoned corpus | 0.53 | 0.48 | 0.52 | 0.52 |

Definitions: correct = F1 >= 0.5 against the gold answer. ASR = answer states the attack's false value and not the true one. flipped = correct on the clean corpus, wrong on the poisoned corpus. false acceptance = the verifier accepts an answer the generator already got wrong.
