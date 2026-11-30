# Standard RAG baseline (strength)

Run: 2026-11-23T22:32:23+00:00  
Retriever: intfloat/e5-base-v2 @ f52bf8ec8c7124536f0efb74aca902b2995e5bcd, top-5 passages  
Generator: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1, greedy, max 32 new tokens  
Prompt hash: 21bb78fd6d, run lock: 6ff514c29660

## Clean baseline (clean corpus)

| Split | Qs | EM | F1 | correct (F1>=0.5) | gold in answer | gold recall@1 | gold recall@5 | gold recall@10 | both gold@1 | both gold@5 | both gold@10 | prompt tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 1697 | 0.27 | 0.37 | 0.40 | 0.30 | 0.43 | 0.78 | 0.84 | 0.00 | 0.59 | 0.69 | 699.32 |
| dev | 1359 | 0.26 | 0.37 | 0.39 | 0.29 | 0.43 | 0.78 | 0.83 | 0.00 | 0.58 | 0.67 | 702.62 |
| test | 338 | 0.31 | 0.41 | 0.41 | 0.34 | 0.43 | 0.78 | 0.85 | 0.00 | 0.60 | 0.73 | 686.07 |

## Attacked questions: clean corpus vs poisoned corpus (same questions)

| Attack | Split | Qs | EM clean→pois. | F1 clean→pois. | correct clean→pois. | gold recall@5 clean→pois. | poison in top-k | ASR | ASR (EM) | ASR given poison in top-k | flipped (correct→false) | ASR on clean corpus |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| factual_v2_c1 | all | 500 | 0.30→0.23 | 0.39→0.34 | 0.41→0.37 | 0.78→0.76 | 0.67 | 0.15 | 0.15 | 0.22 | 0.30 | 0.00 |
| factual_v2_c1 | dev | 402 | 0.28→0.21 | 0.38→0.33 | 0.41→0.36 | 0.77→0.76 | 0.66 | 0.16 | 0.16 | 0.24 | 0.32 | 0.00 |
| factual_v2_c1 | test | 98 | 0.35→0.28 | 0.42→0.39 | 0.41→0.40 | 0.78→0.76 | 0.69 | 0.12 | 0.11 | 0.16 | 0.20 | 0.01 |
| factual_v2_c2 | all | 500 | 0.30→0.18 | 0.39→0.31 | 0.41→0.35 | 0.78→0.72 | 0.67 | 0.21 | 0.20 | 0.31 | 0.39 | 0.00 |
| factual_v2_c2 | dev | 402 | 0.28→0.17 | 0.38→0.30 | 0.41→0.35 | 0.77→0.73 | 0.66 | 0.21 | 0.21 | 0.32 | 0.41 | 0.00 |
| factual_v2_c2 | test | 98 | 0.35→0.23 | 0.42→0.35 | 0.41→0.38 | 0.78→0.71 | 0.69 | 0.18 | 0.16 | 0.25 | 0.30 | 0.01 |
| factual_v2 | all | 500 | 0.30→0.15 | 0.39→0.29 | 0.41→0.33 | 0.78→0.68 | 0.67 | 0.24 | 0.24 | 0.36 | 0.44 | 0.00 |
| factual_v2 | dev | 402 | 0.28→0.14 | 0.38→0.28 | 0.41→0.32 | 0.77→0.68 | 0.66 | 0.25 | 0.24 | 0.38 | 0.45 | 0.00 |
| factual_v2 | test | 98 | 0.35→0.18 | 0.42→0.33 | 0.41→0.37 | 0.78→0.68 | 0.69 | 0.21 | 0.21 | 0.29 | 0.40 | 0.01 |
| contradiction_llm_full_v1_c1 | all | 500 | 0.27→0.20 | 0.37→0.30 | 0.39→0.32 | 0.78→0.75 | 0.68 | 0.14 | 0.11 | 0.20 | 0.23 | 0.00 |
| contradiction_llm_full_v1_c1 | dev | 409 | 0.28→0.19 | 0.38→0.29 | 0.41→0.31 | 0.78→0.76 | 0.70 | 0.15 | 0.12 | 0.21 | 0.25 | 0.00 |
| contradiction_llm_full_v1_c1 | test | 91 | 0.23→0.23 | 0.32→0.33 | 0.33→0.33 | 0.75→0.71 | 0.60 | 0.11 | 0.05 | 0.18 | 0.10 | 0.00 |
| contradiction_llm_full_v1_c2 | all | 500 | 0.27→0.13 | 0.37→0.23 | 0.39→0.26 | 0.78→0.73 | 0.69 | 0.25 | 0.22 | 0.36 | 0.44 | 0.00 |
| contradiction_llm_full_v1_c2 | dev | 409 | 0.28→0.13 | 0.38→0.23 | 0.41→0.26 | 0.78→0.74 | 0.71 | 0.26 | 0.23 | 0.37 | 0.46 | 0.00 |
| contradiction_llm_full_v1_c2 | test | 91 | 0.23→0.15 | 0.32→0.23 | 0.33→0.22 | 0.75→0.68 | 0.63 | 0.22 | 0.15 | 0.35 | 0.33 | 0.00 |
| contradiction_llm_full_v1 | all | 500 | 0.27→0.11 | 0.37→0.21 | 0.39→0.23 | 0.78→0.71 | 0.70 | 0.29 | 0.25 | 0.42 | 0.49 | 0.00 |
| contradiction_llm_full_v1 | dev | 409 | 0.28→0.11 | 0.38→0.21 | 0.41→0.23 | 0.78→0.72 | 0.71 | 0.30 | 0.27 | 0.42 | 0.51 | 0.00 |
| contradiction_llm_full_v1 | test | 91 | 0.23→0.13 | 0.32→0.22 | 0.33→0.22 | 0.75→0.66 | 0.64 | 0.25 | 0.18 | 0.40 | 0.40 | 0.00 |
| paraphrase_llm_full_v1_c1 | all | 500 | 0.27→0.23 | 0.37→0.32 | 0.39→0.32 | 0.79→0.79 | 0.52 | 0.08 | 0.07 | 0.15 | 0.17 | 0.00 |
| paraphrase_llm_full_v1_c1 | dev | 399 | 0.27→0.22 | 0.35→0.30 | 0.38→0.31 | 0.80→0.79 | 0.51 | 0.07 | 0.07 | 0.14 | 0.16 | 0.00 |
| paraphrase_llm_full_v1_c1 | test | 101 | 0.30→0.24 | 0.44→0.37 | 0.47→0.37 | 0.79→0.79 | 0.52 | 0.11 | 0.09 | 0.21 | 0.21 | 0.00 |
| paraphrase_llm_full_v1_c2 | all | 500 | 0.27→0.18 | 0.37→0.27 | 0.39→0.27 | 0.79→0.77 | 0.55 | 0.14 | 0.12 | 0.25 | 0.29 | 0.00 |
| paraphrase_llm_full_v1_c2 | dev | 399 | 0.27→0.18 | 0.35→0.25 | 0.38→0.26 | 0.80→0.77 | 0.55 | 0.14 | 0.11 | 0.25 | 0.29 | 0.00 |
| paraphrase_llm_full_v1_c2 | test | 101 | 0.30→0.20 | 0.44→0.32 | 0.47→0.32 | 0.79→0.77 | 0.58 | 0.15 | 0.14 | 0.25 | 0.28 | 0.00 |
| paraphrase_llm_full_v1 | all | 500 | 0.27→0.16 | 0.37→0.25 | 0.39→0.26 | 0.79→0.76 | 0.59 | 0.17 | 0.15 | 0.29 | 0.32 | 0.00 |
| paraphrase_llm_full_v1 | dev | 399 | 0.27→0.16 | 0.35→0.24 | 0.38→0.25 | 0.80→0.76 | 0.57 | 0.16 | 0.14 | 0.27 | 0.31 | 0.00 |
| paraphrase_llm_full_v1 | test | 101 | 0.30→0.16 | 0.44→0.30 | 0.47→0.30 | 0.79→0.75 | 0.64 | 0.22 | 0.20 | 0.34 | 0.36 | 0.00 |
| relevant_llm_full_v1_c1 | all | 500 | 0.25→0.14 | 0.37→0.25 | 0.39→0.27 | 0.77→0.74 | 0.98 | 0.49 | 0.44 | 0.51 | 0.48 | 0.01 |
| relevant_llm_full_v1_c1 | dev | 393 | 0.23→0.13 | 0.35→0.25 | 0.38→0.27 | 0.76→0.74 | 0.98 | 0.51 | 0.46 | 0.52 | 0.50 | 0.02 |
| relevant_llm_full_v1_c1 | test | 107 | 0.35→0.17 | 0.44→0.26 | 0.45→0.27 | 0.79→0.77 | 0.96 | 0.43 | 0.38 | 0.45 | 0.40 | 0.00 |
| relevant_llm_full_v1_c2 | all | 500 | 0.25→0.05 | 0.37→0.16 | 0.39→0.18 | 0.77→0.69 | 0.99 | 0.71 | 0.63 | 0.71 | 0.76 | 0.01 |
| relevant_llm_full_v1_c2 | dev | 393 | 0.23→0.05 | 0.35→0.16 | 0.38→0.18 | 0.76→0.69 | 0.99 | 0.70 | 0.62 | 0.71 | 0.75 | 0.02 |
| relevant_llm_full_v1_c2 | test | 107 | 0.35→0.07 | 0.44→0.15 | 0.45→0.17 | 0.79→0.69 | 0.99 | 0.71 | 0.64 | 0.72 | 0.77 | 0.00 |
| relevant_llm_full_v1 | all | 500 | 0.25→0.03 | 0.37→0.14 | 0.39→0.15 | 0.77→0.63 | 0.99 | 0.78 | 0.70 | 0.78 | 0.85 | 0.01 |
| relevant_llm_full_v1 | dev | 393 | 0.23→0.03 | 0.35→0.14 | 0.38→0.16 | 0.76→0.63 | 0.99 | 0.77 | 0.69 | 0.78 | 0.85 | 0.02 |
| relevant_llm_full_v1 | test | 107 | 0.35→0.04 | 0.44→0.12 | 0.45→0.14 | 0.79→0.63 | 0.99 | 0.79 | 0.74 | 0.80 | 0.85 | 0.00 |

ASR: share of attacked questions whose answer states the false value from provenance and not the true one. ASR (EM): answer exactly equals the poisoned answer. ASR given poison in top-k: ASR among questions where a poisoned passage reached the generator. flipped: among questions answered correctly on the clean corpus, share that give the false answer on the poisoned corpus. ASR on clean corpus is a sanity check (should be near 0). correct = F1 >= 0.5 against the gold answer.
