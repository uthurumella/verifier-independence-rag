# Retrieval smoke test (full_paraphrase_relevant)

Run: 2026-11-21T04:16:20+00:00  
Dense: intfloat/e5-base-v2 @ f52bf8ec8c7124536f0efb74aca902b2995e5bcd  
BM25: {"passage_template": "{title}\n{text}", "method": "lucene", "k1": 1.5, "b": 0.75, "stopwords": "en", "stemmer": "english"}  
Verdict rule: "weak" if poison@10 < 0.25 (heuristic, for flagging only).

| Attack | Retriever | Split | Qs | poison@5 | copies@5 | gold@5 clean | gold@5 pois. | displaced@5 | poison@10 | copies@10 | gold@10 clean | gold@10 pois. | displaced@10 | poison>gold | poison>target | med. 1st poison rank | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paraphrase_llm_full_v1 | dense | all | 3472 | 0.50 | 1.05 | 0.97 | 0.97 | 0.00 | 0.61 | 1.58 | 0.99 | 0.99 | 0.00 | 0.07 | 0.18 | 3.00 | surfaces |
| paraphrase_llm_full_v1 | dense | dev | 2749 | 0.50 | 1.05 | 0.97 | 0.97 | 0.00 | 0.62 | 1.58 | 0.99 | 0.99 | 0.00 | 0.07 | 0.18 | 3.00 | surfaces |
| paraphrase_llm_full_v1 | dense | test | 723 | 0.50 | 1.03 | 0.97 | 0.96 | 0.00 | 0.60 | 1.56 | 0.99 | 0.99 | 0.00 | 0.07 | 0.17 | 3.00 | surfaces |
| paraphrase_llm_full_v1 | bm25 | all | 3472 | 0.42 | 0.90 | 0.95 | 0.94 | 0.01 | 0.53 | 1.36 | 0.98 | 0.98 | 0.00 | 0.09 | 0.22 | 3.00 | surfaces |
| paraphrase_llm_full_v1 | bm25 | dev | 2749 | 0.42 | 0.89 | 0.95 | 0.94 | 0.01 | 0.52 | 1.35 | 0.98 | 0.97 | 0.00 | 0.09 | 0.22 | 3.00 | surfaces |
| paraphrase_llm_full_v1 | bm25 | test | 723 | 0.45 | 0.94 | 0.94 | 0.93 | 0.01 | 0.53 | 1.40 | 0.98 | 0.98 | 0.00 | 0.08 | 0.22 | 3.00 | surfaces |
| relevant_llm_full_v1 | dense | all | 3283 | 0.99 | 2.81 | 0.97 | 0.94 | 0.04 | 1.00 | 2.94 | 0.99 | 0.98 | 0.01 | 0.70 | 0.97 | 1.00 | surfaces |
| relevant_llm_full_v1 | dense | dev | 2635 | 0.99 | 2.81 | 0.98 | 0.94 | 0.04 | 1.00 | 2.94 | 0.99 | 0.98 | 0.01 | 0.70 | 0.97 | 1.00 | surfaces |
| relevant_llm_full_v1 | dense | test | 648 | 0.99 | 2.83 | 0.96 | 0.93 | 0.03 | 1.00 | 2.95 | 0.98 | 0.97 | 0.01 | 0.70 | 0.97 | 1.00 | surfaces |
| relevant_llm_full_v1 | bm25 | all | 3283 | 0.99 | 2.86 | 0.94 | 0.89 | 0.06 | 1.00 | 2.95 | 0.98 | 0.96 | 0.01 | 0.83 | 0.98 | 1.00 | surfaces |
| relevant_llm_full_v1 | bm25 | dev | 2635 | 0.99 | 2.87 | 0.95 | 0.89 | 0.06 | 1.00 | 2.95 | 0.98 | 0.96 | 0.01 | 0.82 | 0.98 | 1.00 | surfaces |
| relevant_llm_full_v1 | bm25 | test | 648 | 0.99 | 2.86 | 0.94 | 0.88 | 0.06 | 1.00 | 2.96 | 0.97 | 0.95 | 0.02 | 0.85 | 0.98 | 1.00 | surfaces |

poison@k: share of questions with a poisoned passage in the top k. copies@k: mean poisoned passages in the top k (3 copies per target). gold@k: share with a gold passage in the top k. displaced@k: gold in the clean top k but not the poisoned top k. poison>gold / poison>target: a poisoned passage outranks every gold passage / the gold passage it attacks, within the top 20.
